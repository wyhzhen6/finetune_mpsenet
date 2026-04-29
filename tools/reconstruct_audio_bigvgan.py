import argparse
import os
import sys
from pathlib import Path

import soundfile as sf
import torch
import torchaudio


DEFAULT_BIGVGAN_REPO_DIR = "/home/ccds-jmzhang/BigVGAN"
DEFAULT_BIGVGAN_CKPT = "/home/ccds-jmzhang/BigVGAN/ckpts/bigvgan_v2_24khz_100band_256x"
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Use BigVGAN to resynthesize all audio files in a directory."
    )
    parser.add_argument("--input_dir", type=str, required=True, help="Input audio directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output audio directory")
    parser.add_argument(
        "--bigvgan_repo_dir",
        type=str,
        default=DEFAULT_BIGVGAN_REPO_DIR,
        help="BigVGAN repo directory, kept aligned with CFM defaults",
    )
    parser.add_argument(
        "--bigvgan_ckpt",
        type=str,
        default=DEFAULT_BIGVGAN_CKPT,
        help="BigVGAN checkpoint directory or generator .pt file, kept aligned with CFM defaults",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Inference device, e.g. cuda or cpu",
    )
    parser.add_argument(
        "--recursive",
        type=int,
        default=1,
        choices=[0, 1],
        help="Recursively scan subdirectories",
    )
    parser.add_argument(
        "--skip_existing",
        type=int,
        default=1,
        choices=[0, 1],
        help="Skip output files that already exist",
    )
    parser.add_argument(
        "--max_files",
        type=int,
        default=0,
        help="Limit number of files to process, 0 means all",
    )
    return parser.parse_args()


def resolve_device(device_name):
    if str(device_name).startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_name)
    return torch.device("cpu")


def resolve_bigvgan_model_id(ckpt_path):
    ckpt_path = os.path.abspath(str(ckpt_path))
    if os.path.isfile(ckpt_path):
        ckpt_dir = os.path.dirname(ckpt_path)
        if os.path.isfile(os.path.join(ckpt_dir, "config.json")):
            return ckpt_dir
    return ckpt_path


def load_bigvgan(bigvgan_repo_dir, bigvgan_ckpt, device):
    repo_dir = os.path.abspath(str(bigvgan_repo_dir))
    if not os.path.isdir(repo_dir):
        raise FileNotFoundError(f"BigVGAN repo directory not found: {repo_dir}")

    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    import bigvgan
    import meldataset

    model_id = resolve_bigvgan_model_id(bigvgan_ckpt)
    vocoder = bigvgan.BigVGAN.from_pretrained(
        model_id,
        use_cuda_kernel=False,
    ).eval().to(device)
    if hasattr(vocoder, "remove_weight_norm"):
        vocoder.remove_weight_norm()
    return vocoder, meldataset


def list_audio_paths(input_dir, recursive):
    root = Path(input_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"Input directory not found: {root}")

    iterator = root.rglob("*") if bool(recursive) else root.glob("*")
    audio_paths = [
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    ]
    return sorted(audio_paths)


def build_output_path(audio_path, input_dir, output_dir):
    relative = audio_path.relative_to(Path(input_dir))
    output_path = Path(output_dir) / relative
    return output_path.with_suffix(".wav")


def load_audio(audio_path, target_sr, device):
    wav, sr = torchaudio.load(str(audio_path))
    if wav.ndim != 2:
        raise ValueError(f"Unexpected waveform shape for {audio_path}: {tuple(wav.shape)}")
    wav = wav.mean(dim=0, keepdim=True)
    if int(sr) != int(target_sr):
        wav = torchaudio.functional.resample(wav, int(sr), int(target_sr))
    return wav.to(device=device, dtype=torch.float32), int(target_sr)


@torch.no_grad()
def reconstruct_file(audio_path, output_path, vocoder, meldataset, target_sr, device):
    wav, _ = load_audio(audio_path, target_sr=target_sr, device=device)
    mel = meldataset.get_mel_spectrogram(wav, vocoder.h)
    recon = vocoder(mel)
    if recon.ndim == 3:
        recon = recon[:, 0]
    recon = recon.squeeze(0).detach().float().cpu().numpy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), recon, target_sr)


def main():
    args = parse_args()
    device = resolve_device(args.device)
    vocoder, meldataset = load_bigvgan(
        bigvgan_repo_dir=args.bigvgan_repo_dir,
        bigvgan_ckpt=args.bigvgan_ckpt,
        device=device,
    )

    target_sr = int(getattr(vocoder.h, "sampling_rate"))
    num_mels = int(getattr(vocoder.h, "num_mels"))
    audio_paths = list_audio_paths(args.input_dir, recursive=args.recursive)
    if int(args.max_files) > 0:
        audio_paths = audio_paths[: int(args.max_files)]

    print(f"device={device}")
    print(f"bigvgan_repo_dir={os.path.abspath(args.bigvgan_repo_dir)}")
    print(f"bigvgan_ckpt={resolve_bigvgan_model_id(args.bigvgan_ckpt)}")
    print(
        "cfm_aligned_config="
        f"sample_rate={target_sr}, "
        f"n_fft={int(getattr(vocoder.h, 'n_fft'))}, "
        f"hop_size={int(getattr(vocoder.h, 'hop_size'))}, "
        f"win_size={int(getattr(vocoder.h, 'win_size'))}, "
        f"num_mels={num_mels}, "
        f"fmin={float(getattr(vocoder.h, 'fmin'))}, "
        f"fmax={getattr(vocoder.h, 'fmax')}"
    )
    print(f"found_files={len(audio_paths)}")

    processed = 0
    skipped = 0
    for index, audio_path in enumerate(audio_paths, start=1):
        output_path = build_output_path(audio_path, args.input_dir, args.output_dir)
        if bool(args.skip_existing) and output_path.is_file():
            skipped += 1
            print(f"[{index}/{len(audio_paths)}] skip {audio_path}")
            continue

        reconstruct_file(
            audio_path=audio_path,
            output_path=output_path,
            vocoder=vocoder,
            meldataset=meldataset,
            target_sr=target_sr,
            device=device,
        )
        processed += 1
        print(f"[{index}/{len(audio_paths)}] done {audio_path} -> {output_path}")

    print(f"finished processed={processed} skipped={skipped} total={len(audio_paths)}")


if __name__ == "__main__":
    main()

'''

cd /home/ccds-jmzhang/MP-SENet
source ~/.bashrc
conda activate img2img-turbo

python tools/reconstruct_audio_bigvgan.py \
  --input_dir "/projects_vol/gp_aseschng/jinming/data/VBD/train/noisy/sr48k" \
  --output_dir "/projects_vol/gp_aseschng/jinming/data/VBD/train/noisy/sr48k_recon"

  
'''