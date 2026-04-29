import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import sys
sys.path.append("..")
import os
import time
import argparse
import json
import socket
import random
from contextlib import nullcontext
import torch
import torch.nn.functional as F
from torch.utils.data import DistributedSampler, DataLoader
import torch.multiprocessing as mp
from torch.distributed import init_process_group
from torch.nn.parallel import DistributedDataParallel
from env import AttrDict, build_env
from dataset import (
    Dataset,
    mag_pha_stft,
    mag_pha_istft,
    get_dataset_filelist,
    is_audio_file,
    normalize_paired_dirs,
    normalize_path_list,
)
from models.model import MPNet, pesq_score, phase_losses, eval_pesq
from models.discriminator import MetricDiscriminator, batch_pesq
from utils import scan_checkpoint, load_checkpoint, save_checkpoint
from datetime import datetime
import librosa
import soundfile as sf
import shutil
from tqdm import tqdm
import numpy as np
try:
    import wandb
    _WANDB_AVAILABLE = True
except Exception:
    wandb = None
    _WANDB_AVAILABLE = False


def _pick_free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _randomize_dist_url_port(dist_url: str) -> str:
    if not isinstance(dist_url, str):
        return dist_url
    if not dist_url.startswith('tcp://'):
        return dist_url
    addr = dist_url[len('tcp://'):]
    host = addr.split(':', 1)[0]
    return f"tcp://{host}:{_pick_free_port()}"


def _extract_model_state(checkpoint, key):
    if isinstance(checkpoint, dict) and key in checkpoint:
        return checkpoint[key]
    return checkpoint


def _normalize_precision(precision):
    if precision is None:
        return 'fp32'

    precision = str(precision).strip().lower()
    aliases = {
        'fp32': 'fp32',
        'float32': 'fp32',
        'full': 'fp32',
        'full_precision': 'fp32',
        'fp16': 'fp16',
        'float16': 'fp16',
        'half': 'fp16',
        'bf16': 'bf16',
        'bfloat16': 'bf16',
    }
    if precision not in aliases:
        raise ValueError(f"Unsupported precision '{precision}'. Expected one of: fp32, fp16, bf16")
    return aliases[precision]


def _get_amp_dtype(precision):
    precision = _normalize_precision(precision)
    if precision == 'fp16':
        return torch.float16
    if precision == 'bf16':
        return torch.bfloat16
    return None


def _set_optimizer_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group['lr'] = float(lr)


def _step_lr(base_lr, global_step, warmup_steps, epoch, warmup_epochs, step_size=30, gamma=0.5):
    warmup_epochs = int(max(0, warmup_epochs))
    warmup_steps = int(max(0, warmup_steps))
    global_step = int(max(0, global_step))
    epoch = int(max(0, epoch))
    if warmup_steps > 0 and global_step < warmup_steps:
        return float(base_lr) * float(global_step + 1) / float(warmup_steps)
    decay_epoch = max(0, epoch - warmup_epochs)
    return float(base_lr) * (float(gamma) ** int(decay_epoch // int(step_size)))


def _autocast_context(device, precision):
    amp_dtype = _get_amp_dtype(precision)
    if device.type != 'cuda' or amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type='cuda', dtype=amp_dtype)


def _format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _relative_mag_for_discriminator(mag, eps=1e-12):
    mag_scale = torch.sqrt(torch.mean(mag ** 2.0, dim=(1, 2), keepdim=True))
    return mag / torch.clamp(mag_scale, min=eps)


def _canonicalize_path_arg(a, attr):
    paths = normalize_path_list(getattr(a, attr, None), name=attr)
    setattr(a, attr, ','.join(paths) if paths else None)


def _resolve_num_gpus(h):
    requested_num_gpus = int(getattr(h, 'num_gpus', 0))
    visible_num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if visible_num_gpus <= 0:
        raise RuntimeError('CUDA is not available, but this training script expects CUDA devices.')

    if requested_num_gpus <= 0:
        h.num_gpus = visible_num_gpus
        print(f'num_gpus <= 0; using all visible CUDA devices: {h.num_gpus}')
    elif requested_num_gpus > visible_num_gpus:
        raise ValueError(
            f'Configured num_gpus={requested_num_gpus}, but only {visible_num_gpus} CUDA device(s) are visible.'
        )
    else:
        h.num_gpus = requested_num_gpus


def _ckpt_log(rank, message, collector=None):
    line = f"[CKPT] {message}"
    if rank == 0:
        print(line, flush=True)
        if collector is not None:
            collector.append(line)
    return line


def _export_validation_samples(temp_output_dir, export_root_dir, step, max_files):
    max_files = max(int(max_files or 0), 0)
    if max_files == 0:
        return

    if not os.path.isdir(temp_output_dir):
        print(f"Validation sample export skipped: temp directory not found: {temp_output_dir}")
        return

    audio_files = [
        filename for filename in sorted(os.listdir(temp_output_dir))
        if is_audio_file(filename)
        and os.path.isfile(os.path.join(temp_output_dir, filename))
    ]
    files_to_export = audio_files[:max_files]

    if not files_to_export:
        print(f"Validation sample export skipped: no audio files found in {temp_output_dir}")
        return

    step_export_dir = os.path.join(export_root_dir, f"step_{int(step):08d}")
    os.makedirs(step_export_dir, exist_ok=True)

    for filename in files_to_export:
        shutil.copy2(
            os.path.join(temp_output_dir, filename),
            os.path.join(step_export_dir, filename),
        )

    print(f"已导出 {len(files_to_export)} 个 val audio 到: {step_export_dir}")


def _normalize_extra_validation_inputs(extra_inputs):
    return normalize_path_list(extra_inputs, name='extra_validation_noisy_files')


def _normalize_extra_validation_dirs(extra_dirs):
    return normalize_path_list(extra_dirs, name='extra_validation_noisy_dir')


def _format_path_preview(paths, limit=5):
    shown = ', '.join(paths[:limit])
    if len(paths) > limit:
        shown += f", ... (+{len(paths) - limit} more)"
    return shown


def _dedupe_paths(paths):
    unique_paths = []
    seen = set()
    for path in paths:
        norm_path = os.path.abspath(path)
        if norm_path in seen:
            continue
        seen.add(norm_path)
        unique_paths.append(path)
    return unique_paths


def _list_audio_paths_in_root(audio_dir):
    audio_paths = []
    for filename in sorted(os.listdir(audio_dir)):
        if not is_audio_file(filename):
            continue
        path = os.path.join(audio_dir, filename)
        if os.path.isfile(path):
            audio_paths.append(path)
    return audio_paths


def _collect_extra_validation_audio_paths(extra_file_inputs, extra_dir_inputs):
    audio_paths = []
    missing_files = []
    missing_dirs = []

    for input_path in _normalize_extra_validation_inputs(extra_file_inputs):
        if os.path.isfile(input_path):
            audio_paths.append(input_path)
        else:
            missing_files.append(input_path)

    for input_dir in _normalize_extra_validation_dirs(extra_dir_inputs):
        if os.path.isdir(input_dir):
            audio_paths.extend(_list_audio_paths_in_root(input_dir))
        else:
            missing_dirs.append(input_dir)

    if missing_files:
        print(f"[extra_validation] skipped missing files: {_format_path_preview(missing_files)}")
    if missing_dirs:
        print(f"[extra_validation] skipped missing dirs: {_format_path_preview(missing_dirs)}")

    return _dedupe_paths(audio_paths)


def _limit_extra_validation_audio_paths(audio_paths, max_count, seed):
    audio_paths = _dedupe_paths(audio_paths)
    max_count = int(max_count if max_count is not None else 1000)
    if max_count <= 0:
        return []
    if len(audio_paths) <= max_count:
        return audio_paths

    sampled_paths = list(audio_paths)
    random.Random(int(seed)).shuffle(sampled_paths)
    sampled_paths = sampled_paths[:max_count]
    sampled_paths.sort()
    return sampled_paths


def _resolve_extra_validation_audio_paths(a, h):
    extra_file_inputs = []
    extra_file_inputs.extend(_normalize_extra_validation_inputs(getattr(h, 'extra_validation_noisy_files', None)))
    extra_file_inputs.extend(_normalize_extra_validation_inputs(getattr(a, 'extra_validation_noisy_files', None)))

    extra_dir_inputs = []
    extra_dir_inputs.extend(_normalize_extra_validation_dirs(getattr(h, 'extra_validation_noisy_dir', None)))
    extra_dir_inputs.extend(_normalize_extra_validation_dirs(getattr(h, 'extra_validation_noisy_dirs', None)))
    extra_dir_inputs.extend(_normalize_extra_validation_dirs(getattr(a, 'extra_validation_noisy_dir', None)))

    audio_paths = _collect_extra_validation_audio_paths(extra_file_inputs, extra_dir_inputs)
    return _limit_extra_validation_audio_paths(
        audio_paths,
        getattr(a, 'extra_validation_max_count', 1000),
        getattr(a, 'extra_validation_sample_seed', getattr(a, 'validation_sample_seed', 1234)),
    )


def _get_unique_export_name(input_path, used_names):
    filename = os.path.basename(input_path)
    if filename not in used_names:
        used_names.add(filename)
        return filename

    stem, ext = os.path.splitext(filename)
    suffix = 1
    while True:
        candidate = f"{stem}_{suffix}{ext}"
        if candidate not in used_names:
            used_names.add(candidate)
            return candidate
        suffix += 1


def _enhance_noisy_waveform(generator, noisy_wav, h, device, precision='fp32'):
    noisy_wav_tensor = torch.as_tensor(noisy_wav, dtype=torch.float32, device=device)
    norm_denom = torch.clamp(torch.sum(noisy_wav_tensor ** 2.0), min=1e-12)
    norm_factor = torch.sqrt(noisy_wav_tensor.numel() / norm_denom)
    noisy_wav_tensor = (noisy_wav_tensor * norm_factor).unsqueeze(0)

    with torch.no_grad():
        noisy_amp, noisy_pha, noisy_com = mag_pha_stft(
            noisy_wav_tensor, h.n_fft, h.hop_size, h.win_size, h.compress_factor
        )
        # Keep FFT/IFFT in fp32; only the model forward uses mixed precision.
        with _autocast_context(device, precision):
            amp_g, pha_g, com_g = generator(noisy_amp, noisy_pha)
        amp_g = amp_g.float()
        pha_g = pha_g.float()
        audio_g = mag_pha_istft(amp_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
        audio_g = audio_g / norm_factor

    return audio_g.squeeze().cpu().numpy()


def _split_waveform_chunks(audio, chunk_size_samples, overlap_ratio):
    if chunk_size_samples <= 0:
        raise ValueError('chunk_size_samples must be positive')
    if overlap_ratio < 0.0 or overlap_ratio >= 1.0:
        raise ValueError('overlap_ratio must be in [0.0, 1.0)')

    overlap_samples = int(round(chunk_size_samples * overlap_ratio))
    step_size = max(1, chunk_size_samples - overlap_samples)
    chunks = []
    chunk_info = []
    start = 0

    while start < len(audio):
        end = min(start + chunk_size_samples, len(audio))
        chunk = audio[start:end]
        valid_length = len(chunk)
        if valid_length < chunk_size_samples:
            chunk = np.pad(chunk, (0, chunk_size_samples - valid_length))

        chunks.append(chunk)
        chunk_info.append((start, valid_length))

        if end >= len(audio):
            break
        start += step_size

    return chunks, chunk_info


def _merge_waveform_chunks(enhanced_chunks, chunk_info, original_length):
    merged = np.zeros(original_length, dtype=np.float32)
    coverage = np.zeros(original_length, dtype=np.float32)

    for enhanced_chunk, (start, valid_length) in zip(enhanced_chunks, chunk_info):
        end = min(start + valid_length, original_length)
        write_length = max(0, end - start)
        if write_length == 0:
            continue

        enhanced_chunk = np.asarray(enhanced_chunk, dtype=np.float32)
        if enhanced_chunk.shape[0] < write_length:
            enhanced_chunk = np.pad(enhanced_chunk, (0, write_length - enhanced_chunk.shape[0]))

        merged[start:end] += enhanced_chunk[:write_length]
        coverage[start:end] += 1.0

    coverage[coverage == 0.0] = 1.0
    return merged / coverage


def _enhance_noisy_waveform_with_chunking(generator, noisy_wav, h, device, precision='fp32',
                                          use_chunking=True, chunk_seconds=20.0, overlap_ratio=0.5):
    chunk_size_samples = int(round(float(chunk_seconds) * int(h.sampling_rate)))
    if not bool(use_chunking) or chunk_size_samples <= 0 or len(noisy_wav) <= chunk_size_samples:
        return _enhance_noisy_waveform(generator, noisy_wav, h, device, precision=precision)

    chunks, chunk_info = _split_waveform_chunks(
        noisy_wav,
        chunk_size_samples=chunk_size_samples,
        overlap_ratio=float(overlap_ratio),
    )
    enhanced_chunks = [
        _enhance_noisy_waveform(generator, chunk, h, device, precision=precision)
        for chunk in chunks
    ]
    return _merge_waveform_chunks(enhanced_chunks, chunk_info, original_length=len(noisy_wav))


def _enhance_audio_file(generator, input_path, output_path, h, device, precision='fp32',
                        use_chunking=True, chunk_seconds=20.0, overlap_ratio=0.5):
    noisy_wav, _ = librosa.load(input_path, sr=h.sampling_rate)
    enhanced_audio = _enhance_noisy_waveform_with_chunking(
        generator,
        noisy_wav,
        h,
        device,
        precision=precision,
        use_chunking=use_chunking,
        chunk_seconds=chunk_seconds,
        overlap_ratio=overlap_ratio,
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sf.write(output_path, enhanced_audio, h.sampling_rate, 'PCM_16')
    return enhanced_audio


def _export_extra_validation_samples(generator, extra_input_paths, export_root_dir, step, h, device, precision='fp32',
                                     use_chunking=True, chunk_seconds=20.0, overlap_ratio=0.5):
    normalized_paths = _normalize_extra_validation_inputs(extra_input_paths)
    if not normalized_paths:
        return

    extra_export_dir = os.path.join(export_root_dir, f"step_{int(step):08d}", 'extra')
    os.makedirs(extra_export_dir, exist_ok=True)

    used_names = set()
    exported_count = 0
    for input_path in normalized_paths:
        if not os.path.isfile(input_path):
            print(f"Extra validation export skipped: file not found: {input_path}")
            continue

        output_name = _get_unique_export_name(input_path, used_names)
        output_path = os.path.join(extra_export_dir, output_name)

        try:
            _enhance_audio_file(
                generator,
                input_path,
                output_path,
                h,
                device,
                precision=precision,
                use_chunking=use_chunking,
                chunk_seconds=chunk_seconds,
                overlap_ratio=overlap_ratio,
            )
            exported_count += 1
        except Exception as e:
            print(f"Extra validation export failed for {input_path}: {str(e)}")

    if exported_count > 0:
        print(f"已导出 {exported_count} 个 extra audio 到: {extra_export_dir}")
    else:
        print("Extra validation export skipped: no files were exported.")


def run_extra_validation_noisy_dnsmos(generator, extra_input_paths, temp_output_dir, h, device, precision='fp32',
                                      dnsmos_scorer=None, use_chunking=True, chunk_seconds=20.0,
                                      overlap_ratio=0.5, export_root_dir=None, step=None, export_count=0):
    generator.eval()
    precision = _normalize_precision(precision)
    extra_input_paths = _normalize_extra_validation_inputs(extra_input_paths)
    total_files = len(extra_input_paths)
    if total_files == 0:
        generator.train()
        return None

    export_count = max(int(export_count or 0), 0)
    if dnsmos_scorer is None and export_count == 0:
        print("[extra_validation] noisy validation skipped: DNSMOS is disabled and export_count is 0.")
        generator.train()
        return {
            'validation_size': int(total_files),
            'inference_count': 0,
            'dnsmos_count': 0,
            'dnsmos_skipped': int(total_files),
        }

    os.makedirs(temp_output_dir, exist_ok=True)

    sample_export_dir = None
    if export_root_dir is not None and step is not None and export_count > 0:
        sample_export_dir = os.path.join(export_root_dir, f"step_{int(step):08d}", 'extra_noisy_dnsmos')
        os.makedirs(sample_export_dir, exist_ok=True)

    paths_to_process = extra_input_paths
    if dnsmos_scorer is None:
        paths_to_process = extra_input_paths[:export_count]

    print(f"\n{'='*60}")
    print(f"额外 noisy 验证: 处理 {len(paths_to_process)}/{total_files} 个文件，只计算 DNSMOS OVRL")
    if dnsmos_scorer is None:
        print("[extra_validation] DNSMOS scorer disabled; only exporting sample audio.")
    print(f"{'='*60}")

    used_names = set()
    exported_samples = 0
    inference_count = 0
    dnsmos_scores = []
    dnsmos_skipped = 0

    for idx, input_path in enumerate(tqdm(paths_to_process, desc="额外noisy验证", unit="file")):
        if not os.path.isfile(input_path):
            dnsmos_skipped += 1
            if dnsmos_skipped <= 3:
                print(f"[extra_validation] skipped missing file: {input_path}")
            continue

        output_name = f"{idx:06d}_{_get_unique_export_name(input_path, used_names)}"
        output_path = os.path.join(temp_output_dir, output_name)

        try:
            enhanced_audio = _enhance_audio_file(
                generator,
                input_path,
                output_path,
                h,
                device,
                precision=precision,
                use_chunking=use_chunking,
                chunk_seconds=chunk_seconds,
                overlap_ratio=overlap_ratio,
            )
            inference_count += 1

            if sample_export_dir is not None and exported_samples < export_count:
                shutil.copy2(output_path, os.path.join(sample_export_dir, output_name))
                exported_samples += 1

            dnsmos_score, dnsmos_skipped = _score_validation_dnsmos(
                dnsmos_scorer,
                enhanced_audio,
                h.sampling_rate,
                input_path,
                dnsmos_skipped,
            )
            if dnsmos_score is not None:
                dnsmos_scores.append(dnsmos_score)
        except Exception as e:
            dnsmos_skipped += 1
            if dnsmos_skipped <= 3:
                print(f"[extra_validation] failed for {input_path}: {e}")
            continue

    avg_dnsmos = sum(dnsmos_scores) / len(dnsmos_scores) if len(dnsmos_scores) > 0 else float('nan')
    print(
        f"\n额外 noisy 验证完成: 推理成功 {inference_count}/{total_files}, "
        f"DNSMOS {len(dnsmos_scores)}/{inference_count}, skipped={dnsmos_skipped}"
    )
    if dnsmos_scorer is not None:
        print(f"额外 noisy 平均 DNSMOS OVRL: {avg_dnsmos:.4f}")
    if exported_samples > 0:
        print(f"已导出 {exported_samples} 个 extra audio 到: {sample_export_dir}")
    print(f"{'='*60}\n")

    generator.train()
    return {
        'dnsmos_ovrl': float(avg_dnsmos) if dnsmos_scorer is not None else None,
        'dnsmos_count': int(len(dnsmos_scores)),
        'dnsmos_skipped': int(dnsmos_skipped),
        'validation_size': int(total_files),
        'inference_count': int(inference_count),
        'export_count': int(exported_samples),
    }


def _init_validation_dnsmos_scorer(a, device):
    if not bool(int(getattr(a, 'validation_dnsmos_enabled', 0))):
        return None
    if device.type != 'cuda':
        raise RuntimeError('DNSMOS validation was enabled, but the validation device is not CUDA.')

    from dnsmos_utils import DNSMOSOVRLScorer

    scorer = DNSMOSOVRLScorer(
        getattr(a, 'validation_dnsmos_path', ''),
        prefer_cuda=True,
        allow_cpu_fallback=False,
    )
    print(
        f"[validation] DNSMOS OVRL enabled provider={scorer.provider} "
        f"path={scorer.model_dir} "
        f"ort_site={scorer.ort_imported_from or 'current_env'}"
    )
    return scorer


def _score_validation_dnsmos(dnsmos_scorer, audio, sampling_rate, label, skipped_count):
    if dnsmos_scorer is None:
        return None, skipped_count

    try:
        dnsmos_result = dnsmos_scorer.score_waveform(audio, sampling_rate=int(sampling_rate))
    except Exception as e:
        skipped_count += 1
        if skipped_count <= 3:
            print(f"[validation] DNSMOS failed for {label}: {e}")
        return None, skipped_count

    dnsmos_score = dnsmos_result.get('OVRL')
    try:
        dnsmos_score = float(dnsmos_score)
    except (TypeError, ValueError):
        skipped_count += 1
        return None, skipped_count
    if not np.isfinite(dnsmos_score):
        skipped_count += 1
        return None, skipped_count
    return dnsmos_score, skipped_count


def _build_validation_metrics(avg_pesq, pesq_count, validation_size, dnsmos_scorer, dnsmos_scores, dnsmos_skipped):
    metrics = {
        'pesq': float(avg_pesq),
        'pesq_count': int(pesq_count),
        'validation_size': int(validation_size),
    }
    if dnsmos_scorer is not None:
        metrics.update({
            'dnsmos_ovrl': float(sum(dnsmos_scores) / len(dnsmos_scores)) if len(dnsmos_scores) > 0 else float('nan'),
            'dnsmos_count': int(len(dnsmos_scores)),
            'dnsmos_skipped': int(dnsmos_skipped),
        })
    return metrics


def _evaluate_validation_exports(export_records, h, dnsmos_scorer):
    pesq_scores = []
    dnsmos_scores = []
    dnsmos_skipped = 0

    for record in tqdm(export_records, desc="计算验证指标", unit="file"):
        clean_path = record['clean_path']
        output_path = record['output_path']
        label = record.get('label', output_path)

        try:
            clean_wav, _ = librosa.load(clean_path, sr=h.sampling_rate)
            enhanced_audio, _ = librosa.load(output_path, sr=h.sampling_rate)

            if h.sampling_rate > 16000:
                clean_wav = librosa.resample(clean_wav, orig_sr=h.sampling_rate, target_sr=16000)
                enhanced_for_pesq = librosa.resample(enhanced_audio, orig_sr=h.sampling_rate, target_sr=16000)
                pesq_score = eval_pesq(clean_wav, enhanced_for_pesq, 16000)
            else:
                pesq_score = eval_pesq(clean_wav, enhanced_audio, h.sampling_rate)

            if pesq_score > 0:
                pesq_scores.append(pesq_score)

            dnsmos_score, dnsmos_skipped = _score_validation_dnsmos(
                dnsmos_scorer,
                enhanced_audio,
                h.sampling_rate,
                label,
                dnsmos_skipped,
            )
            if dnsmos_score is not None:
                dnsmos_scores.append(dnsmos_score)
        except Exception as e:
            print(f"Error evaluating {label}: {str(e)}")
            continue

    avg_pesq = sum(pesq_scores) / len(pesq_scores) if len(pesq_scores) > 0 else 0.0
    return avg_pesq, pesq_scores, dnsmos_scores, dnsmos_skipped


def run_validation_inference(generator, validation_dirs_clean, validation_dirs_noisy, temp_output_dir, h, device,
                             validation_pairs=None, precision='fp32', dnsmos_scorer=None,
                             use_chunking=True, chunk_seconds=20.0, overlap_ratio=0.5):
    generator.eval()
    precision = _normalize_precision(precision)
    
    os.makedirs(temp_output_dir, exist_ok=True)
    chunk_size_samples = int(round(float(chunk_seconds) * int(h.sampling_rate)))
    if bool(use_chunking) and chunk_size_samples > 0:
        print(
            f"验证推理设置: >{float(chunk_seconds):.2f}s 使用 chunk, "
            f"chunk={chunk_size_samples} samples, overlap={float(overlap_ratio):.1%}"
        )
    else:
        print("验证推理设置: 整段推理")
    
    if validation_pairs is not None:
        pairs = list(validation_pairs)
        total_paired = len(pairs)
        num_to_use = min(total_paired, 900)
        pairs_to_process = pairs[:num_to_use]

        export_records = []
        total_files = len(pairs_to_process)
        print(f"\n{'='*60}")
        print(f"验证列表推理: 处理 {total_files}/{total_paired} 个配对文件 (最多900条)...")
        print(f"{'='*60}")

        for idx, (clean_path, noisy_path) in enumerate(tqdm(pairs_to_process, desc="列表验证推理", unit="pair")):
            try:
                filename = os.path.basename(noisy_path)
                output_path = os.path.join(temp_output_dir, f"pair_{idx}_{filename}")
                _enhance_audio_file(
                    generator,
                    noisy_path,
                    output_path,
                    h,
                    device,
                    precision=precision,
                    use_chunking=use_chunking,
                    chunk_seconds=chunk_seconds,
                    overlap_ratio=overlap_ratio,
                )
                export_records.append({
                    'clean_path': clean_path,
                    'noisy_path': noisy_path,
                    'output_path': output_path,
                    'label': noisy_path,
                })
            except Exception as e:
                print(f"Error exporting pair {idx}: {str(e)}")
                continue

        avg_pesq, pesq_scores, dnsmos_scores, dnsmos_skipped = _evaluate_validation_exports(
            export_records,
            h,
            dnsmos_scorer,
        )

        print(f"\n验证列表完成: 推理成功 {len(export_records)}/{total_files}, PESQ {len(pesq_scores)}/{len(export_records)}")
        print(f"平均 PESQ: {avg_pesq:.4f}")
        if dnsmos_scorer is not None:
            avg_dnsmos = sum(dnsmos_scores) / len(dnsmos_scores) if len(dnsmos_scores) > 0 else float('nan')
            print(f"平均 DNSMOS OVRL: {avg_dnsmos:.4f} (count={len(dnsmos_scores)}, skipped={dnsmos_skipped})")
        print(f"{'='*60}\n")
        generator.train()
        return _build_validation_metrics(
            avg_pesq,
            len(pesq_scores),
            total_files,
            dnsmos_scorer,
            dnsmos_scores,
            dnsmos_skipped,
        )

    clean_dirs, noisy_dirs = normalize_paired_dirs(
        validation_dirs_clean,
        validation_dirs_noisy,
        'input_test_clean_dir',
        'input_test_noisy_dir',
    )
    
    export_records = []
    total_files = 0
    
    for dir_idx, (validation_dir_clean, validation_dir_noisy) in enumerate(zip(clean_dirs, noisy_dirs)):
        # 获取所有音频文件，使用全部配对但最多900条
        noisy_files = [f for f in os.listdir(validation_dir_noisy)
                       if is_audio_file(f) and os.path.isfile(os.path.join(validation_dir_noisy, f))]

        # 仅保留在干净目录中也存在的配对文件，并按名称排序以保证可复现性
        paired_noisy_files = [f for f in noisy_files if os.path.exists(os.path.join(validation_dir_clean, f))]
        paired_noisy_files.sort()
        total_paired = len(paired_noisy_files)
        num_to_use = min(total_paired, 900)
        files_to_process = paired_noisy_files[:num_to_use]
        
        total_files += len(files_to_process)

        print(f"\n{'='*60}")
        print(f"验证目录 {dir_idx+1}/{len(clean_dirs)} 推理: {validation_dir_clean}")
        print(f"处理 {len(files_to_process)}/{total_paired} 个配对文件 (最多900条)...")
        print(f"{'='*60}")
        
        for filename in tqdm(files_to_process, desc=f"验证目录{dir_idx+1}推理", unit="file"):
            try:
                noisy_path = os.path.join(validation_dir_noisy, filename)
                clean_path = os.path.join(validation_dir_clean, filename)
                output_path = os.path.join(temp_output_dir, f"dir{dir_idx}_{filename}")
                
                # 检查对应的干净音频是否存在
                if not os.path.exists(clean_path):
                    print(f"Warning: Clean file not found for {filename}, skipping...")
                    continue
                
                _enhance_audio_file(
                    generator,
                    noisy_path,
                    output_path,
                    h,
                    device,
                    precision=precision,
                    use_chunking=use_chunking,
                    chunk_seconds=chunk_seconds,
                    overlap_ratio=overlap_ratio,
                )
                export_records.append({
                    'clean_path': clean_path,
                    'noisy_path': noisy_path,
                    'output_path': output_path,
                    'label': noisy_path,
                })
                    
            except Exception as e:
                print(f"Error exporting {filename}: {str(e)}")
                continue

    avg_pesq, pesq_scores, dnsmos_scores, dnsmos_skipped = _evaluate_validation_exports(
        export_records,
        h,
        dnsmos_scorer,
    )
    
    print(f"\n所有验证目录完成: 推理成功 {len(export_records)}/{total_files}, PESQ {len(pesq_scores)}/{len(export_records)}")
    print(f"平均 PESQ: {avg_pesq:.4f}")
    if dnsmos_scorer is not None:
        avg_dnsmos = sum(dnsmos_scores) / len(dnsmos_scores) if len(dnsmos_scores) > 0 else float('nan')
        print(f"平均 DNSMOS OVRL: {avg_dnsmos:.4f} (count={len(dnsmos_scores)}, skipped={dnsmos_skipped})")
    print(f"{'='*60}\n")
    
    generator.train()
    
    return _build_validation_metrics(
        avg_pesq,
        len(pesq_scores),
        total_files,
        dnsmos_scorer,
        dnsmos_scores,
        dnsmos_skipped,
    )


def train(rank, a, h):
    if h.num_gpus > 1:
        init_process_group(backend=h.dist_config['dist_backend'], init_method=h.dist_config['dist_url'],
                           world_size=h.dist_config['world_size'] * h.num_gpus, rank=rank)

    ckpt_log_lines = []

    def ckpt_log(message):
        _ckpt_log(rank, message, ckpt_log_lines)

    torch.cuda.manual_seed(h.seed)
    device = torch.device('cuda:{:d}'.format(rank))
    precision = _normalize_precision(getattr(h, 'precision', 'fp32'))
    if precision == 'bf16' and hasattr(torch.cuda, 'is_bf16_supported') and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 precision was requested, but the current CUDA device does not report BF16 support.')
    use_grad_scaler = precision == 'fp16'
    scaler_g = torch.cuda.amp.GradScaler(enabled=use_grad_scaler)
    scaler_d = torch.cuda.amp.GradScaler(enabled=use_grad_scaler)

    generator = MPNet(h).to(device)
    discriminator = MetricDiscriminator().to(device)

    if rank == 0:
        print(generator)
        num_params = 0
        for p in generator.parameters():
            num_params += p.numel()
        print('Total Parameters: {:.3f}M'.format(num_params/1e6))
        os.makedirs(a.checkpoint_path, exist_ok=True)
        print("checkpoints directory : ", a.checkpoint_path)
        print(f"Training precision : {precision}")
        ckpt_log(f"checkpoint_path={a.checkpoint_path}")
        ckpt_log(f"init_generator_ckpt={a.init_generator_ckpt}")
        ckpt_log(f"init_discriminator_ckpt={a.init_discriminator_ckpt}")

    cp_g = None
    cp_do = None
    if os.path.isdir(a.checkpoint_path):
        cp_g = scan_checkpoint(a.checkpoint_path, 'g_')
        cp_do = scan_checkpoint(a.checkpoint_path, 'do_')
        ckpt_log(f"scanned resume checkpoints: g={cp_g}, do={cp_do}")
    
    steps = 0
    state_dict_do = None
    if cp_g is None or cp_do is None:
        last_epoch = -1
        ckpt_log("resume checkpoint pair not found under checkpoint_path; entering finetune/init mode")
        if a.init_generator_ckpt is not None:
            try:
                ckpt_log(f"loading generator init checkpoint from {a.init_generator_ckpt}")
                init_state_dict_g = load_checkpoint(a.init_generator_ckpt, device)
                generator.load_state_dict(_extract_model_state(init_state_dict_g, 'generator'))
                ckpt_log(f"generator init loaded successfully from {a.init_generator_ckpt}")
            except Exception as e:
                ckpt_log(f"ERROR loading generator init checkpoint from {a.init_generator_ckpt}: {e}")
                raise
        else:
            ckpt_log("no init_generator_ckpt provided; generator will start from random weights")

        if a.init_discriminator_ckpt is not None:
            try:
                ckpt_log(f"loading discriminator init checkpoint from {a.init_discriminator_ckpt}")
                init_state_dict_do = load_checkpoint(a.init_discriminator_ckpt, device)
                discriminator.load_state_dict(_extract_model_state(init_state_dict_do, 'discriminator'))
                ckpt_log(f"discriminator init loaded successfully from {a.init_discriminator_ckpt}")
            except Exception as e:
                ckpt_log(f"ERROR loading discriminator init checkpoint from {a.init_discriminator_ckpt}: {e}")
                raise
        else:
            ckpt_log("no init_discriminator_ckpt provided; discriminator will start from random weights")
    else:
        try:
            ckpt_log(f"resume mode detected; loading generator checkpoint from {cp_g}")
            state_dict_g = load_checkpoint(cp_g, device)
            ckpt_log(f"resume mode detected; loading discriminator/optimizer checkpoint from {cp_do}")
            state_dict_do = load_checkpoint(cp_do, device)
            generator.load_state_dict(_extract_model_state(state_dict_g, 'generator'))
            discriminator.load_state_dict(_extract_model_state(state_dict_do, 'discriminator'))
            steps = state_dict_do['steps'] + 1
            last_epoch = state_dict_do['epoch']
            ckpt_log(f"resume load successful: steps={steps}, last_epoch={last_epoch}")
        except Exception as e:
            ckpt_log(f"ERROR during resume checkpoint loading: {e}")
            raise
    
    if h.num_gpus > 1:
        generator = DistributedDataParallel(generator, device_ids=[rank]).to(device)
        discriminator = DistributedDataParallel(discriminator, device_ids=[rank]).to(device)

    optim_g = torch.optim.AdamW(generator.parameters(), h.learning_rate, betas=[h.adam_b1, h.adam_b2])
    optim_d = torch.optim.AdamW(discriminator.parameters(), h.learning_rate, betas=[h.adam_b1, h.adam_b2])

    if state_dict_do is not None:
        optim_g.load_state_dict(state_dict_do['optim_g'])
        optim_d.load_state_dict(state_dict_do['optim_d'])
        if use_grad_scaler:
            scaler_g_state = state_dict_do.get('scaler_g')
            scaler_d_state = state_dict_do.get('scaler_d')
            if scaler_g_state is not None:
                scaler_g.load_state_dict(scaler_g_state)
            if scaler_d_state is not None:
                scaler_d.load_state_dict(scaler_d_state)

    warmup_epochs = int(max(0, getattr(a, 'warmup_epochs', 0)))
    lr_step_size = 30
    lr_gamma = 0.5
    if warmup_epochs > 0:
        scheduler_g = None
        scheduler_d = None
    else:
        # 每30个epoch将学习率减半
        scheduler_g = torch.optim.lr_scheduler.StepLR(optim_g, step_size=lr_step_size, gamma=lr_gamma, last_epoch=last_epoch)
        scheduler_d = torch.optim.lr_scheduler.StepLR(optim_d, step_size=lr_step_size, gamma=lr_gamma, last_epoch=last_epoch)

    training_indexes, validation_indexes, test_indexes = get_dataset_filelist(a)

    train_csv_paths = normalize_path_list(getattr(a, 'train_csv', None), name='train_csv')
    test_csv_paths = normalize_path_list(getattr(a, 'test_csv', None), name='test_csv')
    csv_mode = bool(train_csv_paths or test_csv_paths)
    validation_source = getattr(a, 'validation_source', 'test')

    # 打印数据集信息
    if rank == 0:
        print(f"\n{'='*60}")
        print(f"数据集信息:")
        print(f"训练样本数: {len(training_indexes)}")
        print(f"验证样本数: {len(validation_indexes)}")
        print(f"验证来源: {'训练集划分' if validation_source == 'train' else '测试/验证集'}")
        print(f"Target self normalize: {bool(getattr(h, 'target_self_normalize', False))}")
        print(f"Metric loss weight: {float(getattr(h, 'metric_loss_weight', 0.05))}")
        print(f"Discriminator relative magnitude: {bool(getattr(h, 'target_self_normalize', False))}")
        extra_file_inputs = []
        extra_file_inputs.extend(_normalize_extra_validation_inputs(getattr(h, 'extra_validation_noisy_files', None)))
        extra_file_inputs.extend(_normalize_extra_validation_inputs(getattr(a, 'extra_validation_noisy_files', None)))
        extra_dir_inputs = []
        extra_dir_inputs.extend(_normalize_extra_validation_dirs(getattr(h, 'extra_validation_noisy_dir', None)))
        extra_dir_inputs.extend(_normalize_extra_validation_dirs(getattr(h, 'extra_validation_noisy_dirs', None)))
        extra_dir_inputs.extend(_normalize_extra_validation_dirs(getattr(a, 'extra_validation_noisy_dir', None)))
        if extra_file_inputs or extra_dir_inputs:
            print(f"额外 noisy 验证文件: {len(extra_file_inputs)} 个显式文件, {len(extra_dir_inputs)} 个目录")
            print(f"额外 noisy 验证上限: {a.extra_validation_max_count}, seed: {a.extra_validation_sample_seed}")
        if validation_source == 'train':
            print(f"从训练集中划出验证样本上限: {a.validation_from_train_count}")
            print(f"验证抽样 seed: {a.validation_sample_seed}")

        if csv_mode:
            print(f"CSV 训练列表: {', '.join(train_csv_paths) if train_csv_paths else None}")
            if validation_source == 'train':
                print("CSV 验证列表: 从训练列表划出")
            else:
                print(f"CSV 验证列表: {', '.join(test_csv_paths) if test_csv_paths else None}")
        else:
            # 统计每个目录的样本数
            train_clean_dirs = normalize_path_list(a.input_train_clean_dir, name='input_train_clean_dir')
            train_noisy_dirs = normalize_path_list(a.input_train_noisy_dir, name='input_train_noisy_dir')
            for idx, (train_clean_dir, train_noisy_dir) in enumerate(zip(train_clean_dirs, train_noisy_dirs)):
                count = sum(1 for item in training_indexes if item[0] == idx)
                print(f"  - 数据集 {idx+1}: clean={train_clean_dir}, noisy={train_noisy_dir}: {count} 个训练样本")
        print(f"{'='*60}\n")

    trainset = Dataset(training_indexes, a.input_train_clean_dir, a.input_train_noisy_dir, h.segment_size, h.sampling_rate,
                       split=True, n_cache_reuse=0, shuffle=False if h.num_gpus > 1 else True, device=device,
                       target_self_normalize=getattr(h, 'target_self_normalize', False))

    train_sampler = DistributedSampler(trainset) if h.num_gpus > 1 else None

    train_loader = DataLoader(trainset, num_workers=h.num_workers, shuffle=False,
                              sampler=train_sampler,
                              batch_size=h.batch_size,
                              pin_memory=True,
                              drop_last=True)
    steps_per_epoch = len(train_loader)
    total_target_steps = steps_per_epoch * a.training_epochs
    warmup_steps = warmup_epochs * steps_per_epoch
    run_start_step = steps
    run_start_time = time.time()
    if rank == 0:
        # 创建临时验证输出目录
        temp_validation_dir = os.path.join(a.checkpoint_path, 'temp_validation')
        temp_extra_validation_dir = os.path.join(a.checkpoint_path, 'temp_extra_validation')
        validation_export_dir = os.path.join(a.checkpoint_path, 'validation_samples')
        print(f"Steps per epoch : {steps_per_epoch}")
        print(f"Target total steps : {total_target_steps}")
        print(f"Warmup epochs : {warmup_epochs}")
        print(f"Warmup steps : {warmup_steps}")
        if run_start_step > 0:
            print(f"Resuming from global step : {run_start_step}")

        wandb_run = None
        if getattr(a, 'wandb', False):
            if not _WANDB_AVAILABLE:
                print('wandb is not available (not installed). Continue without wandb logging.')
            else:
                run_name = a.wandb_run_name
                if run_name is None:
                    run_name = f"{a.group_name or 'train'}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

                tags = None
                if a.wandb_tags is not None and str(a.wandb_tags).strip() != '':
                    tags = [t.strip() for t in str(a.wandb_tags).split(',') if t.strip()]

                wandb_config = {}
                try:
                    wandb_config.update(dict(h))
                except Exception:
                    pass
                wandb_config.update({
                    'input_train_clean_dir': a.input_train_clean_dir,
                    'input_train_noisy_dir': a.input_train_noisy_dir,
                    'input_test_clean_dir': a.input_test_clean_dir,
                    'input_test_noisy_dir': a.input_test_noisy_dir,
                    'train_csv': a.train_csv,
                    'test_csv': a.test_csv,
                    'validation_source': a.validation_source,
                    'validation_from_train_count': a.validation_from_train_count,
                    'validation_sample_seed': a.validation_sample_seed,
                    'validation_dnsmos_enabled': a.validation_dnsmos_enabled,
                    'validation_dnsmos_path': a.validation_dnsmos_path,
                    'validation_use_chunking': a.validation_use_chunking,
                    'validation_chunk_seconds': a.validation_chunk_seconds,
                    'validation_chunk_overlap': a.validation_chunk_overlap,
                    'extra_validation_noisy_dir': a.extra_validation_noisy_dir,
                    'extra_validation_noisy_files': a.extra_validation_noisy_files,
                    'config_extra_validation_noisy_files': getattr(h, 'extra_validation_noisy_files', None),
                    'config_extra_validation_noisy_dirs': getattr(h, 'extra_validation_noisy_dirs', None),
                    'extra_validation_max_count': a.extra_validation_max_count,
                    'extra_validation_sample_seed': a.extra_validation_sample_seed,
                    'extra_validation_export_count': a.extra_validation_export_count,
                    'checkpoint_path': a.checkpoint_path,
                    'config': a.config,
                    'training_epochs': a.training_epochs,
                    'warmup_epochs': warmup_epochs,
                    'warmup_steps': warmup_steps,
                })

                wandb_run = wandb.init(
                    project=a.wandb_project,
                    entity=a.wandb_entity if a.wandb_entity else None,
                    name=run_name,
                    group=a.group_name if a.group_name else None,
                    notes=a.wandb_notes if a.wandb_notes else None,
                    tags=tags,
                    config=wandb_config,
                    dir=a.checkpoint_path,
                    resume='allow',
                )
                for line in ckpt_log_lines:
                    print(f"{line} [replayed_after_wandb_init]", flush=True)
        dnsmos_scorer = _init_validation_dnsmos_scorer(a, device)
    else:
        wandb_run = None
        dnsmos_scorer = None

    generator.train()
    discriminator.train()

    best_pesq = 0
    metric_loss_weight = float(getattr(h, 'metric_loss_weight', 0.05))
    if metric_loss_weight < 0.0:
        raise ValueError(f'metric_loss_weight must be >= 0, got {metric_loss_weight}')
    metric_loss_enabled = metric_loss_weight > 0.0
    use_relative_disc_mag = bool(getattr(h, 'target_self_normalize', False))

    for epoch in range(max(0, last_epoch), a.training_epochs):
        if rank == 0:
            start = time.time()
            print("Epoch: {}".format(epoch+1))

        if h.num_gpus > 1:
            train_sampler.set_epoch(epoch)

        for i, batch in enumerate(train_loader):
            if warmup_epochs > 0:
                current_lr = _step_lr(
                    h.learning_rate,
                    steps,
                    warmup_steps,
                    epoch,
                    warmup_epochs,
                    step_size=lr_step_size,
                    gamma=lr_gamma,
                )
                _set_optimizer_lr(optim_g, current_lr)
                _set_optimizer_lr(optim_d, current_lr)

            if rank == 0:
                start_b = time.time()
            clean_audio, noisy_audio = batch
            clean_audio = torch.autograd.Variable(clean_audio.to(device, non_blocking=True))
            noisy_audio = torch.autograd.Variable(noisy_audio.to(device, non_blocking=True))
            one_labels = torch.ones(h.batch_size).to(device, non_blocking=True)

            clean_mag, clean_pha, clean_com = mag_pha_stft(clean_audio, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
            noisy_mag, noisy_pha, noisy_com = mag_pha_stft(noisy_audio, h.n_fft, h.hop_size, h.win_size, h.compress_factor)

            with _autocast_context(device, precision):
                mag_g, pha_g, com_g = generator(noisy_mag, noisy_pha)
            mag_g = mag_g.float()
            pha_g = pha_g.float()
            com_g = com_g.float()

            audio_g = mag_pha_istft(mag_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
            mag_g_hat, pha_g_hat, com_g_hat = mag_pha_stft(audio_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)

            batch_pesq_score = None
            loss_disc_all = clean_mag.new_tensor(0.0)
            if metric_loss_enabled:
                if use_relative_disc_mag:
                    disc_clean_mag = _relative_mag_for_discriminator(clean_mag)
                    disc_mag_g_hat = _relative_mag_for_discriminator(mag_g_hat)
                else:
                    disc_clean_mag = clean_mag
                    disc_mag_g_hat = mag_g_hat

                audio_list_r, audio_list_g = list(clean_audio.cpu().numpy()), list(audio_g.detach().cpu().numpy())
                batch_pesq_score = batch_pesq(audio_list_r, audio_list_g, h.sampling_rate)

                # Discriminator
                optim_d.zero_grad()
                with _autocast_context(device, precision):
                    metric_r = discriminator(disc_clean_mag, disc_clean_mag)
                    metric_g = discriminator(disc_clean_mag, disc_mag_g_hat.detach())
                    loss_disc_r = F.mse_loss(one_labels, metric_r.flatten())

                    if batch_pesq_score is not None:
                        loss_disc_g = F.mse_loss(batch_pesq_score.to(device), metric_g.flatten())
                    else:
                        print('pesq is None!')
                        loss_disc_g = 0

                    loss_disc_all = (loss_disc_r + loss_disc_g).float()

                if use_grad_scaler:
                    scaler_d.scale(loss_disc_all).backward()
                    scaler_d.step(optim_d)
                    scaler_d.update()
                else:
                    loss_disc_all.backward()
                    optim_d.step()
            
            # Generator
            optim_g.zero_grad()

            # L2 Magnitude Loss
            loss_mag = F.mse_loss(clean_mag, mag_g)
            # Anti-wrapping Phase Loss
            loss_ip, loss_gd, loss_iaf = phase_losses(clean_pha, pha_g)
            loss_pha = loss_ip + loss_gd + loss_iaf
            # L2 Complex Loss
            loss_com = F.mse_loss(clean_com, com_g) * 2
            # L2 Consistency Loss
            loss_stft = F.mse_loss(com_g, com_g_hat) * 2
            # Time Loss
            loss_time = F.l1_loss(clean_audio, audio_g)
            # Metric Loss
            loss_metric = clean_mag.new_tensor(0.0)
            if metric_loss_enabled:
                with _autocast_context(device, precision):
                    metric_g = discriminator(disc_clean_mag, disc_mag_g_hat)
                    loss_metric = F.mse_loss(metric_g.flatten(), one_labels)
                loss_metric = loss_metric.float()

            loss_gen_all = loss_mag * 0.9 + loss_pha * 0.3  + loss_com * 0.1 + loss_stft * 0.1 + loss_metric * metric_loss_weight + loss_time * 0.2

            if use_grad_scaler:
                scaler_g.scale(loss_gen_all).backward()
                scaler_g.step(optim_g)
                scaler_g.update()
            else:
                loss_gen_all.backward()
                optim_g.step()

            if rank == 0:
                current_completed_steps = min(steps + 1, total_target_steps)
                run_processed_steps = max(current_completed_steps - run_start_step, 1)
                elapsed_time = time.time() - run_start_time
                avg_step_time = elapsed_time / run_processed_steps
                remaining_steps = max(total_target_steps - current_completed_steps, 0)
                eta_time = avg_step_time * remaining_steps
                progress = 100.0 * current_completed_steps / max(total_target_steps, 1)

                # STDOUT logging
                if steps % a.stdout_interval == 0:
                    with torch.no_grad():
                        metric_error = float(loss_metric.detach().item())
                        mag_error = F.mse_loss(clean_mag, mag_g).item()
                        ip_error, gd_error, iaf_error = phase_losses(clean_pha, pha_g)
                        pha_error = (ip_error + gd_error + iaf_error).item()
                        com_error = F.mse_loss(clean_com, com_g).item()
                        time_error = F.l1_loss(clean_audio, audio_g).item()
                        stft_error = F.mse_loss(com_g, com_g_hat).item()

                    batch_time = time.time() - start_b
                    current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

                    log_msg = 'Time: {}, Steps: {:d}/{:d} ({:5.2f}%), Gen Loss: {:4.3f}, Disc Loss: {:4.3f}, Metric loss: {:4.3f}, Magnitude Loss: {:4.3f}, Phase Loss: {:4.3f}, Complex Loss: {:4.3f}, Time Loss: {:4.3f}, STFT Loss: {:4.3f}, s/b: {:4.3f}, elapsed: {}, eta: {}'.format(
                        current_time, current_completed_steps, total_target_steps, progress, loss_gen_all, loss_disc_all, metric_error, mag_error, pha_error, com_error, time_error, stft_error, batch_time, _format_duration(elapsed_time), _format_duration(eta_time))
                    print(log_msg)

                # checkpointing
                if steps % a.checkpoint_interval == 0 and steps != 0:
                    checkpoint_path = "{}/g_{:08d}".format(a.checkpoint_path, steps)
                    save_checkpoint(checkpoint_path,
                                    {'generator': (generator.module if h.num_gpus > 1 else generator).state_dict()})
                    checkpoint_path = "{}/do_{:08d}".format(a.checkpoint_path, steps)
                    save_checkpoint(checkpoint_path, 
                                    {'discriminator': (discriminator.module if h.num_gpus > 1 else discriminator).state_dict(),
                                     'optim_g': optim_g.state_dict(), 'optim_d': optim_d.state_dict(), 'steps': steps,
                                     'epoch': epoch,
                                     'scaler_g': scaler_g.state_dict() if use_grad_scaler else None,
                                     'scaler_d': scaler_d.state_dict() if use_grad_scaler else None})

                # summary logging (wandb only)
                if steps % a.summary_interval == 0:
                    with torch.no_grad():
                        metric_error = float(loss_metric.detach().item())
                        mag_error = F.mse_loss(clean_mag, mag_g).item()
                        ip_error, gd_error, iaf_error = phase_losses(clean_pha, pha_g)
                        pha_error = (ip_error + gd_error + iaf_error).item()
                        com_error = F.mse_loss(clean_com, com_g).item()
                        time_error = F.l1_loss(clean_audio, audio_g).item()
                        stft_error = F.mse_loss(com_g, com_g_hat).item()

                    if wandb_run is not None:
                        log_data = {
                            'train/generator_loss': float(loss_gen_all.item()),
                            'train/discriminator_loss': float(loss_disc_all.item()),
                            'train/lr_generator': float(optim_g.param_groups[0]['lr']),
                            'train/lr_discriminator': float(optim_d.param_groups[0]['lr']),
                            'train/metric_loss': float(metric_error),
                            'train/magnitude_loss': float(mag_error),
                            'train/phase_loss': float(pha_error),
                            'train/complex_loss': float(com_error),
                            'train/time_loss': float(time_error),
                            'train/consistency_loss': float(stft_error),
                            'train/elapsed_sec': float(elapsed_time),
                            'train/eta_sec': float(eta_time),
                            'train/progress_pct': float(progress),
                        }
                        if batch_pesq_score is not None:
                            try:
                                log_data['train/batch_pesq_norm'] = float(batch_pesq_score.mean().item())
                            except Exception:
                                pass
                        wandb.log(log_data, step=steps)

                # Validation
                if steps % a.validation_interval == 0 and steps != 0:
                    torch.cuda.empty_cache()
                    
                    # 使用 inference 方式进行验证
                    validation_metrics = run_validation_inference(
                        generator.module if h.num_gpus > 1 else generator,
                        a.input_test_clean_dir,
                        a.input_test_noisy_dir,
                        temp_validation_dir,
                        h,
                        device,
                        validation_pairs=validation_indexes,
                        precision=precision,
                        dnsmos_scorer=dnsmos_scorer,
                        use_chunking=bool(int(a.validation_use_chunking)),
                        chunk_seconds=float(a.validation_chunk_seconds),
                        overlap_ratio=float(a.validation_chunk_overlap),
                    )
                    val_pesq_score = float(validation_metrics.get('pesq', 0.0))
                    val_dnsmos_score = validation_metrics.get('dnsmos_ovrl')

                    extra_validation_metrics = None
                    extra_dnsmos_score = None
                    extra_validation_paths = _resolve_extra_validation_audio_paths(a, h)
                    if extra_validation_paths:
                        extra_validation_metrics = run_extra_validation_noisy_dnsmos(
                            generator.module if h.num_gpus > 1 else generator,
                            extra_validation_paths,
                            temp_extra_validation_dir,
                            h,
                            device,
                            precision=precision,
                            dnsmos_scorer=dnsmos_scorer,
                            use_chunking=bool(int(a.validation_use_chunking)),
                            chunk_seconds=float(a.validation_chunk_seconds),
                            overlap_ratio=float(a.validation_chunk_overlap),
                            export_root_dir=validation_export_dir,
                            step=steps,
                            export_count=a.extra_validation_export_count,
                        )
                        if extra_validation_metrics is not None:
                            extra_dnsmos_score = extra_validation_metrics.get('dnsmos_ovrl')
                    
                    # 输出到控制台
                    pesq_msg = 'Steps: {:d}/{:d} ({:5.2f}%), PESQ Score: {:4.3f}, s/b: {:4.3f}, elapsed: {}, eta: {}'.format(
                        current_completed_steps, total_target_steps, progress, val_pesq_score, time.time() - start_b,
                        _format_duration(elapsed_time), _format_duration(eta_time))
                    if val_dnsmos_score is not None:
                        pesq_msg += ', DNSMOS OVRL: {:4.3f}'.format(float(val_dnsmos_score))
                    if extra_dnsmos_score is not None:
                        pesq_msg += ', Extra DNSMOS OVRL: {:4.3f}'.format(float(extra_dnsmos_score))
                    print(pesq_msg)

                    if wandb_run is not None:
                        validation_log = {
                            'validation/pesq': float(val_pesq_score),
                            'validation/epoch': int(epoch + 1),
                            'validation/pesq_count': int(validation_metrics.get('pesq_count', 0)),
                            'validation/size': int(validation_metrics.get('validation_size', 0)),
                        }
                        if val_dnsmos_score is not None:
                            validation_log.update({
                                'validation/dnsmos_ovrl': float(val_dnsmos_score),
                                'validation/dnsmos_count': int(validation_metrics.get('dnsmos_count', 0)),
                                'validation/dnsmos_skipped': int(validation_metrics.get('dnsmos_skipped', 0)),
                            })
                        if extra_validation_metrics is not None:
                            validation_log.update({
                                'extra_validation/size': int(extra_validation_metrics.get('validation_size', 0)),
                                'extra_validation/inference_count': int(extra_validation_metrics.get('inference_count', 0)),
                                'extra_validation/dnsmos_count': int(extra_validation_metrics.get('dnsmos_count', 0)),
                                'extra_validation/dnsmos_skipped': int(extra_validation_metrics.get('dnsmos_skipped', 0)),
                                'extra_validation/export_count': int(extra_validation_metrics.get('export_count', 0)),
                            })
                            if extra_dnsmos_score is not None:
                                validation_log['extra_validation/dnsmos_ovrl'] = float(extra_dnsmos_score)
                        wandb.log(validation_log, step=steps)

                    _export_validation_samples(
                        temp_validation_dir,
                        validation_export_dir,
                        steps,
                        a.validation_export_count,
                    )
                    
                    # 清理临时文件
                    for cleanup_dir in (temp_validation_dir, temp_extra_validation_dir):
                        if os.path.exists(cleanup_dir):
                            shutil.rmtree(cleanup_dir)
                    
                    if epoch >= a.best_checkpoint_start_epoch:
                        if val_pesq_score > best_pesq:
                            best_pesq = val_pesq_score
                            best_checkpoint_path = "{}/g_best".format(a.checkpoint_path)
                            save_checkpoint(best_checkpoint_path,
                                        {'generator': (generator.module if h.num_gpus > 1 else generator).state_dict()})

            steps += 1

        if warmup_epochs > 0:
            current_lr_g = float(optim_g.param_groups[0]['lr'])
            current_lr_d = float(optim_d.param_groups[0]['lr'])
        else:
            scheduler_g.step()
            scheduler_d.step()
            current_lr_g = scheduler_g.get_last_lr()[0]
            current_lr_d = scheduler_d.get_last_lr()[0]

        if rank == 0:
            print('Time taken for epoch {} is {} sec'.format(epoch + 1, int(time.time() - start)))
            print('Current Learning Rate - Generator: {:.2e}, Discriminator: {:.2e}\n'.format(current_lr_g, current_lr_d))

            if wandb_run is not None:
                wandb.log({'train/lr_generator_epoch': float(current_lr_g),
                           'train/lr_discriminator_epoch': float(current_lr_d),
                           'train/epoch': int(epoch + 1)}, step=steps)

    if rank == 0 and wandb_run is not None:
        try:
            wandb.finish()
        except Exception:
            pass


def main():
    print('Initializing Training Process..')

    parser = argparse.ArgumentParser()

    parser.add_argument('--group_name', default=None)
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--wandb_project', default='MP-SENet')
    parser.add_argument('--wandb_entity', default=None)
    parser.add_argument('--wandb_run_name', default=None)
    parser.add_argument('--wandb_tags', default=None)
    parser.add_argument('--wandb_notes', default=None)
    multi_path_help = 'Accepts one path, whitespace-separated paths, or comma/newline-separated paths.'
    parser.add_argument('--input_train_clean_dir', '--input_train_clean_dirs', nargs='+',
                        default='/home/ccds-jmzhang/data/RATS/train/clean',
                        help=f'Training clean directory list. {multi_path_help}')
    parser.add_argument('--input_train_noisy_dir', '--input_train_noisy_dirs', nargs='+',
                        default='/home/ccds-jmzhang/data/RATS/train/noisy',
                        help=f'Training noisy directory list. {multi_path_help}')
    parser.add_argument('--input_test_clean_dir', '--input_test_clean_dirs', nargs='+',
                        default='/home/ccds-jmzhang/data/RATS/valid/clean',
                        help=f'Validation/test clean directory list. {multi_path_help}')
    parser.add_argument('--input_test_noisy_dir', '--input_test_noisy_dirs', nargs='+',
                        default='/home/ccds-jmzhang/data/RATS/valid/noisy',
                        help=f'Validation/test noisy directory list. {multi_path_help}')
    parser.add_argument('--train_csv', nargs='+', default=None,
                        help=f'Training CSV manifest list. {multi_path_help}')
    parser.add_argument('--test_csv', nargs='+', default=None,
                        help=f'Validation/test CSV manifest list. {multi_path_help}')
    parser.add_argument('--validation_source', '--validation_mode', default='test', choices=['test', 'train'],
                        help='Validation data source: test uses input_test_* or test_csv; train holds out validation pairs from the training set/list.')
    parser.add_argument('--validation_from_train_count', default=200, type=int,
                        help='Number of validation pairs to hold out from training data when --validation_source train.')
    parser.add_argument('--validation_sample_seed', default=1234, type=int,
                        help='Seed used when sampling validation pairs.')
    parser.add_argument('--checkpoint_path', default='/home/ccds-jmzhang/MP-SENet/exp/RATS/channel_A')
    parser.add_argument('--init_generator_ckpt', default=None,
                        help='Initialize generator from this checkpoint when checkpoint_path has no resumable g_/do_ pair.')
    parser.add_argument('--init_discriminator_ckpt', default=None,
                        help='Initialize discriminator from this checkpoint when checkpoint_path has no resumable g_/do_ pair.')
    parser.add_argument('--config', default='/home/ccds-jmzhang/MP-SENet/config.json')
    parser.add_argument('--training_epochs', default=400, type=int)
    parser.add_argument('--warmup_epochs', default=0, type=int,
                        help='Number of epochs to convert into step-level linear LR warmup. Use 0 to disable warmup.')
    parser.add_argument('--stdout_interval', default=5, type=int)
    parser.add_argument('--checkpoint_interval', default=2000, type=int)
    parser.add_argument('--summary_interval', default=100, type=int)
    parser.add_argument('--validation_interval', default=2000, type=int)
    parser.add_argument('--validation_export_count', default=0, type=int,
                        help='Number of validation enhanced audio files to keep under checkpoint_path/validation_samples for each validation run.')
    parser.add_argument('--extra_validation_noisy_dir', '--extra_validation_noisy_dirs',
                        dest='extra_validation_noisy_dir', nargs='+', default=None,
                        help=f'Optional extra noisy-only validation directory list. DNSMOS is reported as extra_validation/* in wandb. {multi_path_help}')
    parser.add_argument('--extra_validation_noisy_files', '--extra_validation_noisy_file',
                        dest='extra_validation_noisy_files', nargs='+', default=None,
                        help=f'Optional extra noisy-only validation file list. Combined with config extra_validation_noisy_files. {multi_path_help}')
    parser.add_argument('--extra_validation_max_count', default=None, type=int,
                        help='Maximum number of extra noisy validation files per validation run. Defaults to config extra_validation_max_count or 1000. Set <=0 to disable.')
    parser.add_argument('--extra_validation_sample_seed', default=None, type=int,
                        help='Seed used when sampling the extra noisy validation set. Defaults to validation_sample_seed.')
    parser.add_argument('--extra_validation_export_count', default=None, type=int,
                        help='Number of extra noisy DNSMOS enhanced audio files to keep. Defaults to 0 because this set is metric-only.')
    parser.add_argument('--validation_dnsmos_enabled', default=1, type=int, choices=[0, 1],
                        help='Set to 1 to compute DNSMOS OVRL on enhanced validation audio using GPU ONNX Runtime.')
    parser.add_argument('--validation_dnsmos_path',
                        default='/home/ccds-jmzhang/MP-SENet/dnsmos/DNSMOS',
                        help='Directory containing DNSMOS sig_bak_ovr.onnx.')
    parser.add_argument('--validation_use_chunking', default=1, type=int, choices=[0, 1],
                        help='Set to 1 to run validation inference in chunks when audio is longer than the chunk size.')
    parser.add_argument('--validation_chunk_seconds', default=20.0, type=float,
                        help='Validation inference chunk size in seconds. Shorter audio is processed as a whole.')
    parser.add_argument('--validation_chunk_overlap', default=0.5, type=float,
                        help='Validation inference chunk overlap ratio.')
    parser.add_argument('--best_checkpoint_start_epoch', default=20, type=int)
    parser.add_argument('--precision', default=None, choices=['fp32', 'fp16', 'bf16'],
                        help='Training precision. Use fp32 for full precision, or fp16/bf16 for AMP.')
    parser.add_argument('--fp16', dest='precision', action='store_const', const='fp16',
                        help='Shortcut for --precision fp16')
    parser.add_argument('--bf16', dest='precision', action='store_const', const='bf16',
                        help='Shortcut for --precision bf16')
    parser.add_argument('--full-precision', dest='precision', action='store_const', const='fp32',
                        help='Shortcut for --precision fp32')

    # Config override arguments
    parser.add_argument('--num_gpus', default=None, type=int, help='Override num_gpus in config')
    parser.add_argument('--batch_size', default=None, type=int, help='Override batch_size in config')
    parser.add_argument('--learning_rate', default=None, type=float, help='Override learning_rate in config')
    parser.add_argument('--adam_b1', default=None, type=float, help='Override adam_b1 in config')
    parser.add_argument('--adam_b2', default=None, type=float, help='Override adam_b2 in config')
    parser.add_argument('--lr_decay', default=None, type=float, help='Override lr_decay in config')
    parser.add_argument('--seed', default=None, type=int, help='Override seed in config')
    parser.add_argument('--dense_channel', default=None, type=int, help='Override dense_channel in config')
    parser.add_argument('--compress_factor', default=None, type=float, help='Override compress_factor in config')
    parser.add_argument('--num_tsconformers', default=None, type=int, help='Override num_tsconformers in config')
    parser.add_argument('--beta', default=None, type=float, help='Override beta in config')
    parser.add_argument('--target_self_normalize', default=None, type=int, choices=[0, 1],
                        help='Override target_self_normalize in config. 1 normalizes clean/target with its own RMS.')
    parser.add_argument('--metric_loss_weight', default=None, type=float,
                        help='Override metric_loss_weight in config. Set 0 to disable metric discriminator loss/training.')
    parser.add_argument('--sampling_rate', default=None, type=int, help='Override sampling_rate in config')
    parser.add_argument('--segment_size', default=None, type=int, help='Override segment_size in config')
    parser.add_argument('--n_fft', default=None, type=int, help='Override n_fft in config')
    parser.add_argument('--hop_size', default=None, type=int, help='Override hop_size in config')
    parser.add_argument('--win_size', default=None, type=int, help='Override win_size in config')
    parser.add_argument('--num_workers', default=None, type=int, help='Override num_workers in config')

    a = parser.parse_args()

    for path_arg in (
        'input_train_clean_dir',
        'input_train_noisy_dir',
        'input_test_clean_dir',
        'input_test_noisy_dir',
        'train_csv',
        'test_csv',
        'extra_validation_noisy_dir',
        'extra_validation_noisy_files',
    ):
        _canonicalize_path_arg(a, path_arg)

    with open(a.config) as f:
        data = f.read()

    json_config = json.loads(data)
    h = AttrDict(json_config)

    # Override config with command line arguments
    config_override_keys = [
        'num_gpus', 'batch_size', 'learning_rate', 'adam_b1', 'adam_b2', 'lr_decay',
        'seed', 'dense_channel', 'compress_factor', 'num_tsconformers', 'beta', 'precision',
        'target_self_normalize', 'metric_loss_weight', 'sampling_rate', 'segment_size', 'n_fft', 'hop_size', 'win_size', 'num_workers'
    ]
    overridden = []
    for key in config_override_keys:
        val = getattr(a, key, None)
        if val is not None:
            setattr(h, key, val)
            overridden.append(f'{key}={val}')
    if overridden:
        print(f'Config overrides: {", ".join(overridden)}')

    a.warmup_epochs = int(max(0, a.warmup_epochs))
    if a.extra_validation_max_count is None:
        a.extra_validation_max_count = int(getattr(h, 'extra_validation_max_count', 1000))
    if a.extra_validation_sample_seed is None:
        a.extra_validation_sample_seed = int(getattr(h, 'extra_validation_sample_seed', a.validation_sample_seed))
    if a.extra_validation_export_count is None:
        a.extra_validation_export_count = int(getattr(h, 'extra_validation_export_count', 0))
    h.warmup_epochs = a.warmup_epochs
    h.precision = _normalize_precision(getattr(h, 'precision', 'fp32'))
    _resolve_num_gpus(h)

    build_env(a.config, 'config.json', a.checkpoint_path)
    try:
        os.makedirs(a.checkpoint_path, exist_ok=True)
        with open(os.path.join(a.checkpoint_path, 'config.json'), 'w') as f:
            json.dump(dict(h), f, indent=4)
    except Exception as e:
        print(f'Warning: failed to write overridden config to checkpoint_path: {e}')

    torch.manual_seed(h.seed)
    torch.cuda.manual_seed(h.seed)
    h.batch_size = int(h.batch_size / h.num_gpus)
    print('Batch size per GPU :', h.batch_size)

    if h.num_gpus > 1:
        h.dist_config['dist_url'] = _randomize_dist_url_port(h.dist_config['dist_url'])
        print(f"Using dist_url: {h.dist_config['dist_url']}")
        mp.spawn(train, nprocs=h.num_gpus, args=(a, h,))
    else:
        train(0, a, h)


if __name__ == '__main__':
    main()

'''


python /home/users/ntu/ccdsjmzh/scratch/MP-SENet/MP-SENet_original/train.py

'''
