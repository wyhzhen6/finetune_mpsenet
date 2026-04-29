import argparse
import os
import time
import json

import numpy as np
import soundfile as sf
import torch

import inference as mp_infer


def str2bool(v):
    return v.lower() in ("true", "1", "yes", "y")


def main():
    parser = argparse.ArgumentParser(description="Measure Real-Time Factor (RTF) of MP-SENet inference")
    parser.add_argument("--input_dir", type=str, required=True, help="Input noisy audio directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output enhanced audio directory")
    parser.add_argument("--checkpoint_file", type=str, required=True, help="Path to model checkpoint file")
    parser.add_argument("--config_file", type=str, required=True, help="Path to config JSON file")
    parser.add_argument("--use_chunking", type=str2bool, default=True, help="Whether to use chunk-based processing")
    parser.add_argument("--overlap_ratio", type=float, default=0.5, help="Overlap ratio for chunking")
    parser.add_argument("--max_segment_length", type=int, default=320000, help="Maximum segment length (in samples)")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for chunk processing")
    args = parser.parse_args()

    if not mp_infer.setup_inference(args.checkpoint_file, args.config_file):
        return

    input_dir = args.input_dir
    output_dir = args.output_dir

    if not os.path.exists(input_dir):
        print(f"Input directory does not exist: {input_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    audio_extensions = (".wav", ".WAV", ".flac", ".FLAC", ".mp3", ".MP3", ".m4a", ".M4A")

    all_files = os.listdir(input_dir)
    test_files = [f for f in sorted(all_files)
                  if os.path.isfile(os.path.join(input_dir, f)) and f.endswith(audio_extensions)]

    print(f"Directory: {input_dir}")
    print(f"Total files in directory: {len(all_files)}")
    print(f"Audio files found: {len(test_files)}")

    if len(test_files) == 0:
        print("No audio files found for RTF test.")
        return

    model = mp_infer.MPNet(mp_infer.h).to(mp_infer.device)
    state_dict = mp_infer.load_checkpoint(args.checkpoint_file, mp_infer.device)
    model.load_state_dict(state_dict["generator"])
    model.eval()

    total_audio_duration = 0.0
    total_process_time = 0.0
    per_file_results = []

    print("=" * 60)
    print("Starting MP-SENet RTF test")
    print("=" * 60)
    print(f"Using device: {mp_infer.device}")
    print(f"Use chunking: {args.use_chunking}")
    if args.use_chunking:
        print(f"Segment length: {args.max_segment_length / mp_infer.h.sampling_rate:.1f}s")
        print(f"Overlap ratio: {args.overlap_ratio:.1%}")
        print(f"Batch size: {args.batch_size}")

    for idx, name in enumerate(test_files, 1):
        input_path = os.path.join(input_dir, name)
        output_path = os.path.join(output_dir, name)

        print(f"\n[{idx}/{len(test_files)}] Processing: {name}")

        info = sf.info(input_path)
        audio_duration = info.frames / float(info.samplerate)
        print(f"  Audio duration: {audio_duration:.2f}s")

        is_warmup = idx == 1

        if mp_infer.device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        ok = mp_infer.inference_single_file(
            model=model,
            input_file=input_path,
            output_file=output_path,
            max_length=args.max_segment_length,
            batch_size=args.batch_size,
            use_chunking=args.use_chunking,
            overlap_ratio=args.overlap_ratio,
        )

        if mp_infer.device.type == "cuda":
            torch.cuda.synchronize()
        process_time = time.perf_counter() - start_time

        if not ok:
            print("  Failed to process file, skipping RTF record.")
            continue

        rtf = process_time / audio_duration
        print(f"  Process time: {process_time:.2f}s")
        print(f"  RTF: {rtf:.4f}", end="")
        if rtf < 1.0:
            print(f"  ({1.0 / rtf:.2f}x faster than real-time)")
        else:
            print(f"  ({rtf:.2f}x slower than real-time)")

        if not is_warmup:
            total_audio_duration += audio_duration
            total_process_time += process_time
            per_file_results.append({
                "file": name,
                "audio_duration": audio_duration,
                "process_time": process_time,
                "rtf": rtf,
            })
        else:
            print("  (Warmup file, excluded from statistics)")

    if len(per_file_results) == 0 or total_audio_duration == 0:
        print("No files included in RTF statistics (only warmup or failures).")
        return

    rtf_values = [r["rtf"] for r in per_file_results]
    mean_rtf = float(np.mean(rtf_values))
    std_rtf = float(np.std(rtf_values))
    median_rtf = float(np.median(rtf_values))
    min_rtf = float(np.min(rtf_values))
    max_rtf = float(np.max(rtf_values))
    overall_rtf = total_process_time / total_audio_duration

    print("\n" + "=" * 60)
    print("RTF Statistics")
    print("=" * 60)
    print(f"Total files (excluding warmup): {len(per_file_results)}")
    print(f"Total audio duration: {total_audio_duration:.2f}s ({total_audio_duration / 60:.2f}min)")
    print(f"Total process time: {total_process_time:.2f}s ({total_process_time / 60:.2f}min)")
    print(f"Overall RTF: {overall_rtf:.4f}")
    print(f"Mean RTF: {mean_rtf:.4f} ± {std_rtf:.4f}")
    print(f"Median RTF: {median_rtf:.4f}")
    print(f"Min RTF: {min_rtf:.4f}")
    print(f"Max RTF: {max_rtf:.4f}")

    if overall_rtf < 1.0:
        speedup = 1.0 / overall_rtf
        print(f"\nReal-time capable: {speedup:.2f}x faster than real-time")
    else:
        slowdown = overall_rtf
        print(f"\nNot real-time: {slowdown:.2f}x slower than real-time")

    results = {
        "config": {
            "input_dir": input_dir,
            "output_dir": output_dir,
            "checkpoint_file": args.checkpoint_file,
            "config_file": args.config_file,
            "use_chunking": bool(args.use_chunking),
            "overlap_ratio": args.overlap_ratio,
            "max_segment_length": args.max_segment_length,
            "batch_size": args.batch_size,
            "device": str(mp_infer.device),
        },
        "statistics": {
            "num_files": len(per_file_results),
            "total_audio_duration": total_audio_duration,
            "total_process_time": total_process_time,
            "overall_rtf": overall_rtf,
            "mean_rtf": mean_rtf,
            "std_rtf": std_rtf,
            "median_rtf": median_rtf,
            "min_rtf": min_rtf,
            "max_rtf": max_rtf,
        },
        "per_file_results": per_file_results,
    }

    results_path = os.path.join(output_dir, "rtf_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to: {results_path}")


if __name__ == "__main__":
    main()
