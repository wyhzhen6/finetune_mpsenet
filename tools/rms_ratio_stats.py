#!/usr/bin/env python3
import argparse
import csv
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf


def iter_wavs(root, recursive=False):
    pattern = "**/*.wav" if recursive else "*.wav"
    return sorted(path for path in Path(root).glob(pattern) if path.is_file())


def build_wav_index(root, recursive=False):
    index = {}
    duplicates = []
    for path in iter_wavs(root, recursive=recursive):
        key = path.name
        if key in index:
            duplicates.append(key)
        else:
            index[key] = path
    return index, duplicates


def rms(path, block_size=65536):
    total = 0.0
    count = 0
    with sf.SoundFile(path) as f:
        for block in f.blocks(blocksize=block_size, dtype="float64", always_2d=True):
            total += float(np.sum(block * block))
            count += int(block.size)
    if count == 0:
        return 0.0
    return math.sqrt(total / count)


def percentile(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


def compute_pair(args):
    name, clean_path, noisy_path, eps = args
    try:
        clean_rms = rms(clean_path)
        noisy_rms = rms(noisy_path)
        if clean_rms <= eps and noisy_rms <= eps:
            return None, (name, "both_silent")
        ratio_db = 20.0 * math.log10(max(clean_rms, eps) / max(noisy_rms, eps))
        return {
            "filename": name,
            "ratio_db": ratio_db,
            "clean_rms": clean_rms,
            "noisy_rms": noisy_rms,
            "clean_path": str(clean_path),
            "noisy_path": str(noisy_path),
        }, None
    except Exception as exc:
        return None, (name, f"error: {exc}")


def print_stats(values):
    values = np.asarray(values, dtype=np.float64)
    print(f"count: {len(values)}")
    if len(values) == 0:
        return
    print(f"mean_db: {values.mean():.3f}")
    print(f"std_db: {values.std(ddof=0):.3f}")
    print(f"min_db: {values.min():.3f}")
    print(f"p01_db: {percentile(values, 1):.3f}")
    print(f"p05_db: {percentile(values, 5):.3f}")
    print(f"p25_db: {percentile(values, 25):.3f}")
    print(f"median_db: {percentile(values, 50):.3f}")
    print(f"p75_db: {percentile(values, 75):.3f}")
    print(f"p95_db: {percentile(values, 95):.3f}")
    print(f"p99_db: {percentile(values, 99):.3f}")
    print(f"max_db: {values.max():.3f}")
    print(f"num_gt_6db: {int(np.sum(values > 6.0))}")
    print(f"num_gt_12db: {int(np.sum(values > 12.0))}")
    print(f"num_gt_20db: {int(np.sum(values > 20.0))}")
    print(f"num_lt_minus_6db: {int(np.sum(values < -6.0))}")
    print(f"num_lt_minus_12db: {int(np.sum(values < -12.0))}")
    print(f"num_lt_minus_20db: {int(np.sum(values < -20.0))}")


def main():
    parser = argparse.ArgumentParser(
        description="Compute 20 * log10(rms(clean) / rms(noisy)) for wav pairs matched by filename."
    )
    parser.add_argument("--clean_dir", required=True, help="Directory containing clean/target wav files.")
    parser.add_argument("--noisy_dir", required=True, help="Directory containing noisy/input wav files.")
    parser.add_argument("--recursive", action="store_true", help="Search wav files recursively and match by basename.")
    parser.add_argument("--eps", type=float, default=1e-12, help="RMS floor used to avoid log/divide by zero.")
    parser.add_argument("--max_pairs", type=int, default=2000, help="Maximum number of matched pairs to process. Set <=0 to use all.")
    parser.add_argument("--num_workers", type=int, default=min(16, os.cpu_count() or 1),
                        help="Number of threads used to read/process wav pairs. Use 1 for serial.")
    parser.add_argument("--progress_every", type=int, default=1000,
                        help="Print progress every N processed pairs. Set <=0 to disable.")
    parser.add_argument("--csv", dest="csv_path", default=None, help="Optional output CSV path with per-file ratios.")
    parser.add_argument("--top_k", type=int, default=10, help="Print K largest and smallest ratios.")
    args = parser.parse_args()

    clean_index, clean_duplicates = build_wav_index(args.clean_dir, recursive=args.recursive)
    noisy_index, noisy_duplicates = build_wav_index(args.noisy_dir, recursive=args.recursive)

    common_all = sorted(set(clean_index) & set(noisy_index))
    common = common_all
    if args.max_pairs > 0:
        common = common[:args.max_pairs]
    missing_noisy = sorted(set(clean_index) - set(noisy_index))
    missing_clean = sorted(set(noisy_index) - set(clean_index))

    tasks = [(name, clean_index[name], noisy_index[name], args.eps) for name in common]
    rows = []
    skipped = []
    workers = max(1, int(args.num_workers))
    if workers == 1:
        iterator = map(compute_pair, tasks)
    else:
        executor = ThreadPoolExecutor(max_workers=workers)
        iterator = executor.map(compute_pair, tasks)

    try:
        for idx, (row, skip) in enumerate(iterator, start=1):
            if row is not None:
                rows.append(row)
            if skip is not None:
                skipped.append(skip)
            if args.progress_every > 0 and idx % args.progress_every == 0:
                print(f"processed: {idx}/{len(tasks)}", flush=True)
    finally:
        if workers > 1:
            executor.shutdown(wait=True)

    print(f"clean_dir: {args.clean_dir}")
    print(f"noisy_dir: {args.noisy_dir}")
    print(f"clean_wavs: {len(clean_index)}")
    print(f"noisy_wavs: {len(noisy_index)}")
    print(f"matched_wavs: {len(common_all)}")
    print(f"selected_wavs: {len(common)}")
    print(f"max_pairs: {args.max_pairs}")
    print(f"num_workers: {workers}")
    print(f"used_wavs: {len(rows)}")
    print(f"missing_noisy_for_clean: {len(missing_noisy)}")
    print(f"missing_clean_for_noisy: {len(missing_clean)}")
    print(f"skipped_silent_pairs: {len(skipped)}")
    error_skips = [item for item in skipped if len(item) > 1 and str(item[1]).startswith("error:")]
    print(f"skipped_error_pairs: {len(error_skips)}")
    if clean_duplicates:
        print(f"duplicate_clean_basenames: {len(clean_duplicates)}")
    if noisy_duplicates:
        print(f"duplicate_noisy_basenames: {len(noisy_duplicates)}")
    print()

    values = [row["ratio_db"] for row in rows]
    print_stats(values)

    if rows and args.top_k > 0:
        k = min(args.top_k, len(rows))
        print()
        print(f"lowest_{k}:")
        for row in sorted(rows, key=lambda x: x["ratio_db"])[:k]:
            print(f"{row['ratio_db']:8.3f} dB  {row['filename']}")
        print()
        print(f"highest_{k}:")
        for row in sorted(rows, key=lambda x: x["ratio_db"], reverse=True)[:k]:
            print(f"{row['ratio_db']:8.3f} dB  {row['filename']}")

    if args.csv_path:
        csv_path = Path(args.csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["filename", "ratio_db", "clean_rms", "noisy_rms", "clean_path", "noisy_path"],
            )
            writer.writeheader()
            writer.writerows(rows)
        print()
        print(f"wrote_csv: {csv_path}")


if __name__ == "__main__":
    main()


'''

python /home/ccds-jmzhang/MP-SENet/tools/rms_ratio_stats.py \
  --clean_dir /projects_vol/gp_aseschng/jinming/data/Emilia/part0_clean_matched_to_noisy_volume \
  --noisy_dir /projects_vol/gp_aseschng/jinming/data/Emilia_part0_CHiME7_unlabeled/noisy-noise-Emilia_part2_NST_general_v0-full-wavlm-last-film_perblock-400k \
  --recursive

'''
