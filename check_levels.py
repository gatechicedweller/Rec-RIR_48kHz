"""
Scans all .wav files in the same directory as this script,
reports how many have a peak level below -12 dBFS, and optionally deletes them.

Usage:
    python check_levels.py
    python check_levels.py --dir /some/other/folder
    python check_levels.py --threshold -18
"""

import argparse
import math
import os
import sys

import soundfile as sf
import numpy as np
from tqdm import tqdm


THRESHOLD_DBFS = -12.0


def peak_dbfs(path: str) -> float:
    try:
        data, _ = sf.read(path, always_2d=True)
        peak = np.abs(data).max()
        if peak == 0:
            return -math.inf
        return 20.0 * math.log10(peak)
    except Exception as e:
        print(f"  [error reading {os.path.basename(path)}]: {e}")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=None,
                        help="Directory to scan (default: directory this script is in)")
    parser.add_argument("--threshold", type=float, default=THRESHOLD_DBFS,
                        help="dBFS threshold (default: -12)")
    args = parser.parse_args()

    scan_dir = args.dir or os.path.dirname(os.path.abspath(__file__))
    threshold = args.threshold

    wav_files = sorted(
        os.path.join(scan_dir, f)
        for f in os.listdir(scan_dir)
        if f.lower().endswith(".wav")
    )

    if not wav_files:
        print(f"No .wav files found in {scan_dir}")
        sys.exit(0)

    print(f"Scanning {len(wav_files)} .wav files in {scan_dir} ...\n")

    quiet = []
    for path in tqdm(wav_files, unit="file"):
        db = peak_dbfs(path)
        if db is not None and db < threshold:
            quiet.append((path, db))

    total = len(wav_files)
    count = len(quiet)
    pct = 100.0 * count / total if total else 0

    print(f"\n{'─' * 60}")
    print(f"  Files scanned :  {total}")
    print(f"  Below {threshold:+.1f} dBFS :  {count}  ({pct:.1f}%)")
    print(f"{'─' * 60}")

    if not quiet:
        print("Nothing to delete.")
        sys.exit(0)

    print("\nFiles below threshold:")
    for path, db in quiet:
        print(f"  {db:+7.2f} dBFS  {os.path.basename(path)}")

    print(f"\nDelete these {count} file(s)? [y/N] ", end="", flush=True)
    answer = input().strip().lower()

    if answer == "y":
        deleted = 0
        for path, _ in quiet:
            try:
                os.remove(path)
                deleted += 1
            except Exception as e:
                print(f"  [error deleting {os.path.basename(path)}]: {e}")
        print(f"\nDeleted {deleted} file(s).")
    else:
        print("No files deleted.")


if __name__ == "__main__":
    main()
