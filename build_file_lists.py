"""
Builds the config .txt file lists for training and validation.
Run this on the RunPod server after all datasets are in place.

Usage:
    python build_file_lists.py
    python build_file_lists.py --base /workspace/Rec-RIR_assignment
"""

import os
import math
import argparse


def list_files(directory, extensions):
    """Recursively list all files with given extensions, sorted."""
    files = []
    if not os.path.isdir(directory):
        print(f"  [WARNING] Directory not found: {directory}")
        return files
    for root, _, filenames in os.walk(directory):
        for f in sorted(filenames):
            if any(f.lower().endswith(ext) for ext in extensions):
                files.append(os.path.join(root, f))
    return sorted(files)


def split_75_25(files):
    n = len(files)
    split = math.floor(n * 0.75)
    return files[:split], files[split:]


def write_txt(path, files):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for line in files:
            f.write(line + "\n")
    print(f"  Wrote {len(files):>5} entries → {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="/workspace/Rec-RIR_assignment",
                        help="Root directory of the project on the server")
    args = parser.parse_args()
    base = args.base.rstrip("/")
    config = os.path.join(base, "config")

    print("\n── Scanning directories ──────────────────────────────")

    # Noise (same files for train and valid)
    noise_files = list_files(f"{base}/dataset/noise", [".wav"])
    print(f"  Noise files:          {len(noise_files)}")

    # RIRs — .npz for simulated, .wav for real
    rir_gen_all  = list_files(f"{base}/dataset/rirs_generated", [".npz"])
    rir_real_all = list_files(f"{base}/dataset/rirs_real",      [".wav"])
    print(f"  Simulated RIRs:       {len(rir_gen_all)}")
    print(f"  Real RIRs:            {len(rir_real_all)}")

    rir_gen_train,  rir_gen_valid  = split_75_25(rir_gen_all)
    rir_real_train, rir_real_valid = split_75_25(rir_real_all)

    train_rir = rir_gen_train + rir_real_train
    valid_rir = rir_gen_valid + rir_real_valid

    # Speech
    train_spch = list_files(f"{base}/dataset/audio/daps",               [".wav", ".flac"])
    valid_spch = list_files(f"{base}/dataset/audio/newzealishspeech",   [".wav", ".flac"])
    print(f"  Train speech (DAPS):  {len(train_spch)}")
    print(f"  Valid speech (NZ):    {len(valid_spch)}")

    print("\n── Writing config .txt files ─────────────────────────")
    write_txt(f"{config}/train_noise_stationary.txt", noise_files)
    write_txt(f"{config}/valid_noise_stationary.txt", noise_files)
    write_txt(f"{config}/train_rir.txt",              train_rir)
    write_txt(f"{config}/valid_rir.txt",              valid_rir)
    write_txt(f"{config}/train_spch.txt",             train_spch)
    write_txt(f"{config}/valid_spch.txt",             valid_spch)

    print("\n── Summary ───────────────────────────────────────────")
    print(f"  Train RIRs:  {len(train_rir):>5}  ({len(rir_gen_train)} simulated + {len(rir_real_train)} real)")
    print(f"  Valid RIRs:  {len(valid_rir):>5}  ({len(rir_gen_valid)} simulated + {len(rir_real_valid)} real)")
    print(f"  Train speech:{len(train_spch):>5}")
    print(f"  Valid speech:{len(valid_spch):>5}")
    print(f"  Noise:       {len(noise_files):>5}  (shared)")
    print()


if __name__ == "__main__":
    main()
