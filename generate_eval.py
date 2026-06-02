"""
Pre-generate evaluation audio: convolve validation speech clips with
random test RIRs, saving reverberant audio + a manifest.json.

The manifest is consumed by inference.py --manifest for reconstruction-based
evaluation (comparing source * predicted_IR against the saved GT reverb).

Usage:
    python generate_eval.py \
        --speech_txt config/valid_spch.txt \
        --ir_dir dataset/rirs_generated/test \
        --out_dir eval_data \
        [--n_clips 1000] [--sr 44100] [--seed 42]
"""

import argparse
import json
import os
import random

import numpy as np
import torch
import torchaudio
import torchaudio.functional as F
from pathlib import Path
from tqdm import tqdm


def load_mono(path: str, sr_target: int) -> torch.Tensor:
    info = torchaudio.info(path, backend="soundfile")
    wav, sr = torchaudio.load(path, backend="soundfile")
    wav = wav[random.randrange(wav.shape[0])]          # random channel → mono
    if sr != sr_target:
        wav = torchaudio.functional.resample(wav, sr, sr_target)
    return wav


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speech_txt", required=True,
                        help="Path to validation speech list .txt")
    parser.add_argument("--ir_dir", required=True,
                        help="Directory of test RIR .npz files")
    parser.add_argument("--out_dir", required=True,
                        help="Output directory for reverb clips + manifest")
    parser.add_argument("--n_clips", type=int, default=1000)
    parser.add_argument("--sr", type=int, default=44100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    with open(args.speech_txt) as f:
        speech_paths = [l.strip() for l in f if l.strip()]
    assert speech_paths, f"No paths found in {args.speech_txt}"

    ir_paths = sorted(str(p) for p in Path(args.ir_dir).glob("*.npz"))
    assert ir_paths, f"No .npz files found in {args.ir_dir}"

    reverb_dir = os.path.join(args.out_dir, "reverb")
    os.makedirs(reverb_dir, exist_ok=True)

    manifest = []
    skipped = 0

    for i in tqdm(range(args.n_clips), desc="Generating eval clips"):
        speech_path = rng.choice(speech_paths)
        ir_path = rng.choice(ir_paths)

        try:
            source = load_mono(speech_path, args.sr)
            src_scale = source.abs().max()
            if src_scale < 1e-8:
                skipped += 1
                continue
            source = source / src_scale

            ir_dict = np.load(ir_path)
            rir = torch.tensor(ir_dict["rir"][0]).float().squeeze()
            rir = rir / (rir.abs().max() + 1e-8)

            reverb = F.fftconvolve(source, rir, mode="full")[: len(source)]
            rev_scale = reverb.abs().max()
            if rev_scale < 1e-8:
                skipped += 1
                continue
            reverb = reverb / rev_scale

        except Exception as e:
            print(f"\n[skip] {os.path.basename(speech_path)}: {e}")
            skipped += 1
            continue

        out_name = f"{i:04d}.wav"
        torchaudio.save(
            os.path.join(reverb_dir, out_name),
            reverb.unsqueeze(0),
            args.sr,
            backend="soundfile",
        )

        manifest.append({
            "reverb_file": os.path.join("reverb", out_name),
            "source_path": speech_path,
            "ir_path": ir_path,
        })

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nGenerated {len(manifest)} clips ({skipped} skipped) → {args.out_dir}")
    print(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
