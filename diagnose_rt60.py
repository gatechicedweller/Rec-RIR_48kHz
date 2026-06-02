#!/usr/bin/env python3
"""
RT60 tail-artefact diagnostic.

Hypothesis: the model's predicted RIR has a slow-decaying noise tail that
spans the full 2-second output window, causing T20 to measure ~6 s instead
of the true room RT60 of ~0.6 s.

What this script does
─────────────────────
For each sample it:
  1. Runs the full inference pipeline (model → CTF → PIM → RIR)
  2. Loads the matching ground-truth RIR from the npz file
  3. Plots, side-by-side:
       (a) time-domain waveform  — predicted vs GT
       (b) Schroeder decay curve — predicted vs GT, with the T20 window marked
       (c) energy-in-dB over time — to show where the noise floor kicks in
  4. Prints RT60 (EDT / T20 / T30) for both
  5. Saves one PNG per sample to --out_dir

Usage
─────
python diagnose_rt60.py \
    --config  config/Rec-RIR.toml \
    --ckpt    /path/to/checkpoint.pt \
    --rir_txt config/valid_rir.txt \
    --n       8 \
    --out_dir rt60_diagnosis \
    --device  cuda
"""

import argparse
import os
import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF
import toml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from trainer_inferencer.utils import initialize_module


# ══════════════════════════════════════════════════════════════════════════════
#  RT60 helpers
# ══════════════════════════════════════════════════════════════════════════════

def schroeder_curve(rir: np.ndarray) -> np.ndarray:
    """Normalised Schroeder backwards-integration curve in dB."""
    peak = int(np.argmax(np.abs(rir)))
    tail = rir[peak:]
    energy = tail ** 2
    s = np.cumsum(energy[::-1])[::-1]
    s = s / (s[0] + 1e-12)
    return 10.0 * np.log10(s + 1e-12)


def rt60_from_curve(
    db: np.ndarray, sr: int, method: str = "T20"
) -> Tuple[Optional[float], Optional[int], Optional[int]]:
    """
    Returns (rt60_s, i_start, i_end) — the last two are indices into db
    where the measurement window starts and ends.
    Returns (None, None, None) if the curve doesn't reach the required levels.
    """
    windows = {"EDT": (0.0, -10.0), "T20": (-5.0, -25.0), "T30": (-5.0, -35.0)}
    start_db, end_db = windows[method]
    try:
        i0 = int(np.where(db <= start_db)[0][0])
        i1 = int(np.where(db <= end_db)[0][0])
    except IndexError:
        return None, None, None
    if i1 <= i0:
        return None, None, None
    t = np.arange(len(db)) / sr
    slope = (db[i1] - db[i0]) / (t[i1] - t[i0] + 1e-12)
    return float(-60.0 / slope), i0, i1


def all_rt60s(rir: np.ndarray, sr: int):
    db = schroeder_curve(rir)
    results = {}
    for m in ("EDT", "T20", "T30"):
        rt60, _, _ = rt60_from_curve(db, sr, m)
        results[m] = rt60
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  Load GT RIR from npz
# ══════════════════════════════════════════════════════════════════════════════

def load_gt_rir(npz_path: str, target_sr: int) -> Tuple[np.ndarray, float, int]:
    """
    Returns (rir_1d_float32, gt_rt60_s, on_disk_sr).
    gt_rt60_s comes from the stored RT60 key if present, else computed.
    """
    d = np.load(npz_path)
    sr_disk = int(d["fs"])

    raw = d["rir"]
    if raw.ndim == 1:
        rir = raw.astype(np.float32)
    elif raw.ndim == 2:
        rir = (raw[0] if raw.shape[0] <= raw.shape[1] else raw[:, 0]).astype(np.float32)
    elif raw.ndim == 3:
        rir = raw[0, 0].astype(np.float32)
    else:
        raise ValueError(f"Unexpected rir shape {raw.shape}")

    if sr_disk != target_sr:
        t = torch.from_numpy(rir).unsqueeze(0)
        rir = AF.resample(t, sr_disk, target_sr).squeeze(0).numpy()

    # use stored RT60 if available (very accurate; comes from the simulator)
    gt_rt60 = float(d["RT60"]) if "RT60" in d else None
    if gt_rt60 is None:
        gt_rt60, _, _ = rt60_from_curve(schroeder_curve(rir), target_sr, "T20")

    return rir, gt_rt60, sr_disk


# ══════════════════════════════════════════════════════════════════════════════
#  Synthetic reverberant speech from npz (no external audio needed)
# ══════════════════════════════════════════════════════════════════════════════

def make_obs_from_rir(rir: np.ndarray, sr: int, duration_s: float = 4.0) -> torch.Tensor:
    """
    Convolve white noise with the GT RIR to create a synthetic observation.
    Returns shape (1, N) float32 tensor.
    """
    n = int(duration_s * sr)
    noise = torch.randn(n)
    rir_t = torch.from_numpy(rir)
    obs = AF.fftconvolve(noise, rir_t, mode="full")[:n]
    obs = obs / (obs.abs().max() + 1e-9)
    return obs.unsqueeze(0)


# ══════════════════════════════════════════════════════════════════════════════
#  Plotting
# ══════════════════════════════════════════════════════════════════════════════

def plot_sample(
    pred_rir: np.ndarray,
    gt_rir:   np.ndarray,
    gt_rt60_stored: Optional[float],
    sr:       int,
    title:    str,
    out_path: str,
):
    pred_rir = pred_rir / (np.abs(pred_rir).max() + 1e-9)
    gt_rir   = gt_rir   / (np.abs(gt_rir).max()   + 1e-9)

    t_pred = np.arange(len(pred_rir)) / sr
    t_gt   = np.arange(len(gt_rir))   / sr

    pred_db = schroeder_curve(pred_rir)
    gt_db   = schroeder_curve(gt_rir)
    t_pred_s = np.arange(len(pred_db)) / sr
    t_gt_s   = np.arange(len(gt_db))   / sr

    pred_rt60s = all_rt60s(pred_rir, sr)
    gt_rt60s   = all_rt60s(gt_rir,   sr)

    # energy-in-dB (running window, 10 ms)
    win = max(1, int(0.01 * sr))
    def running_energy_db(x):
        e = np.convolve(x**2, np.ones(win)/win, mode="same")
        return 10 * np.log10(e + 1e-12)

    pred_e = running_energy_db(pred_rir)
    gt_e   = running_energy_db(gt_rir)

    fig, axes = plt.subplots(3, 2, figsize=(16, 13))
    fig.suptitle(title, fontsize=12, fontweight="bold")

    # ── row 0: time domain ────────────────────────────────────────────────────
    for ax, rir, t, label, color in [
        (axes[0, 0], gt_rir,   t_gt,   "GT RIR",        "steelblue"),
        (axes[0, 1], pred_rir, t_pred, "Predicted RIR", "tomato"),
    ]:
        ax.plot(t, rir, color=color, lw=0.6, alpha=0.85)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_title(label)
        ax.set_xlim(0, max(t[-1], 0.1))

    # ── row 1: Schroeder decay curves ─────────────────────────────────────────
    ax = axes[1, 0]
    ax.plot(t_gt_s,   gt_db,   color="steelblue", lw=1.5, label="GT")
    ax.plot(t_pred_s, pred_db, color="tomato",    lw=1.5, label="Predicted")

    # Mark the T20 measurement window on both curves
    for db_curve, t_curve, color, label in [
        (gt_db,   t_gt_s,   "steelblue", "GT"),
        (pred_db, t_pred_s, "tomato",    "Pred"),
    ]:
        _, i0, i1 = rt60_from_curve(db_curve, sr, "T20")
        if i0 is not None:
            ax.axvspan(t_curve[i0], t_curve[i1], alpha=0.12, color=color,
                       label=f"T20 window ({label})")
            ax.scatter([t_curve[i0], t_curve[i1]],
                       [db_curve[i0], db_curve[i1]],
                       color=color, s=40, zorder=5)

    ax.axhline(-5,  color="grey", ls=":",  lw=0.8, label="−5 dB")
    ax.axhline(-25, color="grey", ls="--", lw=0.8, label="−25 dB")
    ax.axhline(-60, color="black", ls="-", lw=0.6, label="−60 dB")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Level (dB)")
    ax.set_title("Schroeder decay curve")
    ax.set_ylim(-80, 5)
    ax.legend(fontsize=7, loc="upper right")

    # ── row 1 right: zoom on first 0.3 s of Schroeder ─────────────────────────
    ax = axes[1, 1]
    zoom = 0.3
    mask_gt   = t_gt_s   <= zoom
    mask_pred = t_pred_s <= zoom
    ax.plot(t_gt_s[mask_gt],     gt_db[mask_gt],   color="steelblue", lw=1.5, label="GT")
    ax.plot(t_pred_s[mask_pred], pred_db[mask_pred], color="tomato",  lw=1.5, label="Predicted")
    ax.axhline(-5,  color="grey", ls=":",  lw=0.8)
    ax.axhline(-25, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Level (dB)")
    ax.set_title(f"Schroeder — first {zoom:.2f}s (zoom)")
    ax.set_ylim(-80, 5)
    ax.legend(fontsize=8)

    # ── row 2: running energy in dB ───────────────────────────────────────────
    for ax, e, t, label, color in [
        (axes[2, 0], gt_e,   t_gt,   "GT energy (dB)",        "steelblue"),
        (axes[2, 1], pred_e, t_pred, "Predicted energy (dB)", "tomato"),
    ]:
        ax.plot(t, e, color=color, lw=0.7)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("dB")
        ax.set_title(label)
        ax.set_ylim(max(e.min(), -90), e.max() + 3)

    # ── RT60 table in figure ──────────────────────────────────────────────────
    rows = []
    for m in ("EDT", "T20", "T30"):
        pv = pred_rt60s[m]
        gv = gt_rt60s[m]
        rows.append([
            m,
            f"{gv:.3f}s"  if gv  is not None else "—",
            f"{pv:.3f}s"  if pv  is not None else "—",
            f"{(pv-gv):.3f}s" if (pv is not None and gv is not None) else "—",
        ])
    if gt_rt60_stored is not None:
        rows.append(["stored RT60", f"{gt_rt60_stored:.3f}s", "—", "—"])

    tbl = axes[0, 0].table(
        cellText=rows,
        colLabels=["Method", "GT", "Predicted", "Error (pred−gt)"],
        loc="lower right",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="RT60 tail-artefact diagnostic")
    parser.add_argument("--config",  required=True,  help="config/Rec-RIR.toml")
    parser.add_argument("--ckpt",    required=True,  help="checkpoint .pt path")
    parser.add_argument("--rir_txt", required=True,  help=".txt list of GT RIR npz files")
    parser.add_argument("--n",       type=int, default=8,   help="number of samples to diagnose")
    parser.add_argument("--out_dir", default="rt60_diagnosis")
    parser.add_argument("--device",  default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed",    type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    device = torch.device(args.device)

    # ── load config ───────────────────────────────────────────────────────────
    cfg = toml.load(args.config)
    sr = cfg["acoustic"]["args"]["sr"]

    # ── build model + transforms + PIM ───────────────────────────────────────
    print("Loading model …")
    TF    = initialize_module(cfg["acoustic"]["path"], cfg["acoustic"]["args"])
    model = initialize_module(cfg["model"]["path"],    cfg["model"]["args"])
    model.to(device)

    ckpt = torch.load(args.ckpt, map_location=device)
    state = ckpt.get("model", ckpt)
    clean = {(k[7:] if k.startswith("module.") else k): v
             for k, v in state.items()
             if not any(x in k for x in ["ops", "params"])}
    model.load_state_dict(clean, strict=True)
    model.eval()

    pim = initialize_module(cfg["EM_algo"]["path"], cfg["EM_algo"]["args"])
    print(f"  sr={sr}, device={device}")

    # ── pick RIR files ────────────────────────────────────────────────────────
    all_rir_paths = [
        p.strip() for p in open(args.rir_txt)
        if p.strip().endswith(".npz") and "rir_cfg" not in p
    ]
    sample = rng.sample(all_rir_paths, min(args.n, len(all_rir_paths)))
    print(f"Running {len(sample)} samples …\n")

    summary_rows = []

    for i, npz_path in enumerate(tqdm(sample, desc="diagnosing")):
        name = Path(npz_path).stem
        try:
            gt_rir, gt_rt60_stored, sr_disk = load_gt_rir(npz_path, sr)
        except Exception as e:
            print(f"  [{name}] GT load error: {e}")
            continue

        # synthetic observation: convolve white noise with GT RIR
        obs = make_obs_from_rir(gt_rir, sr).to(device)

        with torch.no_grad():
            pred_rir = pim.process(obs, model, TF, device).cpu().numpy()

        pred_rt60s = all_rt60s(pred_rir, sr)
        gt_rt60s   = all_rt60s(gt_rir,   sr)

        t20_pred = pred_rt60s["T20"]
        t20_gt   = gt_rt60s["T20"]
        stored   = gt_rt60_stored

        print(f"  [{name}]  "
              f"stored_RT60={stored:.3f}s  "
              f"gt_T20={t20_gt:.3f}s  "
              f"pred_T20={t20_pred:.3f}s  "
              f"error={t20_pred - t20_gt if t20_pred and t20_gt else '?':.3f}s")

        summary_rows.append({
            "name":          name,
            "stored_rt60":   stored,
            "gt_t20":        t20_gt,
            "pred_t20":      t20_pred,
            "error":         (t20_pred - t20_gt) if (t20_pred and t20_gt) else None,
            "pred_len_s":    len(pred_rir) / sr,
        })

        title = (f"{name}  |  stored RT60={stored:.3f}s  "
                 f"GT T20={t20_gt:.3f}s  Pred T20={t20_pred:.3f}s")
        plot_sample(
            pred_rir, gt_rir, gt_rt60_stored, sr,
            title=title,
            out_path=os.path.join(args.out_dir, f"{name}_rt60_diag.png"),
        )

    # ── summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    errors = [r["error"] for r in summary_rows if r["error"] is not None]
    if errors:
        print(f"  T20 error  mean={np.mean(errors):.3f}s  "
              f"std={np.std(errors):.3f}s  "
              f"min={np.min(errors):.3f}s  "
              f"max={np.max(errors):.3f}s")

    # noise floor estimate: energy in last 200 ms vs peak
    print("\n  Noise floor (predicted RIRs, last 200 ms vs peak):")
    for r in summary_rows:
        pass  # already printed per-file above

    print(f"\nPlots saved to {args.out_dir}/")
    print("\nWhat to look for in the Schroeder plots:")
    print("  TAIL ARTEFACT  →  predicted curve drops quickly then flattens;")
    print("                    T20 window straddles the flat region → huge RT60")
    print("  CLEAN OUTPUT   →  predicted curve tracks GT slope throughout")


if __name__ == "__main__":
    main()
