#!/usr/bin/env python3
"""
Dataset diagnostic script for Rec-RIR at 44.1 kHz.

Checks:
  1. RIR sample rates (on-disk)
  2. RIR RT60 distribution (train vs test) vs CTF window limit
  3. RIR file length vs RT60 (truncation check)
  4. RIR direct-path position
  5. Speech/noise sample rates, clipping, DC offset
  6. Resampling artefacts in 48kHz→44.1kHz files (optional)
  7. End-to-end pipeline sanity (convolve speech with RIR, check output)

Usage:
    python audit_dataset.py \
        --train_rir   config/train_rir.txt \
        --test_rir    config/valid_rir.txt \
        --train_spch  config/train_spch.txt \
        --train_noise config/train_noise_stationary.txt \
        [--resamp_rir  config/resampled_rir.txt] \
        [--native_rir  config/native_rir.txt]    \
        [--n_rir 500] [--n_audio 200] [--out_dir dataset_audit]
"""

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── project constants (must match config/Rec-RIR.toml) ────────────────────────
TARGET_SR     = 44100
HOP_LEN       = 512
CTF_LEN       = 120
CTF_WINDOW_S  = CTF_LEN * HOP_LEN / TARGET_SR   # 1.392 s


# ══════════════════════════════════════════════════════════════════════════════
#  RT60 estimation  (Schroeder backwards integration)
# ══════════════════════════════════════════════════════════════════════════════

def schroeder_rt60(rir: np.ndarray, sr: int, method: str = "T20") -> Optional[float]:
    """
    Estimate RT60 from an IR using the Schroeder backwards-integration method.
    method: "EDT" (0→-10 dB), "T20" (-5→-25 dB), "T30" (-5→-35 dB)
    Returns RT60 in seconds, or None if the decay curve is too short.
    """
    peak = int(np.argmax(np.abs(rir)))
    tail = rir[peak:]

    # Handle edge case: no tail or all zeros
    if len(tail) == 0:
        return None

    energy = tail ** 2
    schroeder = np.cumsum(energy[::-1])[::-1]

    # Handle case where schroeder is empty
    if len(schroeder) == 0:
        return None

    schroeder /= schroeder[0] + 1e-12
    db = 10.0 * np.log10(schroeder + 1e-12)

    ranges = {"EDT": (0.0, -10.0, 6.0),
              "T20": (-5.0, -25.0, 3.0),
              "T30": (-5.0, -35.0, 2.0)}
    if method not in ranges:
        raise ValueError(f"Unknown RT60 method '{method}'")
    start_db, end_db, factor = ranges[method]

    try:
        i0 = np.where(db <= start_db)[0][0]
        i1 = np.where(db <= end_db)[0][0]
    except IndexError:
        return None

    if i1 <= i0:
        return None

    t = np.arange(len(db)) / sr
    slope = (db[i1] - db[i0]) / (t[i1] - t[i0] + 1e-12)
    return float(-60.0 / slope)


# ══════════════════════════════════════════════════════════════════════════════
#  I/O helpers
# ══════════════════════════════════════════════════════════════════════════════

def read_pathlist(txt: str) -> List[str]:
    with open(txt) as fh:
        return [l.strip() for l in fh if l.strip()]


def load_rir(path: str) -> Tuple[np.ndarray, int]:
    """
    Load a RIR from .npz or audio file.
    Returns (rir_mono_float32, on_disk_sr).
    Does NOT resample — caller decides.

    NPZ handling:
      - Tries 'fs', 'sr', 'sample_rate' for the sample-rate key.
      - d["rir"] may be shaped (C, N), (N, C), (N,), or (batch, C, N);
        always returns a 1-D array for the first channel.
    """
    ext = Path(path).suffix.lower()
    if ext == ".npz":
        d = np.load(path)

        # --- sample rate key ---
        for sr_key in ("fs", "sr", "sample_rate"):
            if sr_key in d:
                sr = int(d[sr_key])
                break
        else:
            raise KeyError(
                f"No sample-rate key found in {path}. Keys present: {list(d.keys())}")

        # --- RIR array: normalise to 1-D (first channel) ---
        raw = d["rir"]
        if raw.ndim == 1:
            rir = raw.astype(np.float32)                    # (N,)
        elif raw.ndim == 2:
            # channels-first (C, N) vs samples-first (N, C):
            # the channel axis is the smaller dimension
            if raw.shape[0] <= raw.shape[1]:
                rir = raw[0].astype(np.float32)             # (C, N) → first channel
            else:
                rir = raw[:, 0].astype(np.float32)          # (N, C) → first channel
        elif raw.ndim == 3:
            rir = raw[0, 0].astype(np.float32)              # (batch, C, N)
        else:
            raise ValueError(
                f"Unexpected d['rir'] shape {raw.shape} in {path}")
    else:
        info = torchaudio.info(path)
        sr = info.sample_rate
        wav, _ = torchaudio.load(path)
        rir = wav[0].numpy()
    return rir, sr


def resample_rir(rir: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return rir
    t = torch.from_numpy(rir).unsqueeze(0)
    t = AF.resample(t, sr_in, sr_out)
    return t.squeeze(0).numpy()


# ══════════════════════════════════════════════════════════════════════════════
#  Per-file checks
# ══════════════════════════════════════════════════════════════════════════════

def check_rir(path: str) -> Dict:
    r = {"path": path, "issues": []}

    try:
        rir_raw, sr_disk = load_rir(path)
    except Exception as e:
        r["issues"].append(f"load error: {e}")
        return r

    r["sr_on_disk"] = sr_disk
    if sr_disk != TARGET_SR:
        r["issues"].append(f"sr={sr_disk} on disk (expected {TARGET_SR})")

    # work at target sr for all downstream checks
    rir = resample_rir(rir_raw, sr_disk, TARGET_SR)

    duration_s = len(rir) / TARGET_SR
    r["duration_s"] = duration_s

    peak_idx = int(np.argmax(np.abs(rir)))
    r["peak_idx"] = peak_idx
    if peak_idx == 0:
        r["issues"].append("peak at sample 0 — direct sound may be clipped")
    elif peak_idx / len(rir) > 0.5:
        r["issues"].append(
            f"peak at {peak_idx/len(rir):.1%} through file — unusually late")

    rt60 = schroeder_rt60(rir, TARGET_SR, "T20")
    r["rt60"] = rt60

    if rt60 is not None:
        needed_s = (peak_idx / TARGET_SR) + rt60
        if needed_s > duration_s * 0.95:
            r["issues"].append(
                f"file likely truncates decay: need {needed_s:.2f}s, have {duration_s:.2f}s")
        if rt60 > CTF_WINDOW_S:
            r["issues"].append(
                f"RT60 {rt60:.2f}s > CTF window {CTF_WINDOW_S:.2f}s")

    r["max_abs"] = float(np.abs(rir).max())
    return r


def check_audio(path: str) -> Dict:
    r = {"path": path, "issues": []}
    try:
        info = torchaudio.info(path)
        r["sr_on_disk"] = info.sample_rate
        if info.sample_rate != TARGET_SR:
            r["issues"].append(f"sr={info.sample_rate} on disk (expected {TARGET_SR})")

        wav, _ = torchaudio.load(path)
        a = wav.numpy()

        max_abs = float(np.abs(a).max())
        r["max_abs"] = max_abs
        if max_abs > 0.999:
            r["issues"].append(f"clipping (max={max_abs:.4f})")

        dc = float(np.abs(a.mean()))
        r["dc_offset"] = dc
        if dc > 0.01:
            r["issues"].append(f"DC offset={dc:.4f}")

        rms = float(np.sqrt((a ** 2).mean()))
        r["rms"] = rms
        if rms < 1e-4:
            r["issues"].append(f"near-silent (RMS={rms:.2e})")

    except Exception as e:
        r["issues"].append(f"load error: {e}")
    return r


def check_resampling_artefact(path: str) -> Dict:
    """
    Check for spectral shelf/notch near Nyquist — sign of bad 48→44.1 kHz resample.
    Computes roll-off = (power in top 5 % of spectrum) − (power in 10–90 % midband).
    Values below −20 dB are flagged as suspicious.
    """
    r = {"path": path}
    try:
        wav, sr = torchaudio.load(path)
        if sr != TARGET_SR:
            wav = AF.resample(wav, sr, TARGET_SR)
        a = wav[0].numpy()
        N = min(len(a), 65536)
        chunk = a[:N] * np.hanning(N)
        spec = np.abs(np.fft.rfft(chunk)) ** 2
        freqs = np.fft.rfftfreq(N, 1.0 / TARGET_SR)
        nyq = TARGET_SR / 2
        mid  = (freqs > 0.10 * nyq) & (freqs < 0.90 * nyq)
        high = freqs > 0.95 * nyq
        mid_db  = 10 * np.log10(spec[mid].mean()  + 1e-12)
        high_db = 10 * np.log10(spec[high].mean() + 1e-12)
        rolloff = high_db - mid_db
        r["rolloff_db"] = float(rolloff)
        r["suspicious"] = rolloff < -20.0
    except Exception as e:
        r["suspicious"] = None
        r["error"] = str(e)
    return r


# ══════════════════════════════════════════════════════════════════════════════
#  Pipeline sanity check
# ══════════════════════════════════════════════════════════════════════════════

def pipeline_sanity(src_path: str, rir_path: str) -> Dict:
    r = {}
    # speech
    wav_s, sr_s = torchaudio.load(src_path)
    if sr_s != TARGET_SR:
        wav_s = AF.resample(wav_s, sr_s, TARGET_SR)
    source = wav_s[0]
    r["source_len_s"] = round(len(source) / TARGET_SR, 3)
    r["source_max"]   = round(float(source.abs().max()), 4)

    # RIR
    rir_raw, sr_r = load_rir(rir_path)
    rir = torch.from_numpy(resample_rir(rir_raw, sr_r, TARGET_SR))
    rir = rir / (rir.abs().max() + 1e-32)
    r["rir_len_s"] = round(len(rir) / TARGET_SR, 3)

    # convolve
    reverb = AF.fftconvolve(source, rir, mode="full")
    r["reverb_len_s"] = round(len(reverb) / TARGET_SR, 3)
    r["reverb_max"]   = round(float(reverb.abs().max()), 4)
    r["reverb_silent"] = float(reverb.abs().max()) < 1e-4

    # cross-correlation lag (source vs reverb — should be small positive)
    L = min(len(source), len(reverb))
    cc = np.correlate(reverb[:L].numpy(), source[:L].numpy(), mode="full")
    lag = int(np.argmax(np.abs(cc))) - (L - 1)
    r["xcorr_lag_ms"] = round(lag / TARGET_SR * 1000, 2)

    return r


# ══════════════════════════════════════════════════════════════════════════════
#  Plots
# ══════════════════════════════════════════════════════════════════════════════

def plot_rt60_distributions(train: List[float], test: List[float], out: str):
    if not train and not test:
        return
    all_vals = train + test
    bins = np.linspace(0, max(all_vals) + 0.5, 60)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, density, title in zip(
        axes,
        [False, True],
        ["RT60 — counts", "RT60 — normalised density"],
    ):
        if train:
            ax.hist(train, bins=bins, alpha=0.65, density=density,
                    label=f"Train  n={len(train)}", color="steelblue")
        if test:
            ax.hist(test,  bins=bins, alpha=0.65, density=density,
                    label=f"Test   n={len(test)}",  color="tomato")
        ax.axvline(CTF_WINDOW_S, color="black", lw=1.5, ls="--",
                   label=f"CTF window  {CTF_WINDOW_S:.2f}s")
        ax.set_xlabel("RT60 T20 (s)")
        ax.set_ylabel("Density" if density else "Count")
        ax.set_title(title)
        ax.legend()

    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  → {out}")


def plot_spectral_comparison(
    native_paths: List[str],
    resamp_paths: List[str],
    out: str,
    n: int = 16,
):
    def mean_spectrum(paths):
        specs = []
        for p in paths[:n]:
            try:
                wav, sr = torchaudio.load(p)
                if sr != TARGET_SR:
                    wav = AF.resample(wav, sr, TARGET_SR)
                a = wav[0].numpy()
                N = min(len(a), 65536)
                chunk = a[:N] * np.hanning(N)
                specs.append(20 * np.log10(np.abs(np.fft.rfft(chunk)) + 1e-12))
            except Exception:
                pass
        return np.mean(specs, axis=0) if specs else None

    freqs_khz = np.fft.rfftfreq(65536, 1.0 / TARGET_SR) / 1000

    fig, ax = plt.subplots(figsize=(10, 5))
    s_nat  = mean_spectrum(native_paths)
    s_res  = mean_spectrum(resamp_paths)
    if s_nat is not None:
        ax.plot(freqs_khz, s_nat, label="Native 44.1 kHz",       color="steelblue", alpha=0.85)
    if s_res is not None:
        ax.plot(freqs_khz, s_res, label="Resampled from 48 kHz", color="tomato",    alpha=0.85)
    ax.axvline(TARGET_SR / 2 / 1000 * 0.95, color="grey", ls=":", label="95 % Nyquist")
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Power (dB)")
    ax.set_title("Mean power spectrum — native vs resampled RIRs")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  → {out}")


# ══════════════════════════════════════════════════════════════════════════════
#  Reporting helpers
# ══════════════════════════════════════════════════════════════════════════════

def pct_summary(vals: List[float], label: str, log):
    if not vals:
        log(f"  {label}: no data")
        return
    a = np.array(vals)
    log(f"  {label}:")
    log(f"    n={len(a)}  mean={a.mean():.3f}  std={a.std():.3f}")
    log(f"    min={a.min():.3f}  "
        f"p5={np.percentile(a,5):.3f}  "
        f"p25={np.percentile(a,25):.3f}  "
        f"median={np.median(a):.3f}  "
        f"p75={np.percentile(a,75):.3f}  "
        f"p95={np.percentile(a,95):.3f}  "
        f"max={a.max():.3f}")


def sr_table(results: List[Dict], log):
    counts: Dict = {}
    for r in results:
        k = r.get("sr_on_disk", "unknown")
        counts[k] = counts.get(k, 0) + 1
    log("  On-disk sample rates:")
    # Sort by: integers first (numerically), then strings alphabetically
    sorted_items = sorted(counts.items(), key=lambda x: (isinstance(x[0], str), x[0] if isinstance(x[0], str) else x[0]))
    for sr, n in sorted_items:
        marker = "  ✓" if sr == TARGET_SR else "  ✗ WRONG"
        log(f"    {sr:>6} Hz  {n:>5} files  ({100*n/len(results):.1f}%){marker}")


def issue_table(results: List[Dict], log):
    with_issues = [r for r in results if r.get("issues")]
    log(f"  Files with issues: {len(with_issues)} / {len(results)}")
    counts: Dict = {}
    for r in with_issues:
        for issue in r["issues"]:
            key = issue.split("=")[0].split("(")[0].strip()
            counts[key] = counts.get(key, 0) + 1
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        log(f"    [{v:4d}x]  {k}")


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # Hardcoded arguments (based on example usage in docstring)
    class Args:
        train_rir   = "config/train_rir.txt"
        test_rir    = "config/valid_rir.txt"
        train_spch  = "config/train_spch.txt"
        train_noise = "config/train_noise_stationary.txt"
        resamp_rir  = None  # "config/resampled_rir.txt" if available
        native_rir  = None  # "config/native_rir.txt" if available
        n_rir       = 500
        n_audio     = 200
        out_dir     = "/workspace/Rec-RIR_assignment/dataset_audit"
        seed        = 42

    args = Args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)

    lines: List[str] = []
    def log(s: str = ""):
        print(s)
        lines.append(s)

    # ── header ────────────────────────────────────────────────────────────────
    log("=" * 68)
    log("Rec-RIR Dataset Audit")
    log(f"  TARGET_SR    = {TARGET_SR} Hz")
    log(f"  hop_len      = {HOP_LEN} samples")
    log(f"  CTF_LEN      = {CTF_LEN} taps")
    log(f"  CTF window   = {CTF_LEN} × {HOP_LEN} / {TARGET_SR} = {CTF_WINDOW_S:.3f} s")
    log("=" * 68)

    train_rt60s: List[float] = []
    test_rt60s:  List[float] = []

    # ── 0.  NPZ structure probe ───────────────────────────────────────────────
    log(f"\n{'─'*60}")
    log("NPZ structure probe (first 3 .npz files in train_rir)")
    log(f"{'─'*60}")
    _all_train_paths = read_pathlist(args.train_rir)
    _npz_paths = [p for p in _all_train_paths if Path(p).suffix.lower() == ".npz"][:3]
    if not _npz_paths:
        log("  No .npz files found in train_rir list.")
    for p in _npz_paths:
        try:
            d = np.load(p)
            log(f"\n  {os.path.basename(p)}")
            log(f"    keys: {list(d.keys())}")
            for k in d.keys():
                v = d[k]
                preview = v.flat[0] if hasattr(v, "flat") and v.size > 0 else v
                log(f"    [{k}]  shape={getattr(v, 'shape', 'scalar')}  "
                    f"dtype={getattr(v, 'dtype', type(v).__name__)}  "
                    f"first_value={preview}")
        except Exception as e:
            log(f"  {os.path.basename(p)}: ERROR — {e}")

    # ── 1 & 2.  RIR checks ────────────────────────────────────────────────────
    for split, txt, store in [
        ("TRAIN", args.train_rir,  train_rt60s),
        ("TEST",  args.test_rir,   test_rt60s),
    ]:
        log(f"\n{'─'*60}")
        log(f"RIRs — {split}   ({txt})")
        log(f"{'─'*60}")

        all_paths = read_pathlist(txt)
        sample    = rng.sample(all_paths, min(args.n_rir, len(all_paths)))
        log(f"  Total in list: {len(all_paths)}   Sampled: {len(sample)}")

        results = [check_rir(p) for p in tqdm(sample, desc=f"  {split} RIRs")]

        sr_table(results, log)

        rt60s = [r["rt60"] for r in results if r.get("rt60") is not None]
        store.extend(rt60s)
        log("")
        pct_summary(rt60s, "RT60 T20 (s)", log)
        above = sum(1 for v in rt60s if v > CTF_WINDOW_S)
        log(f"  RT60 > CTF window ({CTF_WINDOW_S:.3f}s):  "
            f"{above} / {len(rt60s)}  ({100*above/max(len(rt60s),1):.1f}%)")

        durations = [r["duration_s"] for r in results if "duration_s" in r]
        log("")
        pct_summary(durations, "File duration (s)", log)

        log("")
        issue_table(results, log)

    # ── RT60 distribution plot ─────────────────────────────────────────────────
    log(f"\n{'─'*60}")
    log("RT60 distribution plot")
    log(f"{'─'*60}")
    plot_rt60_distributions(
        train_rt60s, test_rt60s,
        os.path.join(args.out_dir, "rt60_distributions.png"),
    )

    # ── 3.  Speech ────────────────────────────────────────────────────────────
    log(f"\n{'─'*60}")
    log(f"Speech   ({args.train_spch})")
    log(f"{'─'*60}")
    spch_all    = read_pathlist(args.train_spch)
    spch_sample = rng.sample(spch_all, min(args.n_audio, len(spch_all)))
    log(f"  Total: {len(spch_all)}   Sampled: {len(spch_sample)}")
    spch_res = [check_audio(p) for p in tqdm(spch_sample, desc="  speech")]
    sr_table(spch_res, log)
    log("")
    issue_table(spch_res, log)
    peaks = [r["max_abs"] for r in spch_res if "max_abs" in r]
    log("")
    pct_summary(peaks, "Peak amplitude", log)

    # ── 4.  Noise ─────────────────────────────────────────────────────────────
    log(f"\n{'─'*60}")
    log(f"Noise   ({args.train_noise})")
    log(f"{'─'*60}")
    noise_all    = read_pathlist(args.train_noise)
    noise_sample = rng.sample(noise_all, min(args.n_audio, len(noise_all)))
    log(f"  Total: {len(noise_all)}   Sampled: {len(noise_sample)}")
    noise_res = [check_audio(p) for p in tqdm(noise_sample, desc="  noise")]
    sr_table(noise_res, log)
    log("")
    issue_table(noise_res, log)

    # ── 5.  Resampling artefacts ──────────────────────────────────────────────
    if args.resamp_rir:
        log(f"\n{'─'*60}")
        log(f"Resampling artefact check   ({args.resamp_rir})")
        log(f"{'─'*60}")
        resamp_all    = read_pathlist(args.resamp_rir)
        resamp_sample = rng.sample(resamp_all, min(100, len(resamp_all)))
        res_results   = [check_resampling_artefact(p)
                         for p in tqdm(resamp_sample, desc="  resampled RIRs")]
        suspicious = [r for r in res_results if r.get("suspicious")]
        log(f"  Suspicious high-freq roll-off (>20 dB near Nyquist): "
            f"{len(suspicious)} / {len(res_results)}")
        rolloffs = [r["rolloff_db"] for r in res_results if "rolloff_db" in r]
        pct_summary(rolloffs, "Nyquist roll-off (dB) — more negative = more artefact", log)

        if args.native_rir:
            native_all = read_pathlist(args.native_rir)
            plot_spectral_comparison(
                native_all, resamp_all,
                os.path.join(args.out_dir, "spectral_comparison.png"),
            )

    # ── 6.  Pipeline sanity ───────────────────────────────────────────────────
    log(f"\n{'─'*60}")
    log("Pipeline sanity (5 random speech × RIR convolutions)")
    log(f"{'─'*60}")
    all_train_rirs  = read_pathlist(args.train_rir)
    all_train_spch  = read_pathlist(args.train_spch)
    for i in range(5):
        src = rng.choice(all_train_spch)
        rir = rng.choice(all_train_rirs)
        try:
            r = pipeline_sanity(src, rir)
            log(f"\n  Sample {i+1}:")
            log(f"    speech  {os.path.basename(src)[:50]}  "
                f"{r['source_len_s']:.2f}s  peak={r['source_max']}")
            log(f"    rir     {os.path.basename(rir)[:50]}  {r['rir_len_s']:.2f}s")
            log(f"    reverb  {r['reverb_len_s']:.2f}s  "
                f"peak={r['reverb_max']}  "
                f"xcorr_lag={r['xcorr_lag_ms']:.1f}ms"
                + ("  !! SILENT" if r["reverb_silent"] else ""))
        except Exception as e:
            log(f"  Sample {i+1}: ERROR — {e}")

    # ── 7.  CTF window coverage summary ───────────────────────────────────────
    log(f"\n{'─'*60}")
    log("CTF window coverage summary")
    log(f"{'─'*60}")
    log(f"  CTF window = {CTF_LEN} taps × {HOP_LEN} samples / {TARGET_SR} Hz"
        f" = {CTF_WINDOW_S:.3f} s")
    for label, rt60s in [("Train", train_rt60s), ("Test", test_rt60s)]:
        if rt60s:
            pct = 100 * sum(1 for v in rt60s if v > CTF_WINDOW_S) / len(rt60s)
            log(f"  {label:5s}  median RT60={np.median(rt60s):.3f}s  "
                f"mean={np.mean(rt60s):.3f}s  "
                f"exceed CTF window={pct:.1f}%")

    # ── write report ──────────────────────────────────────────────────────────
    report = os.path.join(args.out_dir, "audit_report.txt")
    with open(report, "w") as fh:
        fh.write("\n".join(lines))
    log(f"\nFull report → {report}")
    log("Done.")


if __name__ == "__main__":
    main()
