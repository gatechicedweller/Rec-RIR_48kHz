"""
ir_experiment_custom.py — Same as ir_experiment.py but prompts for the audio
folder at runtime instead of using the LibriSpeech sample set.

Each audio file in the folder gets convolved with a randomly chosen IR, then
REC-RIR estimates the IR and we compare it against the ground truth.
"""

import json
import random
import subprocess
import sys
import numpy as np
from pathlib import Path

import librosa
import soundfile as sf
from scipy.signal import fftconvolve


CHUNK_S = 10.0

# Paths relative to this script's location — mirrors the repo layout
_HERE       = Path(__file__).parent
_IR_DIR     = _HERE / "get_training_data" / "get_training_data" / "training_irs"
_REC_RIR    = _HERE / "Rec-RIR"


# ── audio helpers ──────────────────────────────────────────────────────────────

def load_audio(path, sr=44100):
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y


def convolve_ir(dry, ir):
    wet = fftconvolve(dry, ir, mode="full")
    peak = np.abs(wet).max()
    return wet / peak if peak > 0 else wet


# ── metrics ────────────────────────────────────────────────────────────────────

def dbfs(signal):
    rms = np.sqrt(np.mean(signal.astype(np.float64) ** 2))
    return 20.0 * np.log10(rms) if rms > 1e-12 else -np.inf


def log_spectral_distance(a, b, n_fft=2048):
    L = max(len(a), len(b))
    a = np.pad(a, (0, L - len(a)))
    b = np.pad(b, (0, L - len(b)))
    Sa = np.abs(np.fft.rfft(a, n=n_fft)) + 1e-12
    Sb = np.abs(np.fft.rfft(b, n=n_fft)) + 1e-12
    return float(np.sqrt(np.mean((20 * np.log10(Sa) - 20 * np.log10(Sb)) ** 2)))


def normalized_cross_correlation(a, b):
    na = a / (np.linalg.norm(a) + 1e-12)
    nb = b / (np.linalg.norm(b) + 1e-12)
    xc = np.correlate(na, nb, mode="full")
    peak_idx = int(np.argmax(np.abs(xc)))
    peak = float(np.abs(xc[peak_idx]))
    lag = peak_idx - (len(nb) - 1)
    return peak, lag


def estimate_rt60(ir, sr=44100):
    energy = ir.astype(np.float64) ** 2
    decay = np.cumsum(energy[::-1])[::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        decay_db = 10.0 * np.log10(np.where(decay > 0, decay / (decay[0] + 1e-12), 1e-12))
    t = np.arange(len(ir)) / sr
    mask = (decay_db <= -5) & (decay_db >= -35)
    if mask.sum() < 4:
        return None
    try:
        slope, _ = np.polyfit(t[mask], decay_db[mask], 1)
        if slope >= 0:
            return None
        return float(-60.0 / slope)
    except Exception:
        return None


def compare_irs(gt_ir, est_ir, sr=44100):
    gt  = gt_ir  / (np.abs(gt_ir).max()  + 1e-12)
    est = est_ir / (np.abs(est_ir).max() + 1e-12)
    L = max(len(gt), len(est))
    gt_pad  = np.pad(gt,  (0, L - len(gt)))
    est_pad = np.pad(est, (0, L - len(est)))
    residual = est_pad - gt_pad
    gt_power  = float(np.mean(gt_pad ** 2))
    res_power = float(np.mean(residual ** 2))
    gt_rt60   = estimate_rt60(gt_pad,  sr)
    est_rt60  = estimate_rt60(est_pad, sr)
    ncc_peak, lag_samp = normalized_cross_correlation(gt_pad, est_pad)
    return {
        "gt_dbfs":       dbfs(gt_pad),
        "est_dbfs":      dbfs(est_pad),
        "dbfs_diff":     dbfs(est_pad) - dbfs(gt_pad),
        "residual_dbfs": dbfs(residual),
        "snr_db":        10.0 * np.log10(gt_power / (res_power + 1e-12)),
        "ncc_peak":      ncc_peak,
        "lag_ms":        lag_samp / sr * 1000.0,
        "lsd_db":        log_spectral_distance(gt, est),
        "gt_rt60_s":     gt_rt60,
        "est_rt60_s":    est_rt60,
        "rt60_err_s":    (est_rt60 - gt_rt60) if (gt_rt60 and est_rt60) else None,
    }


# ── REC-RIR inference ──────────────────────────────────────────────────────────

def run_rec_rir(rec_rir_dir, wet_dir, out_dir, config=None, ckpt=None):
    rec_rir_dir = Path(rec_rir_dir)
    config = Path(config) if config else rec_rir_dir / "config" / "Rec-RIR.toml"
    ckpt   = Path(ckpt)   if ckpt   else rec_rir_dir / "ckpt"   / "epoch35.tar"
    if not config.exists():
        raise FileNotFoundError(f"REC-RIR config not found: {config}")
    if not ckpt.exists():
        raise FileNotFoundError(f"REC-RIR checkpoint not found: {ckpt}")
    cmd = [
        sys.executable,
        str(rec_rir_dir / "inference.py"),
        "-c",     str(config),
        "--ckpt", str(ckpt),
        "-i",     str(wet_dir),
        "-o",     str(out_dir),
    ]
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    if result.returncode != 0:
        raise RuntimeError(f"REC-RIR inference failed:\n{result.stderr}")


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  REC-RIR Custom Audio Experiment")
    print("=" * 60)
    print()

    audio_dir   = Path("/workspace/Rec-RIR_assignment/dataset/audio/chinese")
    work_dir    = Path("/workspace/Rec-RIR_assignment/ir_experiment_custom_out")
    ir_dir      = Path("/workspace/Rec-RIR_assignment/dataset/rirs_real")
    rec_rir_dir = _REC_RIR

    for label, p in [("Audio folder", audio_dir), ("IR folder", ir_dir), ("Rec-RIR repo", rec_rir_dir)]:
        if not p.exists():
            sys.exit(f"ERROR: {label} not found at '{p}'")

    seed    = 42
    chunk_s = CHUNK_S

    random.seed(seed)
    np.random.seed(seed)

    # Detect sample rate from the first audio file
    audio_files = (
        list(audio_dir.glob("*.wav")) +
        list(audio_dir.glob("*.flac")) +
        list(audio_dir.glob("*.mp3")) +
        list(audio_dir.glob("*.ogg"))
    )
    if not audio_files:
        sys.exit(f"ERROR: No audio files found in '{audio_dir}'")

    import soundfile as _sf
    try:
        native_sr = _sf.info(str(sorted(audio_files)[0])).samplerate
    except Exception:
        native_sr = 44100
    # Resample everything to 44100 Hz
    sr = 44100
    print(f"\nNative sample rate: {native_sr} Hz → resampling to {sr} Hz for REC-RIR")
    print(f"Clip length: {chunk_s}s  |  IR folder: {ir_dir}")
    print(f"Rec-RIR: {rec_rir_dir}")
    print()

    ir_paths = sorted(ir_dir.glob("*.wav"))
    if not ir_paths:
        sys.exit(f"ERROR: No IR WAVs found in '{ir_dir}'")

    print(f"Found {len(audio_files)} audio file(s), {len(ir_paths)} IR(s)")
    print()

    print("[DEBUG] Audio file native sample rates:")
    for ap in sorted(audio_files):
        try:
            info = _sf.info(str(ap))
            print(f"  {ap.name}: {info.samplerate} Hz")
        except Exception as e:
            print(f"  {ap.name}: ERROR ({e})")
    print("[DEBUG] IR file native sample rates:")
    for ip in ir_paths:
        try:
            info = _sf.info(str(ip))
            print(f"  {ip.name}: {info.samplerate} Hz")
        except Exception as e:
            print(f"  {ip.name}: ERROR ({e})")
    print()

    wet_dir    = work_dir / "wet"
    est_ir_dir = work_dir / "estimated_irs"
    for d in [wet_dir, est_ir_dir]:
        d.mkdir(parents=True, exist_ok=True)

    chunk_samp = int(chunk_s * sr)

    # ── Step 1: convolve ───────────────────────────────────────────────────────
    print(f"=== Step 1: Convolving {len(audio_files)} file(s) with random IRs ===")
    metadata = []
    for i, audio_path in enumerate(sorted(audio_files)):
        ir_path = random.choice(ir_paths)

        dry = load_audio(audio_path, sr=sr)
        if len(dry) < chunk_samp:
            dry = np.pad(dry, (0, chunk_samp - len(dry)))
        start = random.randint(0, max(0, len(dry) - chunk_samp))
        dry   = dry[start:start + chunk_samp]

        ir  = load_audio(ir_path, sr=sr)
        wet = convolve_ir(dry, ir)
        wet = wet[: chunk_samp * 2]

        pair_id  = f"pair_{i:04d}"
        wet_path = wet_dir / f"{pair_id}.wav"
        sf.write(str(wet_path), wet, sr)
        _wet_info = _sf.info(str(wet_path))
        print(f"  [DEBUG] {wet_path.name}: written SR={_wet_info.samplerate} Hz, "
              f"frames={_wet_info.frames}, duration={_wet_info.duration:.3f}s")

        metadata.append({
            "pair_id":    pair_id,
            "ir_path":    str(ir_path),
            "ir_name":    ir_path.name,
            "audio_file": str(audio_path),
            "wet_file":   str(wet_path),
        })
        print(f"  [{i+1}/{len(audio_files)}] {audio_path.name}  +  {ir_path.name}")

    with open(work_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # ── Step 2: REC-RIR inference ──────────────────────────────────────────────
    _ckpt_path = "/workspace/Rec-RIR_assignment/runs/experiment5/ckpt/best.tar"
    print(f"\n=== Step 2: Running REC-RIR inference ===")
    print(f"[DEBUG] Using checkpoint: {_ckpt_path}")
    run_rec_rir(rec_rir_dir, wet_dir, est_ir_dir, ckpt=_ckpt_path)

    # ── Step 3: compare ────────────────────────────────────────────────────────
    print(f"\n=== Step 3: Comparing estimated vs ground-truth IRs ===\n")
    all_metrics = []

    for entry in metadata:
        pair_id = entry["pair_id"]
        candidates = list((est_ir_dir / "rir").glob(f"{pair_id}*.wav"))
        if not candidates:
            print(f"  WARNING: no estimated IR found for {pair_id} — skipping")
            continue

        gt_ir  = load_audio(entry["ir_path"], sr=sr)
        est_ir = load_audio(candidates[0],     sr=sr)

        m = compare_irs(gt_ir, est_ir, sr=sr)
        m["pair_id"]    = pair_id
        m["ir_name"]    = entry["ir_name"]
        m["audio_file"] = Path(entry["audio_file"]).name
        all_metrics.append(m)

        print(f"── {pair_id}  {m['audio_file']}  +  {m['ir_name']}")
        print(f"   GT dBFS:            {m['gt_dbfs']:+7.2f} dBFS")
        print(f"   Estimated dBFS:     {m['est_dbfs']:+7.2f} dBFS")
        print(f"   dBFS diff:          {m['dbfs_diff']:+7.2f} dB   (est − gt)")
        print(f"   Residual dBFS:      {m['residual_dbfs']:+7.2f} dBFS")
        print(f"   SNR:                {m['snr_db']:7.2f} dB")
        print(f"   NCC peak:           {m['ncc_peak']:7.4f}       (lag {m['lag_ms']:+.1f} ms)")
        print(f"   Log-spectral dist:  {m['lsd_db']:7.2f} dB")
        if m["rt60_err_s"] is not None:
            print(f"   RT60:               {m['gt_rt60_s']:.3f}s → {m['est_rt60_s']:.3f}s  "
                  f"(err {m['rt60_err_s']:+.3f}s)")
        else:
            print(f"   RT60:               N/A")
        print()

    # ── summary ────────────────────────────────────────────────────────────────
    if all_metrics:
        print("=== Summary (mean ± std across all files) ===")
        for key, label in [
            ("dbfs_diff",     "dBFS diff (est − gt)"),
            ("residual_dbfs", "Residual dBFS"),
            ("snr_db",        "SNR (dB)"),
            ("ncc_peak",      "NCC peak"),
            ("lag_ms",        "Lag (ms)"),
            ("lsd_db",        "Log-spectral dist (dB)"),
            ("rt60_err_s",    "RT60 error (s)"),
        ]:
            vals = [m[key] for m in all_metrics if m.get(key) is not None]
            if vals:
                print(f"  {label:<28s}  {np.mean(vals):+8.3f}  ±  {np.std(vals):.3f}")

    results_path = work_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
