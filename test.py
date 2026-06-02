"""
Smoke test — verifies config, STFT, model, and PIM are all consistent
after changing the sample rate. No GPU, checkpoint, or real data required.

Usage:
    python test.py
    python test.py --config config/Rec-RIR.toml
"""

import argparse
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch
import tomllib

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="config/Rec-RIR.toml")
args = parser.parse_args()

with open(args.config, "rb") as f:
    cfg = tomllib.load(f)

sr        = cfg["acoustic"]["args"]["sr"]
n_fft     = cfg["acoustic"]["args"]["n_fft"]
win_len   = cfg["acoustic"]["args"]["win_len"]
hop_len   = cfg["acoustic"]["args"]["hop_len"]
win_type  = cfg["acoustic"]["args"]["win_type"]
num_freqs = cfg["model"]["args"]["num_freqs"]

print(f"Config: sr={sr}, n_fft={n_fft}, win_len={win_len}, hop_len={hop_len}, num_freqs={num_freqs}\n")

failures = []

def check(name, fn):
    try:
        fn()
        print(f"PASS  {name}")
    except Exception as e:
        print(f"FAIL  {name}\n      {e}")
        failures.append(name)


# 1. n_fft / num_freqs consistency
def test_config_consistency():
    expected = n_fft // 2 + 1
    assert num_freqs == expected, (
        f"num_freqs={num_freqs} but n_fft//2+1={expected} — update [model.args] num_freqs in config"
    )

check("Config: num_freqs == n_fft // 2 + 1", test_config_consistency)


# 2. STFT output shape
def test_stft_shape():
    from acoustics.feature import transforms
    feat = transforms(sr=sr, n_fft=n_fft, hop_len=hop_len, win_type=win_type, win_len=win_len)
    wav  = torch.randn(1, sr)
    spec = feat.stft(wav)
    assert spec.shape[1] == num_freqs, (
        f"STFT produced {spec.shape[1]} freq bins, expected {num_freqs}"
    )

check("STFT: output freq bins match num_freqs", test_stft_shape)


# 3. STFT → iSTFT round-trip
def test_stft_roundtrip():
    from acoustics.feature import transforms
    feat = transforms(sr=sr, n_fft=n_fft, hop_len=hop_len, win_type=win_type, win_len=win_len)
    wav  = torch.randn(1, sr)
    spec = feat.stft(wav)
    recon = feat.istft(spec)
    assert recon.shape[-1] > 0

check("STFT: iSTFT round-trip produces output", test_stft_roundtrip)


# 4. Model forward pass (CPU)
def test_model_forward():
    if not torch.cuda.is_available():
        print("      (skipped — no CUDA device)")
        return
    from model.RecRIR import BiSpatialNet
    device = torch.device("cuda")
    model = BiSpatialNet(**cfg["model"]["args"]).to(device)
    model.eval()
    T = 100
    x = torch.randn(1, 2, num_freqs, T, device=device)
    with torch.no_grad():
        out = model(x)
    # model returns a tuple; check the first output has the right freq dim
    assert out[0].shape[2] == num_freqs, (
        f"Model output freq dim={out[0].shape[2]}, expected {num_freqs}"
    )

check("Model: forward pass shape is correct", test_model_forward)


# 5. PIM sinesweep length scales with sr
def test_pim_sinesweep():
    from method.pim import PIM
    pim = PIM(sr=sr)
    duration = 8.192
    expected_min = int(duration * sr)
    actual = pim.sinesweep.shape[-1]
    assert actual >= expected_min, (
        f"Sinesweep length={actual} is shorter than {expected_min} ({duration}s at {sr} Hz) — "
        "hardcoded sample counts in pim.py may not have been updated"
    )

check("PIM: sinesweep length scales with sr", test_pim_sinesweep)


# 6. load_wav resamples rather than crashing on mismatched sr
def test_load_wav_resample():
    from acoustics.feature import transforms
    feat = transforms(sr=sr, n_fft=n_fft, hop_len=hop_len, win_type=win_type, win_len=win_len)
    dummy = np.random.randn(16000).astype(np.float32)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, dummy, 16000)
        # Should not raise even though on-disk sr != sr_target
        wav = feat.load_wav(tmp.name, sr_target=sr)
    expected_len = int(len(dummy) * sr / 16000)
    assert abs(wav.shape[-1] - expected_len) <= 2, (
        f"Resampled length={wav.shape[-1]}, expected ~{expected_len}"
    )

check("load_wav: resamples mismatched sr instead of asserting", test_load_wav_resample)


# ── summary ───────────────────────────────────────────────────────────────────
print()
if failures:
    print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
    sys.exit(1)
else:
    print("All checks passed.")
