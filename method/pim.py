# @author: Pengyu Wang
# @email: wangpengyu@westlake.edu.cn
# @description: VEM algorithm.

import torch
from torch import vmap
from torch.nn.functional import pad
import numpy as np
import torchaudio
import soundfile as sf


class PIM:
    def __init__(self, sr=44100, *args, **kwargs):
        """
        Initialization
        """
        self.sr = sr

        pi = np.pi
        duration = 8.192
        f1 = 62.5
        f2 = self.sr / 2
        w1 = 2 * pi * f1 / self.sr
        w2 = 2 * pi * f2 / self.sr
        num_sample = int(duration * self.sr)
        sinesweep = np.zeros(num_sample)

        taxis = np.arange(0, num_sample, 1) / (num_sample - 1)

        lw = np.log(w2 / w1)
        sinesweep = np.sin(w1 * (num_sample - 1) / lw * (np.exp(taxis * lw) - 1))

        envelope = (w2 / w1) ** (-taxis)

        invfilter = np.flipud(sinesweep) * envelope
        scaling = pi * num_sample * (w1 / w2 - 1) / (2 * (w2 - w1) * np.log(w1 / w2))
        invfilter = invfilter / scaling

        _pad = int(self.sr * 0.032)
        sinesweep = self.apply_ramp(
            sinesweep,
            left_ramp_sample=int(self.sr * 0.016),
            right_ramp_sample=int(self.sr * 0.008),
        )

        self.sinesweep = pad(torch.from_numpy(sinesweep).float(), (_pad, _pad))

        self.invfilter = pad(torch.from_numpy(invfilter).float(), (_pad, _pad))

    def init_seg(self, TF, model, Obs_wav, *args, **kwargs):
        """
        对每段音频的初始化
        input:
            Obs: [F,T] complex
        return:
            Obs: [F,T] complex 观测频谱
            Sig_var: [F,T] real 干净语音先验方差
            Noi_var: [F,T] real 噪声先验方差
            CTF: [F,L] complex CTF滤波器
            Err_var: [F] real 误差方差
        """

        self.device = Obs_wav.device

        Obs_wav = Obs_wav.squeeze()
        Obs_wav_normed = TF.norm_amplitude(Obs_wav)
        Obs = TF.stft(Obs_wav_normed, "complex")  # [F,T] complex
        F, T = Obs.shape
        self.dtype = Obs.dtype

        _, CTF_ft, _ = model(TF.preprocess(Obs.unsqueeze(0).unsqueeze(1)))
        CTF = TF.postprocess(CTF_ft).squeeze()
        CTF=CTF.flip(-1)
        L = CTF.shape[-1]

        return CTF

    @torch.no_grad()
    def process(self, Obs_wav, model, TF, device, *args, **kwargs):

        CTF = self.init_seg(TF, model, Obs_wav)
        L = CTF.shape[-1]

        sinesweep = self.sinesweep.to(device)
        invfilter = self.invfilter.to(device)
        sinesweep_spec = TF.stft(sinesweep, "complex")

        # ── CTF windowing ─────────────────────────────────────────────────────
        # The model outputs diffuse CTF energy across all 120 taps, producing
        # a shallow Schroeder decay that inflates RT60 measurements.
        # An exponential window forces later taps toward zero before synthesis,
        # giving the recovered RIR a faster, cleaner decay.
        # ctf_window_db controls how many dB the last tap is attenuated
        # relative to the first. 40 dB ≈ 2× the expected noise floor offset.
        ctf_window_db = 40.0
        L = CTF.shape[-1]
        window = torch.exp(
            -torch.arange(L, dtype=CTF.real.dtype, device=CTF.device)
            * (ctf_window_db * torch.log(torch.tensor(10.0)) / (10.0 * L))
        )
        CTF = CTF * window.unsqueeze(0)   # [F, L] × [1, L]

        CTF_ret = CTF.unsqueeze(2)

        sinesweep_spec = pad(sinesweep_spec, (L - 1, L - 1))  # [F,T+L-1]
        sinesweep_spec = sinesweep_spec.unfold(1, L, 1)  # [F,T,L] complex

        ir_spec = torch.matmul(sinesweep_spec, CTF_ret).squeeze()
        ir = TF.istft(ir_spec, "complex")

        rir = torchaudio.functional.convolve(invfilter, ir, mode="full").to("cpu")

        rir = rir[torch.argmax(rir.abs()) - int(self.sr * 0.0025) :]
        if rir.abs().max() > 1:
            rir /= rir.abs().max()

        rir = rir[:self.sr * 2]

        # ── energy-based truncation ───────────────────────────────────────────
        # The model's CTF output has a non-zero noise floor across all taps,
        # producing a persistent low-level tail that inflates RT60 measurements.
        # Estimate the noise floor from the last 20% of the output, then zero
        # everything that falls within noise_gate_db dB of that floor.
        noise_gate_db = 10.0          # dB above noise floor to keep
        noise_floor_frac = 0.20       # fraction of tail used to estimate floor

        energy = rir.pow(2)
        tail_start = int(len(rir) * (1.0 - noise_floor_frac))
        noise_floor = energy[tail_start:].mean().clamp(min=1e-12)
        threshold = noise_floor * (10 ** (noise_gate_db / 10))

        # running average energy (10 ms window)
        win = max(1, int(self.sr * 0.010))
        kernel = torch.ones(1, 1, win, device=rir.device) / win
        run_energy = torch.nn.functional.conv1d(
            energy.view(1, 1, -1), kernel, padding=win // 2
        ).squeeze()

        # find last sample where running energy exceeds threshold
        above = (run_energy > threshold).nonzero(as_tuple=False)
        if above.numel() > 0:
            cut = int(above[-1].item()) + win
            rir = rir[:cut]

        return rir

    def apply_ramp(self, signal, left_ramp_sample=512, right_ramp_sample=512):

        n_samples = len(signal)
        left_ramp_length = left_ramp_sample
        right_ramp_length = right_ramp_sample

        left_ramp = np.hanning(left_ramp_length * 2)[:left_ramp_length]
        right_ramp = np.hanning(right_ramp_length * 2)[:right_ramp_length]

        output = signal.copy()
        output[:left_ramp_length] *= left_ramp
        output[-right_ramp_length:] *= right_ramp[::-1]

        return output
