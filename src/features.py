"""
Audio feature extraction — implemented with torch.stft only (no torchaudio needed).

We deliberately use a small set of *interpretable* classical DSP features rather than
a large opaque MFCC vector. Because logistic regression is a linear model with named,
standardized inputs, each learned coefficient then has a real, explainable meaning
(via its odds ratio) — which is the whole pedagogical point of this project.

Features per clip (all scalars):
    rms            - loudness / signal energy
    zcr            - zero-crossing rate (rough proxy for dominant frequency / noisiness)
    centroid       - spectral centroid ("brightness", centre of mass of the spectrum)
    bandwidth      - spectral spread around the centroid
    rolloff85      - frequency below which 85% of spectral energy lies
    flatness       - spectral flatness (tone-like -> 0, noise-like -> 1)
"""

from __future__ import annotations
import torch

FEATURE_NAMES = ["rms", "zcr", "centroid", "bandwidth", "rolloff85", "flatness"]
EPS = 1e-8


def _power_spectrum(x: torch.Tensor, sr: int, n_fft: int = 512):
    """Return (freqs, mean power spectrum averaged over frames) for a 1-D signal."""
    hop = n_fft // 2
    window = torch.hann_window(n_fft, device=x.device)
    stft = torch.stft(
        x, n_fft=n_fft, hop_length=hop, window=window,
        return_complex=True, center=True,
    )
    power = stft.abs().pow(2)                       # (freq_bins, frames)
    mean_power = power.mean(dim=1)                  # average over time -> (freq_bins,)
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sr).to(x.device)
    return freqs, mean_power


def extract_features(x: torch.Tensor, sr: int) -> torch.Tensor:
    """
    x: 1-D waveform tensor. Returns a (6,) feature tensor in FEATURE_NAMES order.
    """
    x = x - x.mean()                               # remove DC offset
    freqs, S = _power_spectrum(x, sr)
    S_sum = S.sum() + EPS

    # time-domain
    rms = x.pow(2).mean().clamp_min(EPS).sqrt()
    signs = torch.sign(x)
    zcr = (signs[1:] != signs[:-1]).float().mean()

    # spectral
    centroid = (freqs * S).sum() / S_sum
    bandwidth = (((freqs - centroid) ** 2 * S).sum() / S_sum).clamp_min(EPS).sqrt()

    cumulative = torch.cumsum(S, dim=0)
    threshold = 0.85 * S.sum()
    idx = torch.searchsorted(cumulative, threshold).clamp(max=len(freqs) - 1)
    rolloff85 = freqs[idx]

    log_S = torch.log(S + EPS)
    flatness = torch.exp(log_S.mean()) / (S.mean() + EPS)

    return torch.stack([rms, zcr, centroid, bandwidth, rolloff85, flatness])


def extract_batch(waveforms, sr: int) -> torch.Tensor:
    """waveforms: iterable of 1-D tensors -> (N, 6) feature matrix."""
    return torch.stack([extract_features(w, sr) for w in waveforms])
