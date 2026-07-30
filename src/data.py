"""
Data sources.

Two paths:
1. make_synthetic_dataset(...)  -- default. Generates a realistic binary audio task
   entirely offline: voiced/sonorant sounds (class 0) vs unvoiced/fricative-like
   noisy sounds (class 1). This is a genuine speech-processing distinction
   (voiced vs unvoiced detection), not a toy giveaway: per-sample randomness in
   pitch, harmonics, noise and duration makes the classes overlap, so the model
   has to actually learn.

2. load_speech_commands(...)    -- optional. Real Google Speech Commands audio,
   "yes" vs "no", via torchaudio. Swap it in on your own machine for a real-data run.
"""

from __future__ import annotations
import torch

SR = 16000  # sample rate (Hz)


def _voiced_component(n, sr, g):
    """Harmonic, low-brightness sound: fundamental + decaying harmonics."""
    t = torch.arange(n) / sr
    f0 = 90 + 160 * torch.rand(1, generator=g).item()          # 90-250 Hz pitch
    x = torch.zeros(n)
    n_harm = torch.randint(3, 10, (1,), generator=g).item()    # wider -> some brighter voiced
    for k in range(1, n_harm + 1):
        amp = 1.0 / k
        x += amp * torch.sin(2 * torch.pi * f0 * k * t + torch.rand(1, generator=g).item())
    return x / (x.abs().max() + 1e-8)


def _unvoiced_component(n, sr, g):
    """Fricative-like sound: high-pass filtered noise + weak high tone."""
    t = torch.arange(n) / sr
    noise = torch.randn(n, generator=g)
    kernel = torch.ones(15) / 15
    low = torch.nn.functional.conv1d(
        noise.view(1, 1, -1), kernel.view(1, 1, -1), padding=7
    ).view(-1)[:n]
    hp = noise - low
    f_hi = 1500 + 3000 * torch.rand(1, generator=g).item()     # 1.5-4.5 kHz (overlaps voiced)
    hp += 0.3 * torch.sin(2 * torch.pi * f_hi * t)
    return hp / (hp.abs().max() + 1e-8)


def _blend(sr, dur, voiced_weight, g):
    """Mix voiced + unvoiced energy. The mixing weight is what makes classes overlap:
    a mostly-voiced clip (weight 0.55) and a mostly-unvoiced clip (weight 0.45) are
    genuinely confusable, so the model can't hit 100%."""
    n = int(sr * dur)
    v = _voiced_component(n, sr, g)
    u = _unvoiced_component(n, sr, g)
    w = voiced_weight * v + (1 - voiced_weight) * u
    w = w + 0.08 * torch.randn(n, generator=g)                 # measurement noise
    return w / (w.abs().max() + 1e-8)


def make_synthetic_dataset(n_per_class: int = 400, seed: int = 0):
    """
    Returns (waveforms, labels, sr). Class 0 ('voiced') draws a voiced_weight in
    [0.40, 1.0]; class 1 ('unvoiced') in [0.0, 0.60]. The overlap in [0.40, 0.60]
    produces ambiguous clips -> a realistic (not perfect) classification task.
    """
    g = torch.Generator().manual_seed(seed)
    waveforms, labels = [], []
    for label in (0, 1):
        for _ in range(n_per_class):
            dur = 0.4 + 0.4 * torch.rand(1, generator=g).item()
            if label == 0:
                vw = 0.40 + 0.60 * torch.rand(1, generator=g).item()
            else:
                vw = 0.00 + 0.60 * torch.rand(1, generator=g).item()
            waveforms.append(_blend(SR, dur, vw, g))
            labels.append(label)
    labels = torch.tensor(labels, dtype=torch.long)
    perm = torch.randperm(len(labels), generator=g)
    waveforms = [waveforms[i] for i in perm.tolist()]
    labels = labels[perm]
    return waveforms, labels, SR


def load_speech_commands(root: str = "./_data", classes=("yes", "no"),
                         max_per_class: int | None = 500):
    """
    Real-data path (needs `pip install torchaudio` and a network download on first run).
    Returns (waveforms, labels, sr) with the same interface as the synthetic set.
    """
    import torchaudio
    ds = torchaudio.datasets.SPEECHCOMMANDS(root=root, download=True, subset="training")
    buckets = {c: [] for c in classes}
    for wav, sr, label, *_ in ds:
        if label in buckets and (max_per_class is None or len(buckets[label]) < max_per_class):
            buckets[label].append(wav.mean(dim=0))                # mono
        if all(len(v) >= (max_per_class or 1e9) for v in buckets.values()):
            break
    waveforms, labels = [], []
    for idx, c in enumerate(classes):
        for w in buckets[c]:
            waveforms.append(w)
            labels.append(idx)
    return waveforms, torch.tensor(labels, dtype=torch.long), 16000
