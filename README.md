# Audio Classification with Logistic Regression (from scratch, in PyTorch)

Binary sound classification from classical DSP features, using logistic regression
implemented from scratch in PyTorch — manual sigmoid model, hand-written binary
cross-entropy, and an explicit gradient-descent loop (no `nn.Linear`, no `BCELoss`,
no off-the-shelf solver).

## Problem statement

Given a short audio clip, decide which of two sound classes it belongs to — a
**voiced/sonorant** sound (vowel-like, harmonic) versus an **unvoiced/fricative**
sound (noise-like, breathy). This voiced–unvoiced distinction is a genuine building
block of real speech-processing pipelines (speech coding, phoneme segmentation,
voice activity detection). The catch: a linear model cannot use a raw waveform, so
the real question is *which compact, interpretable features let a simple linear
classifier separate these sounds, and how well?*

## Approach

1. **Feature extraction** (`src/features.py`) — compute six interpretable DSP
   features per clip directly from `torch.stft`: RMS energy, zero-crossing rate,
   spectral centroid, spectral bandwidth, 85% spectral roll-off, and spectral
   flatness. Small and *named* on purpose, so each learned weight is explainable.
2. **Model** (`src/model.py`) — logistic regression as raw `w`, `b` tensors;
   stable log-sigmoid BCE; manual `w ← w − lr·∇w` updates using autograd gradients.
3. **Evaluation** (`run.py`) — standardized features, stratified train/val/test
   split, and a scikit-learn `LogisticRegression` cross-check to confirm the
   from-scratch weights are correct.

Data is synthetic by default (generated offline in `src/data.py`, with deliberate
class overlap so the task is realistic rather than trivially separable). A drop-in
loader for real **Google Speech Commands** (`"yes"` vs `"no"`) is included.

## Results (synthetic data, seed 0)

| metric | from-scratch | sklearn (cross-check) |
|---|---|---|
| test accuracy | 0.82 | 0.81 |
| ROC-AUC | 0.92 | — |
| precision / recall / F1 | 0.82 / 0.83 / 0.82 | — |

The from-scratch and library implementations agree to within noise, confirming
correctness. Accuracy is intentionally below 100%: the classes overlap, so some
clips are genuinely ambiguous.

| | |
|---|---|
| ![ROC](results/roc_curve.png) | ![Confusion matrix](results/confusion_matrix.png) |
| ![Decision boundary](results/decision_boundary.png) | ![Odds ratios](results/odds_ratios.png) |

**Interpretation.** Because features are standardized and named, each coefficient
reads as an odds ratio (multiplicative change in the odds of "unvoiced" per +1 SD).
Spectral centroid, bandwidth, and flatness sit well above 1 — brighter, broader,
noisier spectra push the prediction toward *unvoiced*, exactly as signal-processing
intuition predicts.

## Run it

```bash
pip install -r requirements.txt
python run.py            # synthetic audio (offline, default)
python run.py --speech   # real Speech Commands yes/no (needs: pip install torchaudio)
```

## Key concepts covered

- Logistic regression / GLMs; the sigmoid model and decision boundary
- Binary cross-entropy loss (stable log-sigmoid form)
- Gradient descent written by hand; PyTorch autograd; L2 regularization
- Standardization and stratified train/val/test splitting
- Classical audio/DSP features from the STFT (centroid, bandwidth, roll-off,
  flatness, ZCR, RMS)
- Evaluation: accuracy, precision/recall/F1, ROC/AUC, confusion matrix
- Coefficient interpretation via odds ratios
- Correctness validation against a reference implementation (scikit-learn)

## Repository layout

```
logistic-regression-audio/
├── run.py                 # end-to-end pipeline + figures
├── requirements.txt
├── src/
│   ├── features.py        # DSP feature extraction (torch.stft)
│   ├── data.py            # synthetic generator + Speech Commands loader
│   └── model.py           # from-scratch logistic regression
├── notebooks/
│   └── logistic_regression_audio.ipynb   # narrative walkthrough (imports from src/)
└── results/               # generated figures
```

## Walkthrough notebook

`notebooks/logistic_regression_audio.ipynb` is a narrated walkthrough — it visualises a
sample clip (waveform + spectrum), shows the feature distributions separating the classes,
trains the from-scratch model, and interprets the odds ratios, with all figures pre-rendered
so it reads on GitHub without running. It **imports from `src/`** rather than copying code,
so the modules stay the single source of truth. Launch it from the `notebooks/` folder
(`jupyter lab`); the first cell adds the repo root to the path automatically.
