"""
End-to-end pipeline for the audio logistic-regression project.

    python run.py                 # synthetic voiced/unvoiced data (offline, default)
    python run.py --speech        # real Google Speech Commands "yes" vs "no" (needs torchaudio)

Produces metrics on stdout and figures in ./results/.
"""

from __future__ import annotations
import argparse
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix,
                             precision_recall_fscore_support, accuracy_score)
from sklearn.decomposition import PCA

from src.features import extract_batch, FEATURE_NAMES
from src.data import make_synthetic_dataset, load_speech_commands
from src.model import LogisticRegressionScratch

RESULTS = "results"
CLASS_NAMES = None  # set at runtime


def standardize(train, *others):
    mu = train.mean(dim=0, keepdim=True)
    sd = train.std(dim=0, keepdim=True).clamp_min(1e-8)
    return ((train - mu) / sd, *[(o - mu) / sd for o in others]), (mu, sd)


def main(use_speech: bool):
    global CLASS_NAMES
    torch.manual_seed(0)

    # ---- 1. data ----
    if use_speech:
        waveforms, labels, sr = load_speech_commands()
        CLASS_NAMES = ["yes", "no"]
    else:
        waveforms, labels, sr = make_synthetic_dataset(n_per_class=400, seed=0)
        CLASS_NAMES = ["voiced", "unvoiced"]
    print(f"dataset: {len(labels)} clips  |  classes: {CLASS_NAMES}  |  sr={sr}")

    # ---- 2. features ----
    X = extract_batch(waveforms, sr)               # (N, 6)
    y = labels

    Xtr, Xtmp, ytr, ytmp = train_test_split(
        X.numpy(), y.numpy(), test_size=0.4, random_state=0, stratify=y.numpy())
    Xval, Xte, yval, yte = train_test_split(
        Xtmp, ytmp, test_size=0.5, random_state=0, stratify=ytmp)
    Xtr, Xval, Xte = map(lambda a: torch.tensor(a, dtype=torch.float32), (Xtr, Xval, Xte))
    ytr, yval, yte = map(lambda a: torch.tensor(a), (ytr, yval, yte))

    (Xtr_s, Xval_s, Xte_s), _ = standardize(Xtr, Xval, Xte)

    # ---- 3. train from-scratch model ----
    model = LogisticRegressionScratch(n_features=X.shape[1], l2=1e-3, seed=0)
    model.fit(Xtr_s, ytr, lr=0.5, epochs=500, verbose=True)

    # ---- 4. evaluate ----
    proba = model.predict_proba(Xte_s).numpy()
    pred = (proba >= 0.5).astype(int)
    acc = accuracy_score(yte.numpy(), pred)
    auc = roc_auc_score(yte.numpy(), proba)
    prec, rec, f1, _ = precision_recall_fscore_support(
        yte.numpy(), pred, average="binary", zero_division=0)
    print(f"\nTEST  acc={acc:.3f}  auc={auc:.3f}  precision={prec:.3f} "
          f"recall={rec:.3f}  f1={f1:.3f}")

    # ---- 5. sklearn cross-check (proves the from-scratch impl is correct) ----
    sk = LogisticRegression(C=1e3, max_iter=1000).fit(Xtr_s.numpy(), ytr.numpy())
    sk_acc = accuracy_score(yte.numpy(), sk.predict(Xte_s.numpy()))
    print(f"sklearn LogisticRegression test acc={sk_acc:.3f} "
          f"(from-scratch weights should closely match)")
    print("\nodds ratios (per +1 std):")
    for name, orr in model.odds_ratios(FEATURE_NAMES).items():
        print(f"  {name:>10s}: {orr:.3f}")

    _plots(model, Xte_s, yte, proba, pred, X, y)
    print(f"\nfigures written to ./{RESULTS}/")


def _plots(model, Xte_s, yte, proba, pred, X_all, y_all):
    yte_np = yte.numpy()

    # loss curve
    plt.figure(figsize=(5, 3.2))
    plt.plot(model.history, color="#2a6f97")
    plt.xlabel("epoch"); plt.ylabel("BCE loss"); plt.title("Training loss (manual GD)")
    plt.tight_layout(); plt.savefig(f"{RESULTS}/loss_curve.png", dpi=130); plt.close()

    # ROC
    fpr, tpr, _ = roc_curve(yte_np, proba)
    plt.figure(figsize=(4.2, 4))
    plt.plot(fpr, tpr, color="#2a6f97", lw=2,
             label=f"AUC = {roc_auc_score(yte_np, proba):.3f}")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("false positive rate"); plt.ylabel("true positive rate")
    plt.title("ROC curve"); plt.legend()
    plt.tight_layout(); plt.savefig(f"{RESULTS}/roc_curve.png", dpi=130); plt.close()

    # confusion matrix
    cm = confusion_matrix(yte_np, pred)
    plt.figure(figsize=(3.8, 3.4))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks([0, 1], CLASS_NAMES); plt.yticks([0, 1], CLASS_NAMES)
    plt.xlabel("predicted"); plt.ylabel("true"); plt.title("Confusion matrix")
    plt.tight_layout(); plt.savefig(f"{RESULTS}/confusion_matrix.png", dpi=130); plt.close()

    # coefficients as odds ratios
    ors = model.odds_ratios(FEATURE_NAMES)
    names = list(ors.keys()); vals = [ors[n] for n in names]
    colors = ["#c1121f" if v < 1 else "#2a9d8f" for v in vals]
    plt.figure(figsize=(5, 3.4))
    plt.barh(names, vals, color=colors)
    plt.axvline(1.0, color="grey", ls="--")
    plt.xlabel("odds ratio (per +1 std)"); plt.title("Feature influence")
    plt.tight_layout(); plt.savefig(f"{RESULTS}/odds_ratios.png", dpi=130); plt.close()

    # decision boundary in 2D PCA space
    pca = PCA(n_components=2)
    mu = X_all.mean(0, keepdim=True); sd = X_all.std(0, keepdim=True).clamp_min(1e-8)
    Z = pca.fit_transform(((X_all - mu) / sd).numpy())
    m2 = LogisticRegressionScratch(2, l2=1e-3).fit(
        torch.tensor(Z, dtype=torch.float32), y_all, lr=0.5, epochs=500)
    xx, yy = np.meshgrid(np.linspace(Z[:, 0].min()-1, Z[:, 0].max()+1, 200),
                         np.linspace(Z[:, 1].min()-1, Z[:, 1].max()+1, 200))
    grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)
    zz = m2.predict_proba(grid).numpy().reshape(xx.shape)
    plt.figure(figsize=(4.8, 4))
    plt.contourf(xx, yy, zz, levels=20, cmap="RdBu_r", alpha=0.6)
    for lab, name in enumerate(CLASS_NAMES):
        pts = Z[y_all.numpy() == lab]
        plt.scatter(pts[:, 0], pts[:, 1], s=8, label=name, edgecolor="k", linewidth=0.2)
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("Decision boundary (PCA space)")
    plt.legend(); plt.tight_layout()
    plt.savefig(f"{RESULTS}/decision_boundary.png", dpi=130); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--speech", action="store_true",
                    help="use real Speech Commands yes/no instead of synthetic audio")
    args = ap.parse_args()
    main(use_speech=args.speech)
