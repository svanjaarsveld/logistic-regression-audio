"""
Logistic regression, from scratch, in PyTorch.

"From scratch" here means: we do NOT use nn.Linear, nn.BCELoss, or an off-the-shelf
solver. We hold the weight vector and bias as raw tensors, write the sigmoid model and
the binary cross-entropy loss by hand, and run the gradient-descent loop ourselves.
Autograd computes the gradients (that is what using PyTorch buys us), but the update
rule w <- w - lr * grad is written explicitly so the mechanics are visible.

Model:      p(y=1 | x) = sigmoid(x . w + b)
Loss:       BCE = mean( -[ y*log(p) + (1-y)*log(1-p) ] )  + (l2/2)*||w||^2
            (computed in a numerically stable log-sigmoid form)
"""

from __future__ import annotations
import torch


class LogisticRegressionScratch:
    def __init__(self, n_features: int, l2: float = 0.0, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.w = torch.zeros(n_features, requires_grad=True)
        self.b = torch.zeros(1, requires_grad=True)
        self.l2 = l2
        self.history: list[float] = []

    def logits(self, X: torch.Tensor) -> torch.Tensor:
        return X @ self.w + self.b

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.sigmoid(self.logits(X))

    def predict(self, X: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        return (self.predict_proba(X) >= threshold).long()

    def _bce_with_logits(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # stable BCE: -[ y*log(sigmoid(z)) + (1-y)*log(sigmoid(-z)) ]
        loss = -(y * torch.nn.functional.logsigmoid(z)
                 + (1 - y) * torch.nn.functional.logsigmoid(-z)).mean()
        return loss + 0.5 * self.l2 * (self.w ** 2).sum()

    def fit(self, X: torch.Tensor, y: torch.Tensor,
            lr: float = 0.5, epochs: int = 400, verbose: bool = False):
        y = y.float()
        for epoch in range(epochs):
            z = self.logits(X)
            loss = self._bce_with_logits(z, y)
            loss.backward()
            with torch.no_grad():                     # manual gradient-descent step
                self.w -= lr * self.w.grad
                self.b -= lr * self.b.grad
                self.w.grad.zero_()
                self.b.grad.zero_()
            self.history.append(loss.item())
            if verbose and epoch % 50 == 0:
                print(f"epoch {epoch:4d}  loss {loss.item():.4f}")
        return self

    def odds_ratios(self, feature_names) -> dict:
        """exp(coefficient): multiplicative change in odds per +1 std of a feature."""
        with torch.no_grad():
            return {name: float(torch.exp(w))
                    for name, w in zip(feature_names, self.w)}
