"""Small statistical helpers: proportions with intervals, logistic regression, entropy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.special import expit


@dataclass(frozen=True)
class Proportion:
    """``k`` successes out of ``n`` with a Wilson 95 % interval and a two-sided binomial test."""

    k: int
    n: int
    rate: float
    ci_low: float
    ci_high: float
    p_value: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "k": self.k,
            "n": self.n,
            "rate": round(self.rate, 4),
            "ci95": [round(self.ci_low, 4), round(self.ci_high, 4)],
            "p_value_vs_half": float(f"{self.p_value:.3g}"),
        }


def proportion(k: int, n: int, null: float = 0.5) -> Proportion:
    if n == 0:
        return Proportion(0, 0, float("nan"), float("nan"), float("nan"), float("nan"))
    test = stats.binomtest(int(k), int(n), p=null)
    ci = test.proportion_ci(confidence_level=0.95, method="wilson")
    return Proportion(int(k), int(n), k / n, float(ci.low), float(ci.high), float(test.pvalue))


@dataclass(frozen=True)
class LogisticFit:
    """Coefficients of a logistic regression with Wald standard errors."""

    coef: np.ndarray
    se: np.ndarray
    z: np.ndarray
    p_value: np.ndarray
    n: int
    n_iter: int


def logistic_regression(
    x: np.ndarray, y: np.ndarray, *, max_iter: int = 50, tol: float = 1e-10
) -> LogisticFit:
    """Maximum-likelihood logistic regression by iteratively reweighted least squares.

    ``x`` is the design matrix (add a column of ones for an intercept), ``y`` holds 0/1 labels.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 2 or len(x) != len(y):
        raise ValueError("x must be 2-D with one row per label")
    beta = np.zeros(x.shape[1])
    n_iter = 0
    while n_iter < max_iter:
        n_iter += 1
        p = expit(x @ beta)
        w = np.clip(p * (1 - p), 1e-12, None)
        step = np.linalg.solve(x.T @ (x * w[:, None]), x.T @ (y - p))
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    p = expit(x @ beta)
    w = np.clip(p * (1 - p), 1e-12, None)
    cov = np.linalg.inv(x.T @ (x * w[:, None]))
    se = np.sqrt(np.diag(cov))
    z = beta / se
    p_value = 2 * stats.norm.sf(np.abs(z))
    return LogisticFit(coef=beta, se=se, z=z, p_value=p_value, n=len(y), n_iter=n_iter)


def entropy_bits(counts: np.ndarray) -> np.ndarray:
    """Shannon entropy (bits) of each row of a count matrix."""
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    p = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    logp = np.log2(p, out=np.zeros_like(p), where=p > 0)
    return -(p * logp).sum(axis=1)


def rank_correlations(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    return {
        "spearman": round(float(stats.spearmanr(a, b).statistic), 4),
        "kendall_tau": round(float(stats.kendalltau(a, b).statistic), 4),
    }
