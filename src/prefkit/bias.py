"""Bias checks: length bias, position (slot) bias and rater-level outliers."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import binomtest

from .schema import Choice, PreferenceSet
from .stats import logistic_regression, proportion

# Buckets of log2(length A / length B); the outer ones are open-ended.
LENGTH_BUCKETS = (-np.inf, -1.0, -0.5, -0.15, 0.15, 0.5, 1.0, np.inf)


def _decisive(pset: PreferenceSet) -> list[tuple[Any, bool]]:
    """(judgment, A won) for every judgment that is not a tie."""
    return [(j, j.choice is Choice.A) for j in pset.judgments if j.choice is not Choice.TIE]


def length_bias(pset: PreferenceSet) -> dict[str, Any]:
    """How strongly the choice follows response length (characters).

    Reports the share of decisive judgments won by the longer response and a logistic
    regression of "A wins" on log2(len A / len B) with an intercept. The slope is the change in
    log-odds of winning per doubling of relative length. Pairs where one response is empty are
    skipped.
    """
    x, y = [], []
    longer_wins = n_longer = 0
    for j, a_won in _decisive(pset):
        item = pset.items[j.item_id]
        la, lb = len(item.response_a), len(item.response_b)
        if la == 0 or lb == 0:
            continue
        x.append(np.log2(la / lb))
        y.append(a_won)
        if la != lb:
            n_longer += 1
            longer_wins += (la > lb) == a_won
    if not x:
        return {"judgments": 0}
    xs, ys = np.array(x), np.array(y, dtype=float)
    fit = logistic_regression(np.column_stack([np.ones_like(xs), xs]), ys)
    buckets = []
    edges = np.array(LENGTH_BUCKETS)
    which = np.digitize(xs, edges[1:-1])
    for b in range(len(edges) - 1):
        mask = which == b
        if mask.sum() == 0:
            continue
        p = proportion(int(ys[mask].sum()), int(mask.sum()))
        buckets.append(
            {
                "log2_ratio": [float(edges[b]), float(edges[b + 1])],
                "a_wins": p.as_dict(),
                "median_log2_ratio": round(float(np.median(xs[mask])), 3),
            }
        )
    return {
        "judgments": len(xs),
        "longer_wins": proportion(longer_wins, n_longer).as_dict(),
        "logit_slope_per_doubling": round(float(fit.coef[1]), 4),
        "slope_se": round(float(fit.se[1]), 4),
        "slope_p_value": float(f"{fit.p_value[1]:.3g}"),
        "odds_ratio_per_doubling": round(float(np.exp(fit.coef[1])), 4),
        "intercept": round(float(fit.coef[0]), 4),
        "buckets": buckets,
    }


def position_bias(pset: PreferenceSet) -> dict[str, Any]:
    """Share of decisive judgments won by the response shown first (when the order is known)."""
    known = [(j, a_won) for j, a_won in _decisive(pset) if j.shown_first is not None]
    first_wins = sum((j.shown_first is Choice.A) == a_won for j, a_won in known)
    shown_a_first = sum(j.shown_first is Choice.A for j, _ in known)
    out: dict[str, Any] = {
        "judgments_with_known_order": len(known),
        "first_shown_wins": proportion(first_wins, len(known)).as_dict(),
        "share_where_a_was_first": round(shown_a_first / len(known), 4) if known else None,
    }
    ties = [j for j in pset.judgments if j.shown_first is not None]
    if ties:
        out["tie_rate"] = round(sum(j.choice is Choice.TIE for j in ties) / len(ties), 4)
    return out


@dataclass(frozen=True)
class RaterStats:
    rater_id: str
    judgments: int
    tie_rate: float
    agreement_with_others: float | None  # share matching the majority of the other raters
    agreement_items: int
    first_shown_rate: float | None
    longer_rate: float | None
    flags: tuple[str, ...]


def rater_outliers(
    pset: PreferenceSet, *, min_judgments: int = 20, alpha: float = 0.05
) -> list[RaterStats]:
    """Per-rater statistics with flags for raters that differ from the pool.

    Three one-rater-versus-rest binomial tests, Bonferroni-corrected over raters:
    ``low_agreement`` (matches the other raters' majority less often than raters do overall),
    ``position`` (picks the first-shown response more often than chance) and ``length`` (picks
    the longer response more often than the pool does). Raters with fewer than
    ``min_judgments`` judgments are reported but never flagged.
    """
    if not pset.has_rater_ids:
        return []
    by_item = pset.by_item()
    per_rater: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for item_id, js in by_item.items():
        item = pset.items[item_id]
        for j in js:
            stats = per_rater[j.rater_id]  # type: ignore[index]
            stats["tie"].append(j.choice is Choice.TIE)
            others = Counter(o.choice for o in js if o is not j)
            if others:
                top = others.most_common()
                if len(top) == 1 or top[0][1] > top[1][1]:
                    stats["agree"].append(j.choice is top[0][0])
            if j.choice is Choice.TIE:
                continue
            if j.shown_first is not None:
                stats["first"].append(j.choice is j.shown_first)
            la, lb = len(item.response_a), len(item.response_b)
            if la != lb:
                stats["longer"].append((j.choice is Choice.A) == (la > lb))

    def pooled(key: str) -> float:
        values = [v for s in per_rater.values() for v in s[key]]
        return float(np.mean(values)) if values else 0.5

    base_agree, base_longer = pooled("agree"), pooled("longer")
    eligible = [r for r, s in per_rater.items() if len(s["tie"]) >= min_judgments]
    threshold = alpha / max(len(eligible), 1)
    result = []
    for rater in sorted(per_rater):
        s = per_rater[rater]
        flags: list[str] = []
        if rater in eligible:
            if _p_value(s["agree"], base_agree, "less") < threshold:
                flags.append("low_agreement")
            if _p_value(s["first"], 0.5, "greater") < threshold:
                flags.append("position")
            if _p_value(s["longer"], base_longer, "greater") < threshold:
                flags.append("length")
        result.append(
            RaterStats(
                rater_id=rater,
                judgments=len(s["tie"]),
                tie_rate=round(float(np.mean(s["tie"])), 4),
                agreement_with_others=_mean(s["agree"]),
                agreement_items=len(s["agree"]),
                first_shown_rate=_mean(s["first"]),
                longer_rate=_mean(s["longer"]),
                flags=tuple(flags),
            )
        )
    return result


def _mean(values: list[bool]) -> float | None:
    return round(float(np.mean(values)), 4) if values else None


def _p_value(values: list[bool], base: float, alternative: str) -> float:
    if not values:
        return 1.0
    return float(binomtest(sum(values), len(values), base, alternative=alternative).pvalue)


def rater_summary(stats: list[RaterStats]) -> dict[str, Any]:
    flagged = [s for s in stats if s.flags]
    return {
        "raters": len(stats),
        "flagged": len(flagged),
        "flag_counts": dict(Counter(f for s in flagged for f in s.flags)),
        "flagged_raters": [asdict(s) for s in flagged],
    }
