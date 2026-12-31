"""95% intervals for ratios of sums by a paired, stratified bootstrap over documents.

The resampling unit is the document. Every replicate draws, within each domain, as many documents
as the domain has, with replacement. Domain sizes therefore stay fixed, and both averages get an
interval: the micro average (all documents pooled: a ratio of corpus totals) and the macro average
(the mean of the per-domain ratios, every domain weighted equally).

The replicates are drawn once, from a fixed seed, and shared by every tokenizer. A comparison of two
tokenizers is then computed on the same resampled documents (paired), so the interval of a
difference reflects how consistently one beats the other across documents, not the spread of
document lengths. Intervals are percentile intervals; they carry through monotone transforms
(1 - r for a reduction, r - 1 for a penalty) unchanged, which is how Estimate.map works.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

SEED = 20260101
REPLICATES = 1000
LEVEL = 0.95


@dataclass(frozen=True)
class Estimate:
    value: float
    lo: float
    hi: float

    def map(self, f: Callable[[float], float]) -> Estimate:
        """f applied to the estimate and its interval; f must be monotone (increasing or decreasing)."""
        a, b = f(self.lo), f(self.hi)
        return Estimate(f(self.value), min(a, b), max(a, b))

    def as_list(self, digits: int = 6) -> list[float | None]:
        return [None if np.isnan(x) else round(float(x), digits) for x in (self.value, self.lo, self.hi)]


@dataclass(frozen=True)
class Ratio:
    micro: Estimate
    macro: Estimate
    domains: dict[str, Estimate]

    def map(self, f: Callable[[float], float]) -> Ratio:
        return Ratio(self.micro.map(f), self.macro.map(f), {d: e.map(f) for d, e in self.domains.items()})


class Sums:
    """A per-document quantity summed over each domain: on the data, and on every replicate."""

    def __init__(self, point: dict[str, float], replicates: dict[str, np.ndarray]):
        self.point = point
        self.replicates = replicates


class Bootstrap:
    def __init__(self, domains: Sequence[str], replicates: int = REPLICATES, seed: int = SEED):
        """`domains` gives each document's domain, in document order."""
        dom = np.asarray(list(domains))
        self.domains = sorted(set(dom.tolist()))
        self.n = len(dom)
        self.replicates = replicates
        self.seed = seed
        rng = np.random.default_rng(seed)
        self._index = {d: np.flatnonzero(dom == d) for d in self.domains}
        self._weights = {}
        for d in self.domains:  # sorted domains: the draws depend only on the seed and the domain sizes
            n = len(self._index[d])
            self._weights[d] = rng.multinomial(n, np.full(n, 1.0 / n), size=replicates).astype(np.float64)

    def sums(self, values: Sequence[float] | Sums) -> Sums:
        if isinstance(values, Sums):
            return values
        x = np.asarray(values, dtype=np.float64)
        if x.shape != (self.n,):
            raise ValueError(f"expected {self.n} per-document values, got {x.shape}")
        point = {d: float(x[i].sum()) for d, i in self._index.items()}
        reps = {d: self._weights[d] @ x[i] for d, i in self._index.items()}
        return Sums(point, reps)

    def ratio(self, num: Sequence[float] | Sums, den: Sequence[float] | Sums) -> Ratio:
        """sum(num) / sum(den): per domain, pooled (micro) and averaged over domains (macro)."""
        a, b = self.sums(num), self.sums(den)
        per_point = {d: _div(a.point[d], b.point[d]) for d in self.domains}
        per_reps = {d: _div(a.replicates[d], b.replicates[d]) for d in self.domains}
        micro_point = _div(sum(a.point.values()), sum(b.point.values()))
        micro_reps = _div(sum(a.replicates.values()), sum(b.replicates.values()))
        macro_point = _nanmean(np.array(list(per_point.values())))
        macro_reps = _nanmean(np.stack(list(per_reps.values())), axis=0)
        return Ratio(
            micro=_estimate(micro_point, micro_reps),
            macro=_estimate(macro_point, macro_reps),
            domains={d: _estimate(per_point[d], per_reps[d]) for d in self.domains},
        )

    def paired(self, a: Sequence[float] | Sums, b: Sequence[float] | Sums) -> Ratio:
        """a / b - 1 on the same documents: how many more tokens a needs than b (negative: fewer)."""
        return self.ratio(a, b).map(lambda r: r - 1.0)

    def share(self, flags: Sequence[bool]) -> Ratio:
        """The share of documents with the flag set."""
        return self.ratio([float(f) for f in flags], np.ones(self.n))


def _div(a, b):
    """a / b, NaN where b is 0: a domain with nothing to divide by drops out of the macro average."""
    if not np.ndim(a):
        return a / b if b else float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, np.divide(a, b), np.nan)


def _nanmean(x: np.ndarray, axis: int | None = None):
    """Mean ignoring NaN; NaN (not a warning) where everything is NaN."""
    ok = ~np.isnan(x)
    n = ok.sum(axis=axis)
    total = np.where(ok, x, 0.0).sum(axis=axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(n > 0, total / np.maximum(n, 1), np.nan)
    return float(out) if axis is None else out


def _estimate(point: float, reps: np.ndarray) -> Estimate:
    tail = (1.0 - LEVEL) / 2 * 100
    reps = reps[~np.isnan(reps)]
    if not reps.size:
        return Estimate(float(point), float("nan"), float("nan"))
    lo, hi = np.percentile(reps, [tail, 100 - tail])
    return Estimate(float(point), float(lo), float(hi))
