"""bakeoff.bootstrap: stratified, paired, reproducible."""

import math

import numpy as np
import pytest

from bakeoff.bootstrap import Bootstrap, Estimate

DOMAINS = ["a"] * 30 + ["b"] * 10


@pytest.fixture
def bs():
    return Bootstrap(DOMAINS, replicates=400)


def test_point_estimates_are_ratios_of_sums(bs):
    num = list(range(1, 41))
    den = [2.0] * 40
    r = bs.ratio(num, den)
    a, b = sum(range(1, 31)), sum(range(31, 41))
    assert r.domains["a"].value == pytest.approx(a / 60)
    assert r.domains["b"].value == pytest.approx(b / 20)
    assert r.micro.value == pytest.approx((a + b) / 80)
    assert r.macro.value == pytest.approx((a / 60 + b / 20) / 2)
    for e in (r.micro, r.macro, *r.domains.values()):
        assert e.lo <= e.value <= e.hi


def test_constant_ratio_has_no_spread(bs):
    x = np.arange(1, 41, dtype=float)
    r = bs.ratio(3 * x, x)
    assert (r.micro.lo, r.micro.hi) == pytest.approx((3, 3))


def test_paired_difference_is_tight_where_unpaired_is_not(bs):
    rng = np.random.default_rng(0)
    lengths = rng.integers(100, 10_000, size=40).astype(float)  # very different documents
    a, b = 1.30 * lengths, 1.31 * lengths  # b always needs 0.77% more tokens
    words = lengths
    assert bs.ratio(a, words).macro.hi - bs.ratio(a, words).macro.lo == pytest.approx(0, abs=1e-12)
    d = bs.paired(b, a).macro
    assert d.value == pytest.approx(1.31 / 1.30 - 1)
    assert d.hi - d.lo < 1e-12
    noisy = a * rng.uniform(0.9, 1.1, size=40)
    assert bs.ratio(noisy, words).macro.hi - bs.ratio(noisy, words).macro.lo > 0.01


def test_strata_keep_their_sizes(bs):
    for d, w in bs._weights.items():
        assert (w.sum(axis=1) == len(bs._index[d])).all()


def test_same_seed_same_intervals():
    x = np.random.default_rng(1).uniform(1, 2, size=40)
    one = Bootstrap(DOMAINS, replicates=200).ratio(x, np.ones(40))
    two = Bootstrap(DOMAINS, replicates=200).ratio(x, np.ones(40))
    other = Bootstrap(DOMAINS, replicates=200, seed=7).ratio(x, np.ones(40))
    assert one == two
    assert one.micro != other.micro


def test_share_and_map(bs):
    s = bs.share([True] * 36 + [False] * 4)
    assert s.micro.value == pytest.approx(0.9)
    assert s.domains["a"].value == 1.0 and s.domains["b"].value == pytest.approx(0.6)
    e = Estimate(0.2, 0.1, 0.3).map(lambda r: 1 - r)
    assert (e.value, e.lo, e.hi) == pytest.approx((0.8, 0.7, 0.9))


def test_zero_denominator_is_nan_not_an_error():
    bs = Bootstrap(["a", "a", "b"], replicates=50)
    r = bs.ratio([1, 1, 1], [1, 1, 0])
    assert math.isnan(r.domains["b"].value) and r.domains["a"].value == 1.0


def test_wrong_length_is_refused(bs):
    with pytest.raises(ValueError, match="40 per-document values"):
        bs.ratio([1, 2, 3], [1, 2, 3])
