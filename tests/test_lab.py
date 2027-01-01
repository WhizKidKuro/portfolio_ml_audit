import sys
from pathlib import Path

import cvxpy as cp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import lab


@pytest.fixture(scope="module")
def data():
    close, value, mem, rf, bench = lab.load()
    mem = mem[mem.date < "2017-01-01"]
    close, value = close[:"2016-12-31"], value[:"2016-12-31"]
    return close, value, mem, lab.build_panel(close, value, mem)


def test_future_prices_do_not_change_features(data):
    close, value, mem, panel = data
    cut = panel[5]["signal"]
    spoiled = close.copy()
    spoiled.loc[spoiled.index > cut] *= 7.0
    again = lab.build_panel(spoiled, value, mem)
    for key in ("x", "mom", "vol", "cov_lw"):
        np.testing.assert_allclose(again[5][key], panel[5][key])


def test_training_labels_end_before_signal(data):
    panel = data[3]
    used = lab.train_months(panel, 12)
    assert used and max(used) == 10  # month 11's holding period ends after month 12's signal
    assert all(panel[j]["end"] <= panel[12]["signal"] for j in used)


@pytest.mark.parametrize("kappa", [0.0, 0.0025])
def test_solver_matches_cvxpy(data, kappa):
    m = data[3][14]
    C, n = m["cov_lw"], m["idx"].size
    rng = np.random.default_rng(1)
    mu = 0.01 + 0.004 * rng.standard_normal(n)
    w0 = np.full(n, 1 / n)
    ours = lab.solve(np.ascontiguousarray(C), mu, lab.GAMMA, kappa, w0, 0.10, w0, np.linalg.eigvalsh(C)[-1])
    w = cp.Variable(n)
    obj = lab.GAMMA / 2 * cp.quad_form(w, cp.psd_wrap(C)) - mu @ w + kappa * cp.norm1(w - w0)
    cp.Problem(cp.Minimize(obj), [cp.sum(w) == 1, w >= 0, w <= 0.10]).solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    value = lambda v: lab.GAMMA / 2 * v @ C @ v - mu @ v + kappa * np.abs(v - w0).sum()
    assert abs(ours.sum() - 1) < 1e-8 and ours.min() >= 0 and ours.max() <= 0.10 + 1e-9
    assert value(ours) - value(w.value) < 1e-6


def test_placebo_is_a_persistent_permutation(data):
    panel = data[3]
    test = list(range(12, 20))
    for sector in (False, True):
        pairs = lab.pairings(panel, test, seed=3, within_sector=sector)
        for k, p in zip(test, pairs):
            assert sorted(p) == list(range(panel[k]["idx"].size))
            if sector:
                assert (panel[k]["sector"][p] == panel[k]["sector"]).all()
    a, b = lab.pairings(panel, test, seed=3)[:2]
    ia, ib = panel[12]["idx"], panel[13]["idx"]
    before = {ia[i]: ia[j] for i, j in enumerate(a)}
    kept = [(ib[i], ib[j]) for i, j in enumerate(b) if before.get(ib[i]) in ib]
    assert kept and all(before[r] == d for r, d in kept)


def test_costs_and_p_value():
    gross, traded, rf = np.full(24, 0.01), np.full(24, 0.5), np.zeros(24)
    gross[::2] = 0.02
    cheap, dear = lab.metrics(gross, traded, rf, 0.0), lab.metrics(gross, traded, rf, 0.01)
    assert dear["ann_return"] < cheap["ann_return"]
    assert dear["cost_drag_annual"] == pytest.approx(0.06)
    assert lab.p_value(1.0, np.array([0.0, 0.0, 2.0])) == 0.5
