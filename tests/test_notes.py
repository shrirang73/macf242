"""Checks of the autocallable-note pricer (heston/notes.py).

Common test case: t = 21, 42, 63 trading days (/252, also used for discounting), r = 6%,
F_i = S0*exp(0.05*t_i), barrier 90%, fee 0. Prototype targets were supplied with the task;
they are reproduced here independently, never tuned to.
"""
import numpy as np
import pandas as pd
import pytest

from heston import notes as nt
from heston.calib import call_vec, model_iv
from heston.data import black_iv
from heston.pricer import HestonParams

T = np.array([21, 42, 63]) / 252
NOTE = nt.Note(S0=100.0, F=tuple(100.0 * np.exp(0.05 * T)), n=(21, 42, 63), tc=tuple(T))
R = 0.06
CASE1 = HestonParams(v0=0.03, kappa=3.0, theta=0.03, xi=0.6, rho=-0.6)
CASE2 = HestonParams(v0=0.0233, kappa=15.0, theta=0.0258, xi=1.338, rho=-0.398)
PAIRS = 200_000


@pytest.fixture(scope="module")
def paths():
    """QE paths for the two prototype Heston cases (simulated once for several tests)."""
    return {name: nt.simulate_qe(p, NOTE.n, PAIRS, nt.SEED)[0]
            for name, p in (("case1", CASE1), ("case2", CASE2))}


def heston_result(M, fee=0.0):
    return nt.coupon_from_parts(nt.path_parts(NOTE, M), NOTE.discount(R), fee)


def comparators(p):
    w = nt.comparator_variances(NOTE, nt.heston_vols(NOTE, p))
    return {k: nt.lognormal_note(NOTE, v, R)["m"] for k, v in w.items()}


# --- lognormal quadrature ----------------------------------------------------------------
@pytest.mark.parametrize("vol, target", [(0.15, 1.647856), (0.20, 2.590283)])
def test_flat_vol_coupon_matches_prototype(vol, target):
    assert nt.lognormal_note(NOTE, vol ** 2 * T, R)["m"] == pytest.approx(target, abs=1e-6)


def test_quadrature_agrees_with_independent_lognormal_simulation():
    # piecewise forward variance (comparator 2 shape): exact lognormal steps, antithetic pairs
    w = np.array([0.17, 0.165, 0.16]) ** 2 * T
    rng = np.random.default_rng(7)
    z = rng.standard_normal((3, 400_000))
    z = np.concatenate([z, -z], axis=1)
    dw = np.diff(np.r_[0.0, w])
    X = np.cumsum(-0.5 * dw[:, None] + np.sqrt(dw)[:, None] * z, axis=0)
    mc = nt.coupon_from_parts(nt.path_parts(NOTE, np.exp(X)), NOTE.discount(R))
    quad = nt.lognormal_note(NOTE, w, R)["m"]
    assert abs(mc["m"] - quad) < 4 * mc["se"]


# --- Heston simulation --------------------------------------------------------------------
@pytest.mark.parametrize("case, target, se_target", [("case1", 2.149, 0.004), ("case2", 1.746, 0.003)])
def test_heston_coupon_matches_prototype_within_sampling_error(paths, case, target, se_target):
    res = heston_result(paths[case])
    assert abs(res["m"] - target) < 3 * np.hypot(res["se"], se_target)


@pytest.mark.parametrize("p, c2, c3", [(CASE1, 1.941, 1.912), (CASE2, 1.595, 1.629)])
def test_comparators_match_prototype(p, c2, c3):
    got = comparators(p)
    assert got["c2"] == pytest.approx(c2, abs=6e-4)      # prototype printed 3 decimals
    assert got["c3"] == pytest.approx(c3, abs=6e-4)


@pytest.mark.parametrize("case", ["case1", "case2"])
def test_simulated_forward_is_a_martingale(paths, case):
    bias, se = nt.martingale_check(paths[case])
    assert np.all(np.abs(bias) < 4 * se)


@pytest.mark.parametrize("case, p", [("case1", CASE1), ("case2", CASE2)])
def test_simulated_otm_options_match_fourier_prices(paths, case, p):
    M3 = paths[case][2]                                  # forward 1 at t3
    h = len(M3) // 2
    for k in (0.90, 0.95, 1.00, 1.05, 1.10):
        pay = np.maximum(M3 - k, 0.0) if k >= 1 else np.maximum(k - M3, 0.0)
        mc_put_or_call = 0.5 * (pay[:h] + pay[h:]).mean()
        call = mc_put_or_call if k >= 1 else mc_put_or_call + 1.0 - k   # parity on the forward
        iv_mc = black_iv(call, 1.0, k, T[2])
        iv_ref = model_iv(1.0, np.array([k]), np.array([T[2]]), p)[0]
        assert abs(iv_mc - iv_ref) < 1e-3                # 0.1 vol point


def test_tiny_vol_of_vol_gives_the_flat_15pct_answer():
    p = HestonParams(v0=0.0225, kappa=3.0, theta=0.0225, xi=0.01, rho=-0.6)
    res = nt.heston_note(NOTE, p, R, n_pairs=PAIRS)
    assert abs(res["m"] - 1.647856) < 4 * res["se"]


def test_note_without_autocall_or_coupon_equals_closed_form(paths):
    closed = nt.heston_no_autocall(NOTE, CASE1, R)
    assert closed == pytest.approx(96.9199, abs=5e-5)    # prototype value
    S3 = NOTE.F[2] * paths["case1"][2] / NOTE.S0
    pay = 100.0 * NOTE.discount(R)[2] * np.where(S3 >= 0.9, 1.0, S3)
    h = len(pay) // 2
    pairs = 0.5 * (pay[:h] + pay[h:])
    assert abs(pairs.mean() - closed) < 4 * pairs.std(ddof=1) / np.sqrt(h)


def test_full_truncation_euler_agrees_with_qe(paths):
    qe = heston_result(paths["case1"])
    eu = nt.heston_note(NOTE, CASE1, R, n_pairs=100_000, seed=11, scheme="euler", sub=8)
    assert abs(qe["m"] - eu["m"]) < 4 * np.hypot(qe["se"], eu["se"])


def test_repricing_at_the_fair_coupon_returns_par(paths):
    for fee in (0.0, 0.0025):
        res = heston_result(paths["case1"], fee)
        parts = nt.path_parts(NOTE, paths["case1"])
        value = nt.pair_values(parts, NOTE.discount(R), res["m"]).mean()
        assert value == pytest.approx(100.0 * (1 - fee), abs=1e-9)
        q = nt.lognormal_note(NOTE, 0.15 ** 2 * T, R, fee)
        assert nt.note_value(q["A0"], q["A1"], q["m"]) == pytest.approx(100.0 * (1 - fee), abs=1e-9)


# --- direction of the skew effect ---------------------------------------------------------
def test_skew_raises_the_coupon_and_flat_vols_err_in_opposite_directions(paths):
    res = heston_result(paths["case1"])
    c = comparators(CASE1)
    assert res["m"] - c["c2"] > 10 * res["se"]           # short down-and-in put: skew adds value
    assert c["c3"] < res["m"] < c["c4"]                  # flat ATM too low, flat 90% too high


# --- closed-form last period (delta near the barrier) ------------------------------------
def test_last_period_delta_is_the_derivative_of_the_value():
    x = np.linspace(0.8, 1.1, 61)
    for tau in (1 / 252, 15 / 252):
        h = 1e-6
        num = (nt.last_period_value(x + h, tau, 0.2, 2.0) - nt.last_period_value(x - h, tau, 0.2, 2.0)) / (2 * h)
        assert np.allclose(nt.last_period_delta(x, tau, 0.2, 2.0), num, rtol=1e-5, atol=1e-4)


# --- issue dates ----------------------------------------------------------------------------
def test_issue_dates_are_unique_and_valid():
    from heston.run_notes import issue_dates
    d = issue_dates()
    assert d["date"].is_unique and d["date"].is_monotonic_increasing
    assert 180 <= len(d) <= 200
    assert (d["n1"] >= 10).all() and (d["n1"] < d["n2"]).all() and (d["n2"] < d["n3"]).all()
    assert (d["t1"] > d["date"]).all() and (d[["F1", "F2", "F3"]] > 0).all().all()
