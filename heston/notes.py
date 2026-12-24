"""Fair coupon of a three-month NIFTY autocallable note: Heston against no-skew lognormal models.

The note (notional 100, S0 = NIFTY close on the issue date)
-----------------------------------------------------------
* Observation dates t1 < t2 < t3: the next three monthly expiries after the issue date.
* Autocall: at the first ti with S(ti) >= S0 the investor receives 100 + i*m and the note ends.
* Never called: at t3 the investor receives 100 if S(t3) >= 90% of S0, else 100*S(t3)/S0.
  The 90% barrier is observed at t3 only. m is the monthly coupon in points; 12*m a year.
The investor is short a down-and-in put (the loss below 90%), which is why the downside
skew should raise the fair coupon.

Fair coupon without root-finding
--------------------------------
Per unit of notional, A0 = PV of all principal payments and A1 = PV of the coupon count i
paid when called. The note is worth A0 + (m/100)*A1, so the coupon that makes it worth
1 - fee is
    m = 100*(1 - fee - A0)/A1.
A0 and A1 come from the same paths; the standard error of m is the delta-method error
of this ratio.

Conventions
-----------
* S(ti) = F_i*M(ti): F_i is the close of the future expiring at ti, on the issue date, and
  M is a driftless martingale with M(0) = 1. No dividend or carry assumption is needed.
* Variance time = trading days/252 (as in the calibration); discounting = calendar
  days/365 with continuous compounding.

Models
------
1. Heston with the day's calibrated parameters, simulated with Andersen's (2008) QE scheme:
   daily steps, martingale correction, antithetic pairs, fixed seed. Full-truncation Euler
   (Lord et al. 2010) is kept as an independent check.
2. Lognormal matched to Heston's implied vol at strike S0 at each observation date
   (piecewise forward variance): Heston's term structure, no skew.
3. Lognormal at the single t3 implied vol at strike S0.
4. Lognormal at the single t3 implied vol at strike 90% of S0.
Models 2-4 are priced by nested Gauss-Legendre quadrature with a closed-form last period.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr, ndtri

from .calib import DEFAULT, LOWER, UPPER, call_vec, model_iv, vega_black
from .data import black_call
from .pricer import HestonParams

YEAR = 252                 # trading days a year (variance time)
BARRIER = 0.9              # capital-protection barrier, fraction of S0, observed at t3 only
PSI_C = 1.5                # Andersen's switch between the quadratic and exponential schemes
SEED = 20261224            # fixed seed: every note is priced with the same random numbers
N_PAIRS = 200_000          # antithetic pairs per note in the study


# ---------------------------------------------------------------------------------------
# The note
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Note:
    """One issue of the note.

    S0       NIFTY close on the issue date (the autocall level and the barrier base)
    F        forwards F_1..F_3: closes of the futures expiring at t1..t3, on the issue date
    n        trading days from the issue date to t1..t3 (simulation steps; T = n/252)
    tc       calendar time to t1..t3 in years (calendar days/365), for discounting
    """
    S0: float
    F: tuple
    n: tuple
    tc: tuple
    barrier: float = BARRIER

    @property
    def T(self) -> np.ndarray:
        """Variance time to each observation date, trading days/252."""
        return np.asarray(self.n, float) / YEAR

    def discount(self, r: float) -> np.ndarray:
        """Discount factors to t1..t3 at the continuously compounded rate r."""
        return np.exp(-r * np.asarray(self.tc, float))

    def bumped(self, spot_factor: float) -> "Note":
        """The same note after an instant spot move: forwards scale, S0 and barrier stay."""
        return Note(self.S0, tuple(f * spot_factor for f in self.F), self.n, self.tc, self.barrier)


def fair_coupon(A0, A1, fee=0.0):
    """Monthly coupon (points per 100) that makes the note worth 1 - fee per unit notional."""
    return 100.0 * (1.0 - fee - A0) / A1


def note_value(A0, A1, m):
    """Note value per 100 notional at monthly coupon m."""
    return 100.0 * (A0 + m / 100.0 * A1)


# ---------------------------------------------------------------------------------------
# Payoff on simulated paths
# ---------------------------------------------------------------------------------------
def path_parts(note: Note, M: np.ndarray) -> dict:
    """Per-path payoff pieces from the martingale values M (shape 3 x paths) at t1..t3.

    Returns float arrays: call1, call2, call3 (1 if called at that date), principal
    (principal paid at t3 when never called: 1, or S3/S0 below the barrier; else 0) and
    loss (1 if never called and S3 < barrier*S0)."""
    x = np.asarray(note.F, float)[:, None] * M / note.S0          # S(ti)/S0
    up = x >= 1.0
    call1 = up[0]
    call2 = ~up[0] & up[1]
    call3 = ~up[0] & ~up[1] & up[2]
    alive = ~(up[0] | up[1] | up[2])                             # never called
    above = x[2] >= note.barrier
    principal = np.where(alive, np.where(above, 1.0, x[2]), 0.0)
    loss = alive & ~above
    f = lambda a: a.astype(float)
    return dict(call1=f(call1), call2=f(call2), call3=f(call3), principal=principal, loss=f(loss))


def coupon_from_parts(parts: dict, D, fee=0.0) -> dict:
    """Fair coupon, its standard error, A0, A1 and probabilities from path pieces.

    Paths come in antithetic pairs (path j and path j + n/2); a pair's average is one
    independent observation. SE of m = 100(c - X)/Y by the delta method:
    dm = -(100/Y)(dX + (m/100)dY), so SE = 100*sd(X_j + (m/100)Y_j)/(sqrt(n)*Y)."""
    D1, D2, D3 = D
    a0 = D1 * parts["call1"] + D2 * parts["call2"] + D3 * (parts["call3"] + parts["principal"])
    a1 = D1 * parts["call1"] + 2 * D2 * parts["call2"] + 3 * D3 * parts["call3"]
    h = len(a0) // 2
    x, y = 0.5 * (a0[:h] + a0[h:]), 0.5 * (a1[:h] + a1[h:])
    A0, A1 = x.mean(), y.mean()
    m = fair_coupon(A0, A1, fee)
    se = 100.0 * (x + m / 100.0 * y).std(ddof=1) / np.sqrt(h) / A1
    probs = {k: parts[k].mean() for k in ("call1", "call2", "call3", "loss")}
    return dict(m=m, se=se, A0=A0, A1=A1, **{f"p_{k}": v for k, v in probs.items()})


def pair_values(parts: dict, D, m) -> np.ndarray:
    """Note value per 100 on each antithetic pair at coupon m (for bump-and-reprice risk)."""
    D1, D2, D3 = D
    v = 100.0 * (D1 * parts["call1"] * (1 + m / 100) + D2 * parts["call2"] * (1 + 2 * m / 100)
                 + D3 * parts["call3"] * (1 + 3 * m / 100) + D3 * parts["principal"])
    h = len(v) // 2
    return 0.5 * (v[:h] + v[h:])


# ---------------------------------------------------------------------------------------
# Heston simulation
# ---------------------------------------------------------------------------------------
def simulate_qe(p: HestonParams, n_obs, n_pairs=N_PAIRS, seed=SEED, dt=1.0 / YEAR, martingale=True):
    """Driftless Heston martingale M (M(0) = 1) recorded after n_obs[i] daily steps.

    Variance: Andersen's (2008) QE scheme. One uniform u per step drives it: in the
    quadratic branch V' = a(b + Z_V)^2 with Z_V = N^{-1}(u); in the exponential branch V' = 0
    with probability p, else an exponential tail by inversion of u.
    Log-price: ln M' = ln M + K0* + K1 V + K2 V' + sqrt(K3 V + K4 V') Z with the central
    weights gamma1 = gamma2 = 1/2 and Andersen's martingale correction K0*, chosen so that
    E[M' | M, V] = M exactly; where the correction does not exist (rare: needs A >= 1/(2a)
    or A >= beta) the uncorrected K0 = -rho*kappa*theta*dt/xi is used and counted.
    Antithetic pairs: path j uses (u, Z), path j + n_pairs uses (1 - u, -Z).
    martingale=False switches the correction off everywhere (diagnostics only).

    Returns (M of shape (len(n_obs), 2*n_pairs), number of uncorrected path-steps)."""
    rng = np.random.default_rng(seed)
    k, th, xi, rho = p.kappa, p.theta, p.xi, p.rho
    ek = np.exp(-k * dt)
    s2_v = xi ** 2 * ek * (1 - ek) / k               # conditional variance = s2_v*V + s2_c
    s2_c = th * xi ** 2 * (1 - ek) ** 2 / (2 * k)
    K1 = 0.5 * dt * (k * rho / xi - 0.5) - rho / xi
    K2 = 0.5 * dt * (k * rho / xi - 0.5) + rho / xi
    K3 = K4 = 0.5 * dt * (1 - rho ** 2)
    A = K2 + 0.5 * K4
    K0_plain = -rho * k * th * dt / xi

    n_obs = list(n_obs)
    v = np.full(2 * n_pairs, float(p.v0))
    x = np.zeros(2 * n_pairs)                         # ln M
    out = np.empty((len(n_obs), 2 * n_pairs))
    uncorrected = 0
    tiny = np.finfo(float).eps
    for step in range(1, n_obs[-1] + 1):
        u = rng.random(n_pairs)
        z = rng.standard_normal(n_pairs)
        u = np.clip(np.concatenate([u, 1.0 - u]), tiny, 1.0 - tiny)
        z = np.concatenate([z, -z])

        m = th + (v - th) * ek                        # conditional mean of V'
        psi = (s2_v * v + s2_c) / (m * m)
        quad = psi <= PSI_C
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            # quadratic branch (psi <= 1.5); other entries get harmless dummy values
            inv = 2.0 / np.where(quad, psi, 1.0)
            b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(inv - 1.0)
            a = m / (1.0 + b2)
            v_quad = a * (np.sqrt(b2) + ndtri(u)) ** 2
            # exponential branch (psi > 1.5)
            pz = (psi - 1.0) / (psi + 1.0)            # probability mass at zero
            beta = (1.0 - pz) / m
            v_exp = np.where(u <= pz, 0.0, np.log((1.0 - pz) / (1.0 - u)) / beta)
            v_new = np.where(quad, v_quad, v_exp)
            # martingale correction: K0* = -ln E[exp(A V')] - (K1 + K3/2) V
            one_m = 1.0 - 2.0 * A * a
            ln_mgf = np.where(quad, A * b2 * a / one_m - 0.5 * np.log(one_m),
                              np.log(pz + beta * (1.0 - pz) / (beta - A)))
        ok = np.where(quad, one_m > 0, A < beta) & martingale
        K0 = np.where(ok, -ln_mgf - (K1 + 0.5 * K3) * v, K0_plain)
        uncorrected += int((~ok).sum()) if martingale else 0
        x += K0 + K1 * v + K2 * v_new + np.sqrt(np.maximum(K3 * v + K4 * v_new, 0.0)) * z
        v = v_new
        if step in n_obs:
            out[n_obs.index(step)] = np.exp(x)
    return out, uncorrected


def simulate_euler(p: HestonParams, n_obs, n_pairs=N_PAIRS, seed=SEED, sub=8):
    """Independent check: full-truncation Euler (Lord et al. 2010), `sub` steps a day.

    Log-Euler for M with drift -v+/2, so M is an exact martingale given the variance path;
    the variance is Euler with v+ = max(v, 0). Antithetic pairs (Z -> -Z)."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / YEAR / sub
    n_obs = list(n_obs)
    v = np.full(2 * n_pairs, float(p.v0))
    x = np.zeros(2 * n_pairs)
    out = np.empty((len(n_obs), 2 * n_pairs))
    c = np.sqrt(1.0 - p.rho ** 2)
    for step in range(1, n_obs[-1] * sub + 1):
        z1 = rng.standard_normal(n_pairs)
        z2 = rng.standard_normal(n_pairs)
        z1, z2 = np.concatenate([z1, -z1]), np.concatenate([z2, -z2])
        vp = np.maximum(v, 0.0)
        x += -0.5 * vp * dt + np.sqrt(vp * dt) * z1
        v += p.kappa * (p.theta - vp) * dt + p.xi * np.sqrt(vp * dt) * (p.rho * z1 + c * z2)
        if step % sub == 0 and step // sub in n_obs:
            out[n_obs.index(step // sub)] = np.exp(x)
    return out


def heston_note(note: Note, p: HestonParams, r: float, fee=0.0, n_pairs=N_PAIRS, seed=SEED,
                scheme="qe", sub=8) -> dict:
    """Fair coupon of one note under Heston by simulation (QE by default)."""
    if scheme == "qe":
        M, bad = simulate_qe(p, note.n, n_pairs, seed)
    else:
        M, bad = simulate_euler(p, note.n, n_pairs, seed, sub), 0
    res = coupon_from_parts(path_parts(note, M), note.discount(r), fee)
    res["uncorrected_steps"] = bad
    return res


def martingale_check(M: np.ndarray) -> tuple:
    """Mean of M(ti) - 1 and its standard error (pair averages), per observation date."""
    h = M.shape[1] // 2
    pairs = 0.5 * (M[:, :h] + M[:, h:])
    return pairs.mean(1) - 1.0, pairs.std(1, ddof=1) / np.sqrt(h)


# ---------------------------------------------------------------------------------------
# Lognormal (no-skew) comparators by nested Gauss-Legendre quadrature
# ---------------------------------------------------------------------------------------
_GL_X, _GL_W = np.polynomial.legendre.leggauss(96)
_SPAN = 9.0                # integrate each normal over mean +- 9 standard deviations


def _nodes(lo, hi):
    """Gauss-Legendre nodes and weights on [lo, hi]; lo, hi arrays, nodes on a new last axis."""
    lo, hi = np.asarray(lo, float)[..., None], np.asarray(hi, float)[..., None]
    half = 0.5 * (hi - lo)
    return 0.5 * (hi + lo) + half * _GL_X, half * _GL_W


def _pdf(x, mu, s):
    return np.exp(-0.5 * ((x - mu) / s) ** 2) / (s * np.sqrt(2.0 * np.pi))


def lognormal_probs(note: Note, w) -> dict:
    """Call, loss and principal terms when ln M is Gaussian with total variance w_i at ti.

    X_i = ln M(ti); X_1 ~ N(-w1/2, w1); X_i = X_{i-1} + N(-dw_i/2, dw_i) (independent
    increments, M a martingale). The note is called at i when X_i >= l_i = ln(S0/F_i).
      P1        = P(X1 >= l1)                                    closed form
      P2        = int_{x1 < l1} phi(x1) P(X2 >= l2 | x1)            1-D Gauss-Legendre
      P3, E, PL = int int_{x1 < l1, x2 < l2} phi phi (...)          nested 2-D Gauss-Legendre
    where the last period is closed form given x2:
      P(call at 3 | x2), P(l_B <= X3 < l3 | x2) (principal 1), and
      E[(F3/S0) e^{X3} 1{X3 < l_B} | x2] = (F3/S0) e^{x2} N((l_B - x2 - dw3/2)/sqrt(dw3)),
    with l_B = ln(barrier*S0/F3). E is the expected principal paid at t3 when never called.
    Returns P1, P2, P3, E, PL (loss probability) and the number of variance increments
    floored at zero (a non-increasing total variance)."""
    w = np.asarray(w, float)
    dw = np.diff(np.r_[0.0, w])
    floored = int((dw < 1e-12).sum())
    dw = np.maximum(dw, 1e-12)
    s1, s2, s3 = np.sqrt(dw)
    l1, l2, l3 = np.log(note.S0 / np.asarray(note.F, float))
    lB = np.log(note.barrier * note.S0 / note.F[2])

    mu1 = -0.5 * dw[0]
    P1 = ndtr((mu1 - l1) / s1)
    lo1, hi1 = mu1 - _SPAN * s1, min(l1, mu1 + _SPAN * s1)
    if hi1 <= lo1:                                   # never alive after t1 (numerically)
        return dict(P1=P1, P2=0.0, P3=0.0, E=0.0, PL=0.0, floored=floored)
    x1, g1 = _nodes(lo1, hi1)                         # (N,)
    f1 = g1 * _pdf(x1, mu1, s1)                       # quadrature weight x density
    mu2 = x1 - 0.5 * dw[1]
    P2 = float((f1 * ndtr((mu2 - l2) / s2)).sum())

    lo2 = mu2 - _SPAN * s2
    hi2 = np.minimum(l2, mu2 + _SPAN * s2)
    live = hi2 > lo2
    x2, g2 = _nodes(lo2, np.where(live, hi2, lo2))    # (N, N): inner grid depends on x1
    f2 = (f1 * live)[:, None] * g2 * _pdf(x2, mu2[:, None], s2)
    mu3 = x2 - 0.5 * dw[2]
    P3 = float((f2 * ndtr((mu3 - l3) / s3)).sum())
    keep = ndtr((l3 - mu3) / s3) - ndtr((lB - mu3) / s3)            # paid 100
    below = note.F[2] / note.S0 * np.exp(x2) * ndtr((lB - x2 - 0.5 * dw[2]) / s3)
    E = float((f2 * (keep + below)).sum())
    PL = float((f2 * ndtr((lB - mu3) / s3)).sum())
    return dict(P1=float(P1), P2=P2, P3=P3, E=E, PL=PL, floored=floored)


def lognormal_note(note: Note, w, r: float, fee=0.0) -> dict:
    """Fair coupon of one note under a lognormal model with total variances w at t1..t3."""
    q = lognormal_probs(note, w)
    D1, D2, D3 = note.discount(r)
    A0 = D1 * q["P1"] + D2 * q["P2"] + D3 * (q["P3"] + q["E"])
    A1 = D1 * q["P1"] + 2 * D2 * q["P2"] + 3 * D3 * q["P3"]
    return dict(m=fair_coupon(A0, A1, fee), A0=A0, A1=A1, p_call1=q["P1"], p_call2=q["P2"],
                p_call3=q["P3"], p_loss=q["PL"], floored=q["floored"])


def heston_vols(note: Note, p: HestonParams) -> dict:
    """Heston implied vols used by the comparators: strike S0 at t1..t3, strike 90% at t3."""
    T = note.T
    atm = [float(model_iv(f, np.array([note.S0]), np.array([t]), p)[0]) for f, t in zip(note.F, T)]
    low = float(model_iv(note.F[2], np.array([note.barrier * note.S0]), np.array([T[2]]), p)[0])
    return dict(iv_atm1=atm[0], iv_atm2=atm[1], iv_atm3=atm[2], iv_90_3=low)


def comparator_variances(note: Note, vols: dict) -> dict:
    """Total variances w_i at t1..t3 for the three no-skew comparators."""
    T = note.T
    atm = np.array([vols["iv_atm1"], vols["iv_atm2"], vols["iv_atm3"]])
    return {
        "c2": atm ** 2 * T,                         # each date's own ATM vol (term structure kept)
        "c3": vols["iv_atm3"] ** 2 * T,             # one vol: t3, strike S0
        "c4": vols["iv_90_3"] ** 2 * T,             # one vol: t3, strike 90% of S0
    }


# ---------------------------------------------------------------------------------------
# Closed forms used by the tests and the risk section
# ---------------------------------------------------------------------------------------
def heston_no_autocall(note: Note, p: HestonParams, r: float) -> float:
    """Note without autocall or coupon, in closed form (Heston Fourier prices):
    100*DF3*(1 - Put(B)/S0 - (1-B)*P(S3 < B*S0)), B = barrier, Put undiscounted on F3.
    P(S3 < K) = 1 + dC/dK, by a central difference of the Fourier call price."""
    F3, T3, K = note.F[2], note.T[2], note.barrier * note.S0
    h = 1e-4 * K
    c, cu, cd = call_vec(F3, np.array([K, K + h, K - h]), np.full(3, T3), p)
    put = c - (F3 - K)
    below = 1.0 + (cu - cd) / (2 * h)
    return 100.0 * note.discount(r)[2] * (1.0 - put / note.S0 - (1.0 - note.barrier) * below)


def last_period_value(x, tau, sigma, m, barrier=BARRIER, df=1.0):
    """Value per 100 of a note still alive after t2, with tau years to t3 (Black, zero carry).

    x = S/S0 (spot over issue level; the forward to t3 is taken equal to spot). Pays
    100 + 3m if S3 >= S0, 100 if barrier <= S3/S0 < 1, else 100*S3/S0:
        V = 100*df*[1 + (3m/100) P(S3 >= S0) - Put(barrier)/S0 - (1 - barrier) P(S3 < barrier*S0)]."""
    x = np.asarray(x, float)
    sd = sigma * np.sqrt(tau)
    d_up = (np.log(x / 1.0) - 0.5 * sd ** 2) / sd
    d_b = (np.log(x / barrier) - 0.5 * sd ** 2) / sd
    put = barrier * ndtr(-d_b) - x * ndtr(-d_b - sd)          # per unit S0
    return 100.0 * df * (1.0 + 3 * m / 100.0 * ndtr(d_up) - put - (1.0 - barrier) * ndtr(-d_b))


def last_period_delta(x, tau, sigma, m, barrier=BARRIER, df=1.0):
    """dV/d(S/S0) of last_period_value, in points per 100 notional per unit of S/S0
    (equivalently, the index exposure as a percentage of notional), in closed form:
        100*df*[(3m/100) phi(d_up)/(x sd) + N(-d_b - sd) + (1 - barrier) phi(d_b)/(x sd)].
    The last term is the barrier digital: a 10-point cliff at 90% whose delta grows like
    1/sqrt(tau) as expiry approaches."""
    x = np.asarray(x, float)
    sd = sigma * np.sqrt(tau)
    d_up = (np.log(x) - 0.5 * sd ** 2) / sd
    d_b = (np.log(x / barrier) - 0.5 * sd ** 2) / sd
    phi = lambda d: np.exp(-0.5 * d * d) / np.sqrt(2.0 * np.pi)
    return 100.0 * df * (3 * m / 100.0 * phi(d_up) / (x * sd) + ndtr(-d_b - sd)
                         + (1.0 - barrier) * phi(d_b) / (x * sd))


# ---------------------------------------------------------------------------------------
# Model risk: refit with kappa held fixed
# ---------------------------------------------------------------------------------------
def calibrate_fixed_kappa(K, T, iv, kappa, start: HestonParams):
    """Refit (v0, theta, xi, rho) to one day's chain with kappa held fixed.

    Same objective as calib.calibrate (vega-scaled price errors on F = 1, K = strike/F) but
    without the ridge, so fits at different kappa are compared on the quotes alone. Two
    starts, the day's own fit (kappa replaced) and calib.DEFAULT; the lower implied-vol RMSE
    is kept. Returns (params, rmse in vol units)."""
    K, T, iv = (np.asarray(a, float) for a in (K, T, iv))
    target = black_call(1.0, K, T, iv)
    scale = np.maximum(vega_black(1.0, K, T, iv), 1e-8)
    idx = [0, 2, 3, 4]                                  # v0, theta, xi, rho
    lo, hi = LOWER[idx], UPPER[idx]

    def params(y):
        return HestonParams(y[0], kappa, y[1], y[2], y[3])

    def resid(y):
        return (call_vec(1.0, K, T, params(y)) - target) / scale

    best, best_rmse = None, np.inf
    for s in (start, DEFAULT):
        y0 = np.clip([s.v0, s.theta, s.xi, s.rho], lo + 1e-9, hi - 1e-9)
        try:
            sol = least_squares(resid, y0, bounds=(lo, hi), x_scale=[0.05, 0.05, 1.0, 1.0], max_nfev=200)
        except Exception:
            continue
        pm = params(sol.x)
        rmse = float(np.sqrt(np.nanmean((model_iv(1.0, K, T, pm) - iv) ** 2)))
        if rmse < best_rmse:
            best, best_rmse = pm, rmse
    return best, best_rmse
