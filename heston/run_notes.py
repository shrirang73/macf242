"""Study: how much does ignoring the volatility skew misprice the fair coupon of a
three-month NIFTY autocallable note? (my own later extension of the group course project)

Each issue date (the first trading day after a monthly expiry) issues one note: notional
100, S0 = NIFTY close, observation dates = the next three monthly expiries (heston/notes.py
has the terms and the pricing). The note is priced under Heston with that day's calibrated
parameters (results/params.csv) and under three no-skew lognormal comparators; the gap
Heston - comparator is the coupon error from ignoring the skew.

Stages (python -m heston.run_notes STAGE; `all` runs them in order):
  dates     issue dates                                   results/notes/issue_dates.csv
  price     all notes, 4 models, rates, fees (5 processes) results/notes/coupons.csv
  summary   medians, quartiles, share > 0, block-bootstrap CI   results/notes/summary.csv
  kappa     model risk: refit with kappa = 3, 6, 15          results/notes/model_risk.csv
  market    quoted vs model implied vols at t3                results/notes/market_check.csv
  realised  what happened to each matured note              results/notes/realised.csv
  risk      sensitivities at the latest issue date          results/notes/risk_latest.csv
  check     prototype test cases with 1,000,000 pairs        results/notes/prototype_check.csv
  disc      QE at 4 steps a day and daily Euler, same cases  results/notes/discretisation_check.csv
  figures   payoff, coupon gap over time, delta near barrier  report/notes/figures/*.pdf
  numbers   LaTeX macros for the term sheet and explainer    report/notes/numbers.tex
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import notes as nt
from .calib import calibrate
from .data import INPUTS, OUT, ROOT, trading_calendar
from .pricer import HestonParams
from .stats import TEST_START, block_bootstrap

RES = ROOT / "results" / "notes"
REP = ROOT / "report" / "notes"
FIG = REP / "figures"
WORKERS = 5
MIN_T1_DAYS = 10                       # drop notes whose first observation is too close
FLAT_RATES = {"flat4": 0.04, "flat6": 0.06, "flat8": 0.08}
FEES = (0.0, 0.0025)
FRED_FILE = INPUTS / "fred_INDIR3TIB01STM.csv"   # India 3-month interbank rate (source note beside it)
FALLBACK_RATE = 0.06                   # assumption, where no FRED value is available yet
BASE_RATE = "fred" if FRED_FILE.exists() else "flat6"
PARAM_COLS = ["v0", "kappa", "theta", "xi", "rho"]
COMPARATORS = {"c2": "lognormal, ATM vol of each date", "c3": "lognormal, t3 ATM vol",
               "c4": "lognormal, t3 vol at 90%"}
BLOCKS = (3, 6, 12)                    # bootstrap block lengths in issue dates; 6 is the main one
MAIN_BLOCK = 6


# ---------------------------------------------------------------------------------------
# Issue dates
# ---------------------------------------------------------------------------------------
def issue_dates(report: bool = False):
    """One note per monthly expiry: issued on the first trading day after the expiry.

    Observation dates are the three futures listed that day; F_i are their closes. A
    holiday-moved expiry appears under two labels in the futures file (e.g. 2014-02-26 and
    2014-02-27), which maps two 'expiries' to one issue date: one row per date is kept.
    Notes whose t1 is under MIN_T1_DAYS trading days away are dropped. Trading days are
    counted on the NIFTY calendar, as in the calibration (heston/data.py)."""
    fut = pd.read_csv(OUT / "futures.csv.gz", parse_dates=["date", "expiry"])
    nifty = pd.read_csv(INPUTS / "nifty50.csv", parse_dates=["date"]).set_index("date")["close"]
    params = pd.read_csv(ROOT / "results" / "params.csv", parse_dates=["date"]).set_index("date")
    cal = trading_calendar(nifty.index)
    days = pd.DatetimeIndex(sorted(set(fut["date"]) & set(nifty.index)))
    rows = []
    for e in np.sort(fut["expiry"].unique()):
        i = days.searchsorted(e, side="right")
        if i >= len(days):
            continue
        d = days[i]
        listed = fut[(fut["date"] == d) & (fut["expiry"] > d)].sort_values("expiry").head(3)
        if len(listed) < 3:
            continue
        row = dict(date=d, after_expiry=pd.Timestamp(e), S0=float(nifty[d]))
        for j, (t, f) in enumerate(zip(listed["expiry"], listed["close"]), start=1):
            row[f"t{j}"] = t
            row[f"F{j}"] = float(f)
            row[f"n{j}"] = int(cal.searchsorted(t, side="right") - cal.searchsorted(d, side="right"))
            row[f"tc{j}"] = (t - d).days / 365.0
        rows.append(row)
    raw = pd.DataFrame(rows)
    dup = raw.duplicated("date")
    short = ~dup & (raw["n1"] < MIN_T1_DAYS)
    dropped = pd.concat([raw[dup].assign(reason="duplicate issue date"),
                         raw[short].assign(reason=f"t1 under {MIN_T1_DAYS} trading days")])
    df = raw[~dup & ~short].join(params[PARAM_COLS + ["rmse_iv"]], on="date").reset_index(drop=True)
    df["kappa_at_bound"] = df["kappa"] > 14.99
    if df[PARAM_COLS].isna().any().any():
        raise ValueError("an issue date has no calibrated parameters")
    return (df, dropped) if report else df


def note_of(row) -> nt.Note:
    return nt.Note(float(row["S0"]), (row["F1"], row["F2"], row["F3"]),
                   (int(row["n1"]), int(row["n2"]), int(row["n3"])),
                   (row["tc1"], row["tc2"], row["tc3"]))


def params_of(row) -> HestonParams:
    return HestonParams(*(float(row[c]) for c in PARAM_COLS))


# ---------------------------------------------------------------------------------------
# Discount rates
# ---------------------------------------------------------------------------------------
def fred_rates(dates) -> pd.Series:
    """Continuously compounded rate from FRED INDIR3TIB01STM (India 3-month interbank, a
    proxy; monthly averages in percent a year), if the file is present.

    On each issue date the latest *available* value is used: the observation for month M
    counts only from the first day of month M+1. A 3-month simple rate R is converted to
    continuous compounding as 4*ln(1 + R/4). Dates before the series starts get NaN."""
    if not FRED_FILE.exists():
        return pd.Series(np.nan, index=pd.DatetimeIndex(dates))
    f = pd.read_csv(FRED_FILE)
    f.columns = ["obs", "value"]
    f["obs"] = pd.to_datetime(f["obs"])
    f["value"] = pd.to_numeric(f["value"], errors="coerce")
    f = f.dropna()
    f["available"] = f["obs"] + pd.offsets.MonthBegin(1)
    f = f.sort_values("available")
    out = pd.merge_asof(pd.DataFrame({"date": pd.DatetimeIndex(dates)}).sort_values("date"),
                        f[["available", "value"]], left_on="date", right_on="available")
    r = 4.0 * np.log1p(out["value"].to_numpy() / 100.0 / 4.0)
    return pd.Series(r, index=out["date"].to_numpy())


def rate_scenarios(row) -> dict:
    """Flat 4%, 6%, 8%; plus the FRED rate when its file is present (dates before the series
    starts fall back to the flat 6% assumption and are flagged in coupons.csv)."""
    s = dict(FLAT_RATES)
    if FRED_FILE.exists():
        r = row.get("r_fred", np.nan)
        s["fred"] = float(r) if np.isfinite(r) else FALLBACK_RATE
    return s


# ---------------------------------------------------------------------------------------
# Pricing every note
# ---------------------------------------------------------------------------------------
def price_one(row: dict) -> list:
    """All models, rate scenarios and fees for one issue date (one process call)."""
    note, p = note_of(row), params_of(row)
    t0 = time.time()
    M, uncorrected = nt.simulate_qe(p, note.n, nt.N_PAIRS, nt.SEED)
    bias, bias_se = nt.martingale_check(M)
    parts = nt.path_parts(note, M)
    vols = nt.heston_vols(note, p)
    w = nt.comparator_variances(note, vols)
    base = dict(date=row["date"], S0=note.S0, **vols, uncorrected_steps=uncorrected,
                mart_z_t3=bias[2] / bias_se[2], seconds=time.time() - t0)
    out = []
    for label, r in rate_scenarios(row).items():
        for fee in FEES:
            h = nt.coupon_from_parts(parts, note.discount(r), fee)
            res = dict(base, rate=label, r=r, fee=fee, m_heston=h["m"], se_heston=h["se"],
                       A0_heston=h["A0"], A1_heston=h["A1"],
                       **{f"{k}_heston": h[k] for k in ("p_call1", "p_call2", "p_call3", "p_loss")})
            for c, wc in w.items():
                q = nt.lognormal_note(note, wc, r, fee)
                res[f"m_{c}"] = q["m"]
                for k in ("p_call1", "p_call2", "p_call3", "p_loss"):
                    res[f"{k}_{c}"] = q[k]
                res[f"floored_{c}"] = q["floored"]
                res[f"gap_{c}_pts_pa"] = 12.0 * (h["m"] - q["m"])
                res[f"gap_{c}_bp"] = 100.0 * (h["m"] - q["m"]) * h["A1"]
            out.append(res)
    return out


def stage_price():
    dates = pd.read_csv(RES / "issue_dates.csv", parse_dates=["date", "t1", "t2", "t3", "after_expiry"])
    rows = dates.to_dict("records")
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        parts = list(ex.map(price_one, rows, chunksize=2))
    out = pd.DataFrame([r for part in parts for r in part])
    out = out.merge(dates[["date", "kappa_at_bound", "kappa", "rho", "xi", "fred_fallback"]], on="date")
    out.to_csv(RES / "coupons.csv", index=False)
    print(f"priced {len(dates)} notes in {time.time() - t0:.0f}s; "
          f"uncorrected QE steps: {out['uncorrected_steps'].sum()}")


# ---------------------------------------------------------------------------------------
# Summary with a block bootstrap that respects overlapping notes
# ---------------------------------------------------------------------------------------
def describe(g: pd.DataFrame, col: str, boot: bool = True) -> dict:
    x = g[col].to_numpy()
    res = dict(n=len(x), median=np.median(x), q25=np.percentile(x, 25), q75=np.percentile(x, 75),
               share_pos=float((x > 0).mean()))
    if boot and len(x) >= 12:
        for b in BLOCKS:
            draws = block_bootstrap(g["date"].values, lambda i: np.median(x[i]), n_boot=4000, block=b, seed=1)
            res[f"ci_lo_b{b}"], res[f"ci_hi_b{b}"] = np.percentile(draws, [2.5, 97.5])
    return res


def periods(df):
    yield "2010-26", df
    yield "2010-18", df[df["date"] < TEST_START]
    yield "2019-26", df[df["date"] >= TEST_START]
    yield "kappa at bound", df[df["kappa_at_bound"]]
    yield "kappa below bound", df[~df["kappa_at_bound"]]


def stage_summary():
    c = pd.read_csv(RES / "coupons.csv", parse_dates=["date"]).sort_values("date")
    rows = []
    for (rate, fee), g in c.groupby(["rate", "fee"]):
        for period, gp in periods(g):
            if len(gp) == 0:
                continue
            boot = rate in (BASE_RATE, "flat6") and fee == 0.0
            base = dict(rate=rate, fee=fee, period=period)
            for model in ("heston", "c2", "c3", "c4"):
                gp = gp.assign(**{f"pa_{model}": 12 * gp[f"m_{model}"]})
                rows.append(dict(base, quantity=f"coupon_pa_{model}", **describe(gp, f"pa_{model}", False)))
            for cmp in COMPARATORS:
                rows.append(dict(base, quantity=f"gap_{cmp}_pts_pa", **describe(gp, f"gap_{cmp}_pts_pa", boot)))
                rows.append(dict(base, quantity=f"gap_{cmp}_bp", **describe(gp, f"gap_{cmp}_bp", boot)))
            for k in ("p_call1", "p_call2", "p_call3", "p_loss"):
                for model in ("heston", "c2"):
                    rows.append(dict(base, quantity=f"{k}_{model}", **describe(gp, f"{k}_{model}", False)))
            rows.append(dict(base, quantity="se_heston_pts_pa", **describe(gp.assign(s=12 * gp["se_heston"]), "s", False)))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "summary.csv", index=False)
    by_year = (c[(c["rate"] == BASE_RATE) & (c["fee"] == 0)]
               .assign(year=lambda d: d["date"].dt.year)
               .groupby("year")[["gap_c2_pts_pa", "gap_c3_pts_pa", "gap_c4_pts_pa"]].median())
    by_year.to_csv(RES / "gap_by_year.csv")
    print(out[(out["rate"] == BASE_RATE) & (out["fee"] == 0) & (out["period"] == "2010-26")]
          .set_index("quantity")[["n", "median", "q25", "q75", "share_pos"]].round(3).to_string())


# ---------------------------------------------------------------------------------------
# Model risk: kappa is not identified, so refit with kappa fixed and reprice
# ---------------------------------------------------------------------------------------
def _model_risk_one(args):
    row, K, T, iv = args
    note, stored = note_of(row), params_of(row)
    r = float(row["r_base"])
    fits = {"stored": (stored, float(row["rmse_iv"]))}
    pf, rf, _ = calibrate(1.0, K, T, iv, prior=stored, ridge=0.0)
    fits["free"] = (pf, rf)
    for kappa in (3.0, 6.0, 15.0):
        fits[f"kappa{kappa:g}"] = nt.calibrate_fixed_kappa(K, T, iv, kappa, stored)
    out = []
    for name, (p, rmse) in fits.items():
        h = nt.heston_note(note, p, r)                      # same seed: same random numbers
        w = nt.comparator_variances(note, nt.heston_vols(note, p))
        res = dict(date=row["date"], fit=name, rmse_iv_pts=100 * rmse, n_quotes=len(K),
                   **{k: getattr(p, k) for k in PARAM_COLS}, m_heston=h["m"], se_heston=h["se"])
        for c, wc in w.items():
            res[f"gap_{c}_pts_pa"] = 12 * (h["m"] - nt.lognormal_note(note, wc, r)["m"])
        out.append(res)
    return out


def stage_kappa():
    dates = pd.read_csv(RES / "issue_dates.csv", parse_dates=["date", "t1", "t2", "t3"])
    first = dates[dates["date"].dt.year >= 2011].groupby(dates["date"].dt.year).head(1)
    chains = pd.read_csv(OUT / "chains.csv.gz", parse_dates=["date", "expiry"])
    chains = chains[chains["date"].isin(first["date"])]
    jobs = []
    for row in first.to_dict("records"):
        g = chains[chains["date"] == row["date"]]
        jobs.append((row, (g["strike"] / g["F"]).to_numpy(), g["tau"].to_numpy(), g["iv"].to_numpy()))
    with ProcessPoolExecutor(WORKERS) as ex:
        parts = list(ex.map(_model_risk_one, jobs))
    out = pd.DataFrame([r for part in parts for r in part])
    out.to_csv(RES / "model_risk.csv", index=False)
    print(out.groupby("fit")[["rmse_iv_pts", "gap_c2_pts_pa", "m_heston"]].median().round(3).to_string())


# ---------------------------------------------------------------------------------------
# Market check at t3: quoted vs model implied vols near 100% and 90% of S0
# ---------------------------------------------------------------------------------------
NEAR = 0.01            # a quote counts as 'near' a level if |K/S0 - level| <= 1%


def stage_market():
    dates = pd.read_csv(RES / "issue_dates.csv", parse_dates=["date", "t1", "t2", "t3"])
    chains = pd.read_csv(OUT / "chains.csv.gz", parse_dates=["date", "expiry"])
    chains = chains.merge(dates[["date", "t3"]], left_on=["date", "expiry"], right_on=["date", "t3"])
    rows = []
    for row in dates.to_dict("records"):
        note, p = note_of(row), params_of(row)
        g = chains[chains["date"] == row["date"]]
        lb = np.log(note.barrier * note.S0 / note.F[2])
        base = dict(date=row["date"], n3=note.n[2], n_quotes_t3=len(g),
                    logm_90=lb, inside_range_90=bool(abs(lb) <= 0.12 and 5 <= note.n[2] <= 70))
        for level in (1.0, 0.9):
            tag = f"{int(level * 100)}"
            res = {}
            if len(g):
                j = (g["strike"] / note.S0 - level).abs().idxmin()
                q = g.loc[j]
                if abs(q["strike"] / note.S0 - level) <= NEAR:
                    m_iv = float(nt.model_iv(note.F[2], np.array([q["strike"]]), np.array([note.T[2]]), p)[0])
                    res = {f"K_{tag}": q["strike"], f"quoted_iv_{tag}": q["iv"], f"model_iv_{tag}": m_iv,
                           f"diff_pts_{tag}": 100 * (m_iv - q["iv"]), f"contracts_{tag}": q["contracts"]}
            base.update(res)
            base[f"has_quote_{tag}"] = bool(res)
        rows.append(base)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "market_check.csv", index=False)
    s = {"dates": len(out), "with_quote_100": int(out["has_quote_100"].sum()),
         "with_quote_90": int(out["has_quote_90"].sum()), "inside_range_90": int(out["inside_range_90"].sum())}
    for tag in ("100", "90"):
        d = out[f"diff_pts_{tag}"].dropna()
        s[f"median_diff_pts_{tag}"] = d.median()
        s[f"median_absdiff_pts_{tag}"] = d.abs().median()
    pd.Series(s).to_csv(RES / "market_check_summary.csv", header=["value"])
    print(pd.Series(s).round(3).to_string())


# ---------------------------------------------------------------------------------------
# Realised outcomes (descriptive: the notes overlap and losses are few)
# ---------------------------------------------------------------------------------------
def stage_realised():
    dates = pd.read_csv(RES / "issue_dates.csv", parse_dates=["date", "t1", "t2", "t3"])
    nifty = pd.read_csv(INPUTS / "nifty50.csv", parse_dates=["date"]).set_index("date")["close"]
    c = pd.read_csv(RES / "coupons.csv", parse_dates=["date"])
    c = c[(c["rate"] == BASE_RATE) & (c["fee"] == 0)].set_index("date")
    rows = []
    for row in dates.to_dict("records"):
        if row["t3"] > nifty.index[-1]:
            continue
        S = [float(nifty.asof(row[f"t{i}"])) / row["S0"] for i in (1, 2, 3)]
        m = float(c.loc[row["date"], "m_heston"])
        called = next((i for i in (1, 2, 3) if S[i - 1] >= 1.0), 0)
        if called:
            outcome, paid = f"called_t{called}", 100 + called * m
        elif S[2] >= nt.BARRIER:
            outcome, paid = "principal_returned", 100.0
        else:
            outcome, paid = "loss", 100 * S[2]
        rows.append(dict(date=row["date"], S1=S[0], S2=S[1], S3=S[2], outcome=outcome,
                         paid=paid, m_heston=m, **{f"{k}_heston": c.loc[row["date"], f"{k}_heston"]
                                                    for k in ("p_call1", "p_call2", "p_call3", "p_loss")}))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "realised.csv", index=False)
    counts = out["outcome"].value_counts().reindex(
        ["called_t1", "called_t2", "called_t3", "principal_returned", "loss"], fill_value=0)
    model = out[["p_call1_heston", "p_call2_heston", "p_call3_heston", "p_loss_heston"]].mean() * len(out)
    summ = pd.DataFrame({"realised": counts.to_numpy(),
                         "heston_expected": [model.iloc[0], model.iloc[1], model.iloc[2],
                                             len(out) - model.sum(), model.iloc[3]]},
                        index=counts.index)
    summ.loc["worst_loss_paid"] = [out["paid"].min(), np.nan]
    summ.to_csv(RES / "realised_summary.csv")
    print(summ.round(2).to_string())


# ---------------------------------------------------------------------------------------
# Risk at the latest issue date (common random numbers)
# ---------------------------------------------------------------------------------------
def _bump_values(note, p, r, m, n_pairs):
    parts = nt.path_parts(note, nt.simulate_qe(p, note.n, n_pairs, nt.SEED)[0])
    return nt.pair_values(parts, note.discount(r), m)


def risk_table(row, n_pairs) -> pd.DataFrame:
    note, p = note_of(row), params_of(row)
    r = float(row["r_base"])
    M = nt.simulate_qe(p, note.n, n_pairs, nt.SEED)[0]
    parts = nt.path_parts(note, M)
    base = nt.coupon_from_parts(parts, note.discount(r))
    m = base["m"]                                             # coupon fixed at the fair value
    vol_up = HestonParams((np.sqrt(p.v0) + 0.01) ** 2, p.kappa, (np.sqrt(p.theta) + 0.01) ** 2, p.xi, p.rho)
    vol_dn = HestonParams((np.sqrt(p.v0) - 0.01) ** 2, p.kappa, (np.sqrt(p.theta) - 0.01) ** 2, p.xi, p.rho)
    rho_up = HestonParams(p.v0, p.kappa, p.theta, p.xi, min(p.rho + 0.05, 0.99))
    rho_dn = HestonParams(p.v0, p.kappa, p.theta, p.xi, max(p.rho - 0.05, -0.99))
    iv0, ivu, ivd = (nt.heston_vols(note, q)["iv_atm3"] for q in (p, vol_up, vol_dn))
    # central differences: change per unit = (up - down) * unit / (total bump width)
    bumps = {
        "delta: +1% NIFTY": (_bump_values(note.bumped(1.01), p, r, m, n_pairs),
                             _bump_values(note.bumped(0.99), p, r, m, n_pairs), 1.0 / 2.0),
        "vega: +1 vol point (sqrt v0, sqrt theta)": (_bump_values(note, vol_up, r, m, n_pairs),
                                                     _bump_values(note, vol_dn, r, m, n_pairs), 1.0 / 2.0),
        "rho: +0.10": (_bump_values(note, rho_up, r, m, n_pairs),
                       _bump_values(note, rho_dn, r, m, n_pairs), 0.10 / (rho_up.rho - rho_dn.rho)),
        "rate: +100 bp": (nt.pair_values(parts, note.discount(r + 0.0025), m),
                          nt.pair_values(parts, note.discount(r - 0.0025), m), 100.0 / 50.0),
    }
    rows = []
    for name, (up, dn, factor) in bumps.items():
        d = factor * (up - dn)                                 # per pair: common random numbers
        rows.append(dict(sensitivity=name, change_pts_per_100=d.mean(),
                         se=d.std(ddof=1) / np.sqrt(len(d)), n_pairs=n_pairs))
    out = pd.DataFrame(rows)
    out.attrs.update(m=m, se=base["se"], iv_atm3=iv0, iv_atm3_up=ivu, iv_atm3_dn=ivd)
    return out


def stage_risk():
    dates = pd.read_csv(RES / "issue_dates.csv", parse_dates=["date", "t1", "t2", "t3"])
    row = dates.iloc[-1].to_dict()
    tables = []
    for n_pairs in (nt.N_PAIRS, 1_000_000):                   # more paths if the noise is large
        t = risk_table(row, n_pairs)
        tables.append(t)
        rel = (t["se"] / t["change_pts_per_100"].abs()).max()
        print(t.round(4).to_string(), f"\nmax relative SE {rel:.2f}", flush=True)
    out = pd.concat(tables, ignore_index=True)
    a = tables[-1].attrs
    out.attrs = a
    out.assign(date=row["date"], m_heston=a["m"], iv_atm3=a["iv_atm3"],
               iv_atm3_up=a["iv_atm3_up"], iv_atm3_dn=a["iv_atm3_dn"]).to_csv(RES / "risk_latest.csv", index=False)
    # delta near the barrier in the last period, closed form (Black at the t3 90% vol)
    c = pd.read_csv(RES / "coupons.csv", parse_dates=["date"])
    last = c[(c["date"] == row["date"]) & (c["rate"] == BASE_RATE) & (c["fee"] == 0)].iloc[0]
    x = np.round(np.arange(0.80, 1.1001, 0.0025), 4)
    sigma, m = float(last["iv_90_3"]), float(last["m_heston"])
    curves = pd.DataFrame({"x": x})
    for days in (1, 5, 15):
        curves[f"delta_{days}d"] = nt.last_period_delta(x, days / nt.YEAR, sigma, m)
        curves[f"value_{days}d"] = nt.last_period_value(x, days / nt.YEAR, sigma, m)
    curves.attrs = dict(sigma=sigma, m=m)
    curves.assign(sigma=sigma, m=m).to_csv(RES / "delta_barrier.csv", index=False)


# ---------------------------------------------------------------------------------------
# Prototype test cases with more paths
# ---------------------------------------------------------------------------------------
def stage_check():
    T = np.array([21, 42, 63]) / 252
    note = nt.Note(100.0, tuple(100 * np.exp(0.05 * T)), (21, 42, 63), tuple(T))
    rows = []
    for vol, target in ((0.15, 1.647856), (0.20, 2.590283)):
        m = nt.lognormal_note(note, vol ** 2 * T, 0.06)["m"]
        rows.append(dict(case=f"flat {vol:.0%}", model="lognormal", value=m, se=0.0, target=target, target_se=0.0))
    cases = [("heston 1", HestonParams(0.03, 3.0, 0.03, 0.6, -0.6), (2.149, 0.004), 1.941, 1.912),
             ("heston 2", HestonParams(0.0233, 15.0, 0.0258, 1.338, -0.398), (1.746, 0.003), 1.595, 1.629)]
    for name, p, (tm, tse), t2, t3 in cases:
        h = nt.heston_note(note, p, 0.06, n_pairs=1_000_000)
        w = nt.comparator_variances(note, nt.heston_vols(note, p))
        rows.append(dict(case=name, model="heston QE", value=h["m"], se=h["se"], target=tm, target_se=tse))
        rows.append(dict(case=name, model="comparator 2", value=nt.lognormal_note(note, w["c2"], 0.06)["m"],
                         se=0.0, target=t2, target_se=0.0))
        rows.append(dict(case=name, model="comparator 3", value=nt.lognormal_note(note, w["c3"], 0.06)["m"],
                         se=0.0, target=t3, target_se=0.0))
    rows.append(dict(case="heston 1", model="no autocall, closed form",
                     value=nt.heston_no_autocall(note, cases[0][1], 0.06), se=0.0, target=96.9199, target_se=0.0))
    out = pd.DataFrame(rows)
    out["diff"] = out["value"] - out["target"]
    out["z"] = out["diff"] / np.hypot(out["se"], out["target_se"]).replace(0, np.nan)
    out.to_csv(RES / "prototype_check.csv", index=False)
    print(out.round(5).to_string())


def _disc_job(args):
    case, scheme = args
    T = np.array([21, 42, 63]) / 252
    note = nt.Note(100.0, tuple(100 * np.exp(0.05 * T)), (21, 42, 63), tuple(T))
    p = {"heston 1": HestonParams(0.03, 3.0, 0.03, 0.6, -0.6),
         "heston 2": HestonParams(0.0233, 15.0, 0.0258, 1.338, -0.398)}[case]
    if scheme == "qe4":                                   # QE with four steps a day
        M, bad = nt.simulate_qe(p, [84, 168, 252], 1_000_000, seed=777, dt=1.0 / 1008)
    elif scheme == "qe_no_correction":                    # daily QE without the martingale correction
        M, bad = nt.simulate_qe(p, note.n, 1_000_000, seed=777, martingale=False)
    elif scheme == "euler8":                              # independent scheme, eight steps a day
        M, bad = nt.simulate_euler(p, note.n, 1_000_000, seed=778, sub=8), 0
    else:                                                 # full-truncation Euler, one step a day
        M, bad = nt.simulate_euler(p, note.n, 1_000_000, seed=777, sub=1), 0
    r = nt.coupon_from_parts(nt.path_parts(note, M), note.discount(0.06))
    bias, se = nt.martingale_check(M)
    return dict(case=case, scheme=scheme, pairs=1_000_000, m=r["m"], se=r["se"], uncorrected=bad,
                mean_M3_minus_1=bias[2], se_mean_M3=se[2])


def stage_disc(schemes=("qe4", "euler1", "euler8", "qe_no_correction")):
    """Is the daily-step QE coupon stable? QE at four steps a day, daily Euler and daily QE
    without the martingale correction, 1M pairs each, for the two prototype Heston cases."""
    jobs = [(c, s) for c in ("heston 1", "heston 2") for s in schemes]
    with ProcessPoolExecutor(WORKERS) as ex:
        out = pd.DataFrame(list(ex.map(_disc_job, jobs)))
    path = RES / "discretisation_check.csv"
    if path.exists():                                     # keep schemes already run
        old = pd.read_csv(path)
        out = pd.concat([old[~old["scheme"].isin(schemes)], out], ignore_index=True)
    out.to_csv(path, index=False)
    print(out.round(5).to_string())


# ---------------------------------------------------------------------------------------
# Figures (black and white)
# ---------------------------------------------------------------------------------------
def stage_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight"})
    FIG.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(RES / "coupons.csv", parse_dates=["date"])
    base = c[(c["rate"] == BASE_RATE) & (c["fee"] == 0)].sort_values("date")
    m = float(base["m_heston"].iloc[-1])

    # 1. payment at t3 if not called before, against S(t3)/S0; early calls listed in a box
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    x = np.linspace(0.6, 1.2, 601)
    for lo, hi, f in ((0.6, nt.BARRIER, lambda s: 100 * s), (nt.BARRIER, 1.0, lambda s: 100 + 0 * s),
                      (1.0, 1.2, lambda s: 100 + 3 * m + 0 * s)):
        seg = x[(x >= lo) & (x < hi)] if hi < 1.2 else x[x >= lo]
        ax.plot(seg, f(seg), "k-", lw=1.5, label="note, paid at t3" if lo == 0.6 else None)
    ax.plot([nt.BARRIER] * 2, [100 * nt.BARRIER, 100], "k:", lw=0.8)
    ax.plot([1.0, 1.0], [100, 100 + 3 * m], "k:", lw=0.8)
    ax.plot(x, 100 * x, color="0.55", ls="--", lw=0.8, label="holding NIFTY (100 S/S0)")
    ax.annotate("cliff at 90%:\n100 drops to 90", xy=(nt.BARRIER + 0.003, 94), xytext=(0.95, 80),
                fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.text(0.605, 113.5, f"Called early when S(ti) >= S0:\n  at t1 pays 100 + m = {100 + m:.2f}\n"
            f"  at t2 pays 100 + 2m = {100 + 2 * m:.2f}\n  at t3 pays 100 + 3m = {100 + 3 * m:.2f}",
            fontsize=7, va="top", bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="0.5", lw=0.5))
    ax.set_xlabel("S(t3)/S0")
    ax.set_ylabel("payment per 100 notional")
    ax.set_xlim(0.6, 1.2)
    ax.set_ylim(58, 122)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.savefig(FIG / "payoff.pdf")
    plt.close(fig)

    # 2. coupon gap over time
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    ax.plot(base["date"], base["gap_c2_pts_pa"], "k-", lw=0.9, marker="o", ms=2,
            label="Heston minus lognormal at each date's ATM vol (main)")
    ax.plot(base["date"], base["gap_c3_pts_pa"], color="0.55", ls="--", lw=0.8,
            label="Heston minus lognormal at the t3 ATM vol")
    ax.axhline(0, color="k", lw=0.5)
    ax.axhline(base["gap_c2_pts_pa"].median(), color="k", ls=":", lw=0.8,
               label=f"median of main gap ({base['gap_c2_pts_pa'].median():.1f})")
    ax.set_ylabel("coupon gap, points a year")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(FIG / "coupon_gap.pdf")
    plt.close(fig)

    # 3. delta near the barrier
    d = pd.read_csv(RES / "delta_barrier.csv")
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for days, ls in ((1, "-"), (5, "--"), (15, ":")):
        ax.plot(d["x"], d[f"delta_{days}d"], "k", ls=ls, lw=1.1, label=f"{days} trading day{'s' if days > 1 else ''} before t3")
    ax.axvline(0.9, color="0.5", lw=0.6)
    ax.axvline(1.0, color="0.5", lw=0.6)
    ax.set_xlabel("S/S0 (not called after t2)")
    ax.set_ylabel("delta, % of notional")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(FIG / "delta_barrier.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# LaTeX macros: every number in the term sheet and explainer comes from the CSV files
# ---------------------------------------------------------------------------------------
def _fmt(v, nd):
    return f"{v:,.{nd}f}".replace("-", "$-$") if isinstance(v, (int, float, np.floating)) else str(v)


def stage_numbers():
    REP.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(RES / "summary.csv")
    c = pd.read_csv(RES / "coupons.csv", parse_dates=["date"])
    d = pd.read_csv(RES / "issue_dates.csv", parse_dates=["date", "t1", "t2", "t3"])
    mr = pd.read_csv(RES / "model_risk.csv")
    mk = pd.read_csv(RES / "market_check_summary.csv", index_col=0)["value"]
    rl = pd.read_csv(RES / "realised_summary.csv", index_col=0)
    rk = pd.read_csv(RES / "risk_latest.csv")
    pc = pd.read_csv(RES / "prototype_check.csv")
    macros = {}

    def put(name, value, nd=2):
        macros[name] = _fmt(value, nd)

    def q(quantity, stat="median", rate=BASE_RATE, fee=0.0, period="2010-26"):
        r = s[(s["rate"] == rate) & (s["fee"] == fee) & (s["period"] == period) & (s["quantity"] == quantity)]
        return float(r[stat].iloc[0])

    put("NotesN", int(q("gap_c2_pts_pa", "n")), 0)
    for model, tag in (("heston", "Heston"), ("c2", "CTwo"), ("c3", "CThree"), ("c4", "CFour")):
        put(f"NotesCoupon{tag}", q(f"coupon_pa_{model}"), 1)
    for cmp, tag in (("c2", "CTwo"), ("c3", "CThree"), ("c4", "CFour")):
        put(f"NotesGap{tag}", q(f"gap_{cmp}_pts_pa"), 1)
        put(f"NotesGap{tag}Bp", q(f"gap_{cmp}_bp"), 0)
        put(f"NotesGap{tag}QLo", q(f"gap_{cmp}_pts_pa", "q25"), 1)
        put(f"NotesGap{tag}QHi", q(f"gap_{cmp}_pts_pa", "q75"), 1)
        put(f"NotesGap{tag}Pos", 100 * q(f"gap_{cmp}_pts_pa", "share_pos"), 0)
        put(f"NotesGap{tag}CiLo", q(f"gap_{cmp}_pts_pa", f"ci_lo_b{MAIN_BLOCK}"), 1)
        put(f"NotesGap{tag}CiHi", q(f"gap_{cmp}_pts_pa", f"ci_hi_b{MAIN_BLOCK}"), 1)
    for period, tag in (("2010-18", "Train"), ("2019-26", "Test"), ("kappa at bound", "KBound"),
                        ("kappa below bound", "KFree")):
        put(f"NotesGap{tag}", q("gap_c2_pts_pa", period=period), 1)
        put(f"NotesN{tag}", int(q("gap_c2_pts_pa", "n", period=period)), 0)
    for rate, tag in (("flat4", "Four"), ("flat6", "Six"), ("flat8", "Eight")):
        put(f"NotesGapRate{tag}", q("gap_c2_pts_pa", rate=rate), 1)
        put(f"NotesCouponRate{tag}", q("coupon_pa_heston", rate=rate), 1)
    put("NotesRateMedian", 100 * d["r_base"].median(), 1)
    put("NotesRateLast", 100 * float(d["r_base"].iloc[-1]), 2)
    put("NotesFallbackN", int(d["fred_fallback"].sum()), 0)
    put("NotesCouponHestonFee", q("coupon_pa_heston", fee=0.0025), 1)
    put("NotesGapCTwoFee", q("gap_c2_pts_pa", fee=0.0025), 1)
    put("NotesSE", q("se_heston_pts_pa"), 2)
    put("NotesKappaBoundPct", 100 * d["kappa_at_bound"].mean(), 0)
    put("NotesPairs", nt.N_PAIRS, 0)
    dr = pd.read_csv(RES / "issue_dates_dropped.csv")
    put("NotesDropped", len(dr), 0)
    for name, tag in (("p_call1", "CallOne"), ("p_call2", "CallTwo"), ("p_call3", "CallThree"), ("p_loss", "Loss")):
        put(f"NotesP{tag}Heston", 100 * q(f"{name}_heston"), 0)
        put(f"NotesP{tag}CTwo", 100 * q(f"{name}_c2"), 0)
    # model risk
    med = mr.groupby("fit")[["rmse_iv_pts", "gap_c2_pts_pa"]].median()
    for fit, tag in (("kappa3", "Three"), ("kappa6", "Six"), ("kappa15", "Fifteen"), ("free", "Free"), ("stored", "Stored")):
        put(f"NotesMRGap{tag}", med.loc[fit, "gap_c2_pts_pa"], 1)
        put(f"NotesMRFit{tag}", med.loc[fit, "rmse_iv_pts"], 2)
    put("NotesMRN", mr["date"].nunique(), 0)
    fixed = mr[mr["fit"].isin(["kappa3", "kappa6", "kappa15"])]
    put("NotesMRPos", 100 * (fixed["gap_c2_pts_pa"] > 0).mean(), 0)
    put("NotesMRRatio", med.loc["kappa3", "gap_c2_pts_pa"] / med.loc["kappa15", "gap_c2_pts_pa"], 1)
    put("NotesMRThetaLow", int((fixed["theta"] < 1e-3).sum()), 0)
    clean3 = fixed[(fixed["fit"] == "kappa3") & (fixed["theta"] >= 1e-3)]
    put("NotesMRGapThreeClean", clean3["gap_c2_pts_pa"].median(), 1)
    # results against the expected story: dates where the skew lowers the coupon
    b = c[(c["rate"] == BASE_RATE) & (c["fee"] == 0)]
    neg = b[b["gap_c2_pts_pa"] < 0]
    put("NotesNegN", len(neg), 0)
    put("NotesNegIvMin", 100 * neg["iv_atm3"].min(), 1)
    put("NotesIvMedian", 100 * b["iv_atm3"].median(), 0)
    high = b[b["iv_atm3"] >= 0.20]
    put("NotesHighVolN", len(high), 0)
    put("NotesHighVolNeg", int((high["gap_c2_pts_pa"] < 0).sum()), 0)
    w = b.loc[b["gap_c2_pts_pa"].idxmin()]
    macros["NotesWorstDate"] = f"{w['date']:%d %b %Y}"
    put("NotesWorstGap", float(w["gap_c2_pts_pa"]), 1)
    put("NotesWorstIv", 100 * float(w["iv_atm3"]), 0)
    put("NotesWorstPCallH", 100 * float(w["p_call1_heston"]), 0)
    put("NotesWorstPCallC", 100 * float(w["p_call1_c2"]), 0)
    put("NotesWorstPLossH", 100 * float(w["p_loss_heston"]), 0)
    put("NotesWorstPLossC", 100 * float(w["p_loss_c2"]), 0)
    gy = pd.read_csv(RES / "gap_by_year.csv").set_index("year")["gap_c2_pts_pa"]
    put("NotesGapTwentyTwenty", float(gy.loc[2020]), 2)
    put("NotesGapTwentyEleven", float(gy.loc[2011]), 2)
    # market check
    for k, tag in (("dates", "Dates"), ("with_quote_100", "QuoteHundred"), ("with_quote_90", "QuoteNinety"),
                   ("inside_range_90", "InsideNinety")):
        put(f"NotesMk{tag}", int(mk[k]), 0)
    put("NotesMkOutsideNinety", int(mk["dates"]) - int(mk["inside_range_90"]), 0)
    for k, tag in (("median_diff_pts_100", "DiffHundred"), ("median_diff_pts_90", "DiffNinety"),
                   ("median_absdiff_pts_100", "AbsDiffHundred"), ("median_absdiff_pts_90", "AbsDiffNinety")):
        put(f"NotesMk{tag}", float(mk[k]), 2)
    # realised
    for k, tag in (("called_t1", "CallOne"), ("called_t2", "CallTwo"), ("called_t3", "CallThree"),
                   ("principal_returned", "Returned"), ("loss", "Loss")):
        put(f"NotesReal{tag}", int(rl.loc[k, "realised"]), 0)
        put(f"NotesExp{tag}", float(rl.loc[k, "heston_expected"]), 1)
    put("NotesRealN", int(rl.loc[["called_t1", "called_t2", "called_t3", "principal_returned", "loss"], "realised"].sum()), 0)
    put("NotesRealWorst", float(rl.loc["worst_loss_paid", "realised"]), 1)
    # latest issue date (term sheet example)
    last = d.iloc[-1]
    lc = c[(c["date"] == last["date"]) & (c["rate"] == BASE_RATE)]
    l0, lf = lc[lc["fee"] == 0].iloc[0], lc[lc["fee"] == 0.0025].iloc[0]
    macros["NotesIssue"] = f"{last['date']:%d %b %Y}"
    for i in (1, 2, 3):
        macros[f"NotesT{['One', 'Two', 'Three'][i - 1]}"] = f"{last[f't{i}']:%d %b %Y}"
        put(f"NotesF{['One', 'Two', 'Three'][i - 1]}", float(last[f"F{i}"]), 2)
        put(f"NotesN{['One', 'Two', 'Three'][i - 1]}Days", int(last[f"n{i}"]), 0)
    put("NotesSZero", float(last["S0"]), 2)
    put("NotesBarrierLevel", 0.9 * float(last["S0"]), 2)
    put("NotesLastM", float(l0["m_heston"]), 3)
    put("NotesLastMSE", float(l0["se_heston"]), 3)
    put("NotesLastPa", 12 * float(l0["m_heston"]), 1)
    put("NotesLastMFee", float(lf["m_heston"]), 3)
    put("NotesLastPaFee", 12 * float(lf["m_heston"]), 1)
    put("NotesLastCTwo", float(l0["m_c2"]), 3)
    put("NotesLastCTwoPa", 12 * float(l0["m_c2"]), 1)
    put("NotesLastGap", float(l0["gap_c2_pts_pa"]), 1)
    put("NotesLastGapBp", float(l0["gap_c2_bp"]), 0)
    for k, tag in (("p_call1", "CallOne"), ("p_call2", "CallTwo"), ("p_call3", "CallThree"), ("p_loss", "Loss")):
        put(f"NotesLastP{tag}", 100 * float(l0[f"{k}_heston"]), 0)
    put("NotesLastPReturned", 100 * (1 - sum(float(l0[f"{k}_heston"]) for k in
                                              ("p_call1", "p_call2", "p_call3", "p_loss"))), 0)
    put("NotesLastIvAtm", 100 * float(l0["iv_atm3"]), 1)
    put("NotesLastIvLow", 100 * float(l0["iv_90_3"]), 1)
    for k, v in (("Kappa", "kappa"), ("Rho", "rho"), ("Xi", "xi")):
        put(f"NotesLast{k}", float(last[v]), 2)
    put("NotesLastVZero", float(last["v0"]), 4)
    put("NotesLastTheta", float(last["theta"]), 4)
    put("NotesLastCallFirstPay", 100 + float(l0["m_heston"]), 2)
    put("NotesLastCallThirdPay", 100 + 3 * float(l0["m_heston"]), 2)
    big = rk[rk["n_pairs"] == rk["n_pairs"].max()].set_index("sensitivity")
    for name, tag in (("delta: +1% NIFTY", "Delta"), ("vega: +1 vol point (sqrt v0, sqrt theta)", "Vega"),
                      ("rho: +0.10", "Rho"), ("rate: +100 bp", "Rate")):
        put(f"NotesRisk{tag}", float(big.loc[name, "change_pts_per_100"]), 3)
        se = float(big.loc[name, "se"])
        macros[f"NotesRisk{tag}SE"] = _fmt(se, 3) if se >= 0.0005 else "below 0.001"
    put("NotesRiskPairs", int(big["n_pairs"].iloc[0]), 0)
    put("NotesRiskIvUp", 100 * (float(rk["iv_atm3_up"].iloc[0]) - float(rk["iv_atm3"].iloc[0])), 2)
    db = pd.read_csv(RES / "delta_barrier.csv")
    put("NotesDeltaSigma", 100 * float(db["sigma"].iloc[0]), 1)
    put("NotesDeltaMaxOne", float(db["delta_1d"].max()), 0)
    put("NotesDeltaMaxFifteen", float(db["delta_15d"].max()), 0)
    # prototype reproduction
    h1 = pc[(pc["case"] == "heston 1") & (pc["model"] == "heston QE")].iloc[0]
    h2 = pc[(pc["case"] == "heston 2") & (pc["model"] == "heston QE")].iloc[0]
    put("NotesProtoOne", h1["value"], 3)
    put("NotesProtoOneSE", h1["se"], 3)
    put("NotesProtoTwo", h2["value"], 3)
    put("NotesProtoTwoSE", h2["se"], 3)
    put("NotesProtoOneTarget", h1["target"], 3)
    put("NotesProtoTwoTarget", h2["target"], 3)
    put("NotesProtoOneZ", h1["z"], 1)
    put("NotesProtoTwoZ", h2["z"], 1)
    dc = pd.read_csv(RES / "discretisation_check.csv").set_index(["case", "scheme"])["m"]
    for case, tag in (("heston 1", "One"), ("heston 2", "Two")):
        put(f"NotesDisc{tag}QEFour", dc[(case, "qe4")], 3)
        put(f"NotesDisc{tag}Euler", dc[(case, "euler1")], 3)
        put(f"NotesDisc{tag}NoCorr", dc[(case, "qe_no_correction")], 3)
        put(f"NotesDisc{tag}EulerEight", dc[(case, "euler8")], 3)
    lines = ["% Generated by python -m heston.run_notes numbers -- do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (REP / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(macros)} macros written")


# ---------------------------------------------------------------------------------------
def stage_dates():
    RES.mkdir(parents=True, exist_ok=True)
    df, dropped = issue_dates(report=True)
    df["r_fred"] = fred_rates(df["date"]).to_numpy()
    df["r_base"] = df["r_fred"].fillna(FALLBACK_RATE)        # rate of the base case on each date
    df["fred_fallback"] = FRED_FILE.exists() & df["r_fred"].isna()
    df.to_csv(RES / "issue_dates.csv", index=False)
    dropped.to_csv(RES / "issue_dates_dropped.csv", index=False)
    print(f"{len(df)} issue dates {df['date'].min().date()} .. {df['date'].max().date()}; dropped:")
    print(dropped[["date", "after_expiry", "n1", "reason"]].to_string(index=False))


STAGES = {"dates": stage_dates, "price": stage_price, "summary": stage_summary, "kappa": stage_kappa,
          "market": stage_market, "realised": stage_realised, "risk": stage_risk, "check": stage_check,
          "disc": stage_disc, "figures": stage_figures, "numbers": stage_numbers}

if __name__ == "__main__":
    RES.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["all"]
    for stage in (list(STAGES) if which == ["all"] else which):
        print(f"--- {stage}", flush=True)
        STAGES[stage]()
