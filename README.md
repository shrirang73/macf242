# Heston and rough Heston option pricing and hedging on NIFTY (MAC F244)

Final report: `report/final_report.pdf` (source `report/final_report.tex`, amsart course template).
An earlier single-experiment version is `report/report.pdf`.

## Contents
| Folder | What |
|---|---|
| `heston/` | Python code (Experiment B: daily Heston calibration, one-day-ahead pricing, hedging traded calls) |
| `tests/` | 16 tests (`python -m pytest tests -q`) |
| `data/raw/bhavcopy/` | NSE F&O bhavcopy, NIFTY rows, 2010-07-19 .. 2026-10-21, one gzipped CSV per day (+ `MANIFEST.jsonl`). The daily files (504 MB) are not on GitHub; `MANIFEST.jsonl` lists them, and they are in the submission zip. The cleaned chains in `data/chains.csv.gz` are enough to rerun everything from calibration on. |
| `data/inputs/` | NIFTY 50 closes, India VIX, causal regime labels (from our earlier project) |
| `data/chains.csv.gz`, `data/futures.csv.gz` | cleaned option chains and futures closes |
| `results/` | calibrated parameters (`params.csv`), pricing errors (`oos.csv.gz`), hedging errors (`hedge.csv.gz`, `hedge_paired.csv`) |
| `report/` | reports, `numbers.tex` (generated macros), `tables/`, `figures/` (PDF), `figures_png/` |
| `demo/` | interactive demo `hedged_desk.html` (open in any browser with internet, for the chart library): run a hedged option-selling desk on the real data with your own capital, leverage, hedge and costs; built by `python -m heston.demo_data` from `template.html` |
| `rough_heston/` | time-series / rough Heston code (Experiment A), unmodified zip, and `verification/`: outputs of a full re-run of that code (19 Nov 2026, 69 tests pass) used to check every Experiment A number in the report |

## What the code does
| Module | Stage |
|---|---|
| `heston/pricer.py`, `heston/calib.py` | Heston Fourier pricer (checked against Monte Carlo and an independent implementation); daily calibration |
| `heston/data.py` | option chains from the raw bhavcopy |
| `heston/oos.py` | one-day-ahead pricing test (Heston vs Black-Scholes benchmarks) |
| `heston/hedge.py`, `heston/analyse_hedge.py` | delta-hedging backtest of traded calls; paired block-bootstrap tests by period and event |
| `heston/simulate.py` | simulated Heston world: how much the minimum-variance hedge gains when the model is true |
| `heston/strategy.py` | trading demo: selling hedged ATM calls (volatility risk premium) with costs and a VIX risk rule |
| `heston/report_assets.py` | every number, table and figure used by the reports |

## Reproduce everything (Python 3.13+, numpy, scipy, pandas, matplotlib; about 45 minutes)
`./run_all.sh` runs all the steps below in order (set `PY=` to your Python).
```
python -m pytest tests -q
python -m heston.data                       # chains + futures from data/raw (a few minutes)
python -m heston.run_calibration --workers 5   # daily calibration (~5-10 min)
python -m heston.oos                        # one-day-ahead pricing errors
python -m heston.hedge                      # hedging backtest
python -m heston.analyse_hedge              # paired block-bootstrap tables
python -m heston.simulate                   # simulated Heston world (~20 min)
python -m heston.report_assets              # strategy backtest + numbers.tex, tables, figures
python -m heston.demo_data                  # interactive demo page (demo/hedged_desk.html)
cd report && pdflatex final_report && pdflatex final_report
```
All Experiment B numbers in the report come from `report/numbers.tex` (generated).
Experiment A numbers are transcribed from the Experiment A outputs into
`report/timeseries_numbers.tex`, `report/tables/ts_pricing.tex` and `report/tables/ts_hedging.tex`;
to regenerate them run the Experiment A code (see `rough_heston/`, its README).

## Data sources
NSE India F&O bhavcopy archives (nsearchives.nseindia.com); NIFTY 50 history (niftyindices.com);
India VIX (NSE, Yahoo Finance series checked against NSE).

## Extension (my own later work, not part of the group course project): a NIFTY autocallable note
**Question.** How much does ignoring the volatility skew misprice the fair coupon of a three-month NIFTY
autocallable note? Notional 100, S0 = NIFTY close on the issue date, observations at the next three monthly
expiries: the first time NIFTY is at or above S0 the note pays 100 + i·m and ends; if never called it pays 100
at the third expiry, or 100·S(t3)/S0 if NIFTY is below 90% of S0 (barrier observed at t3 only).

**Method.** Fair monthly coupon m = 100(1 − fee − A0)/A1 (A0 = PV of principal, A1 = PV of the coupon count),
no root-finding. Forwards are the same-expiry futures closes, so no carry assumption is needed. Heston with
each day's calibrated parameters (`results/params.csv`) is simulated with Andersen's QE scheme (daily steps,
martingale correction, 200,000 antithetic pairs, fixed seed); three no-skew lognormal comparators are priced
by nested Gauss-Legendre quadrature. The main comparator matches Heston's at-the-money vol on each observation
date, so the gap isolates the skew. Discounting: India 3-month interbank rate (FRED
INDIR3TIB01STM, a proxy; the last completed month before each issue date; 6% assumed for the 17 dates before the series
starts), with flat 4%, 6% and 8% shown.

| File | What |
|---|---|
| `heston/notes.py` | note terms, QE and Euler simulation, fair coupon and its standard error, lognormal quadrature, closed forms, fixed-kappa refit |
| `heston/run_notes.py` | the study: `python -m heston.run_notes all` (about an hour, 5 processes; stages can be run one at a time, see the module docstring) |
| `tests/test_notes.py` | 18 checks (34 with the project's original 16), including the prototype targets (flat vol, Heston cases, closed form without autocall). With one million pairs the two Heston cases sit slightly above the prototype values (`prototype_check.csv`, `discretisation_check.csv`; discussed in the explainer) |
| `results/notes/` | `issue_dates.csv`, `coupons.csv` (every note, model, rate and fee), `summary.csv`, `model_risk.csv`, `market_check*.csv`, `realised*.csv`, `risk_latest.csv`, `delta_barrier.csv`, `prototype_check.csv` |
| `report/notes/` | `term_sheet.pdf` (one page), `explainer.pdf`, `figures/`, `numbers.tex` (generated macros) |

**Extra data source.** OECD, India 3-month interbank rate, via FRED (`data/inputs/fred_INDIR3TIB01STM.csv`, source
note beside it).

**Result** (195 issue dates, 2010-07-30 to 2026-09-30, interbank rate, no fee; `results/notes/summary.csv`). Median
fair coupon 21.9% a year under Heston against 19.5% with no skew. The median gap is 1.72 points a year (about 14 bp of
notional), quartiles 1.10 to 2.14, positive on 89% of dates, block-bootstrap 95% interval for the median 1.48 to 1.84;
2.05, 1.76 and 1.53 at flat rates of 4%, 6% and 8%. The gap turns negative when volatility is high (extreme: March
2020). Model risk (`model_risk.csv`): refitting with kappa fixed at 3, 6 and 15 gives similar option fits but median
gaps of 3.22, 2.51 and 1.77 points: the direction is firmer than the size.

**Limits.** Issuer credit and funding spread ignored; closing prices; no transaction costs; proxy discount rate;
kappa not identified by the option quotes; the 90% strike is outside the calibrated range on some dates;
Heston is only one skew model.
