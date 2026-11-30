# Full write-up: https://xfinlink.com/blog/dollar-cost-averaging-survivorship-bias-python
#
# Lump sum vs 12 monthly instalments into every S&P 500 member, one plan per stock per month-end from
# December 2002 to December 2023, on the roster in force at each start and on today's roster traced
# back. Waiting cash earns the total return of SHY (1-3 year Treasuries). A stock that leaves the
# exchange during the year takes its recorded delisting return (an exit with none keeps its last
# price) and the money moves to SHY for good, as do the instalments still to come. Every start
# month counts equally in the averages.
#
# Optional: set XFL_CACHE_DIR=/some/dir to save every API response and replay it later.
import hashlib
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xfinlink as xfl

xfl.set_api_key("YOUR_API_KEY")  # free at https://xfinlink.com/signup

CACHE = os.environ.get("XFL_CACHE_DIR")
if CACHE:
    def _cached(name, fn):
        def wrapper(*args, **kwargs):
            key = hashlib.md5(json.dumps([name, args, kwargs], sort_keys=True, default=str).encode()).hexdigest()
            path = os.path.join(CACHE, f"{name}_{key}.pkl")
            if os.path.exists(path):
                with open(path, "rb") as f:
                    return pickle.load(f)
            out = fn(*args, **kwargs)
            os.makedirs(CACHE, exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(out, f)
            return out
        return wrapper
    for _name in ("index", "prices"):
        setattr(xfl, _name, _cached(_name, getattr(xfl, _name)))

starts = pd.period_range("2002-12", "2023-12", freq="M")
N = 12
ros = {m: xfl.index("sp500", as_of=pd.date_range(m.start_time, m.end_time, freq="B")[-1].strftime("%Y-%m-%d"))
       for m in starts}
today = xfl.index("sp500").dropna(subset=["entity_id"])
now = {int(e) for e in today.entity_id}
ids = sorted({int(e) for r in ros.values() for e in r.entity_id.dropna()} | now)
KW = dict(start="2002-11-01", end="2024-12-31", interval="1mo", fields=["close", "adj_close", "return_daily"])
px = pd.concat([xfl.prices(entity_id=ids[i:i + 100], max_rows=250_000, **KW) for i in range(0, len(ids), 100)],
               ignore_index=True)
px["month"] = pd.to_datetime(px.date).dt.to_period("M")
months = pd.period_range("2002-12", "2024-12", freq="M")
R = px.pivot_table(index="month", columns="entity_id", values="return_daily", aggfunc="first").reindex(months)
C = px.pivot_table(index="month", columns="entity_id", values="close", aggfunc="first").reindex(months)
shy = xfl.prices("SHY", **KW)
cash = shy.assign(month=pd.to_datetime(shy.date).dt.to_period("M")).set_index("month").return_daily.reindex(months)

# Exits: add the recorded delisting return (one exit year per call)
last = R.apply(pd.Series.last_valid_index).dropna()
ended = last[last < months[-1]]
delist = {}
for y, g in ended.groupby(ended.map(lambda p: p.year)):
    d = xfl.prices(entity_id=[int(e) for e in g.index], start=f"{y}-01-01", end="2024-12-31", interval="1mo",
                   fields=["return_daily"])
    delist.update({int(k): v for k, v in (d.attrs["meta"].get("delisting") or {}).items()})
applied = 0
for e, v in delist.items():
    dr = v.get("delisting_return")
    if e in ended.index and dr is not None and not np.isnan(dr):
        m = last[e] if pd.Period(v["event_date"], "M") <= last[e] else last[e] + 1
        R.loc[m, e] = (1 + np.nan_to_num(R.loc[m, e])) * (1 + dr) - 1
        applied += 1


def plans(m, es):  # 12-month growth of $1: all at month-end m, or 1/12 at each of 12 month-ends from m
    i = months.get_loc(m)
    es = [e for e in es if e in C and pd.notna(C[e].iloc[i])]
    g = 1 + R[es].iloc[i + 1:i + 1 + N].to_numpy()
    c = 1 + cash.iloc[i + 1:i + 1 + N].to_numpy()
    off = np.cumsum(np.isnan(g), axis=0) > 0           # first month without a bar, and all after it
    g = np.where(off, c[:, None], g)                   # off the exchange: the money sits in SHY
    stock, wait = np.zeros(len(es)), np.ones(len(es))
    for k in range(N):                                 # instalment k is bought, then month k+1 passes
        buy = wait / (N - k)
        stock, wait = stock + buy, wait - buy
        stock, wait = stock * g[k], wait * c[k]
    return pd.DataFrame({"m": m, "e": es, "lump": g.prod(axis=0), "dca": stock + wait,
                         "gone": off.any(axis=0)})


honest = pd.concat([plans(m, [int(e) for e in ros[m].entity_id.dropna()]) for m in starts], ignore_index=True)
naive = pd.concat([plans(m, sorted(now)) for m in starts], ignore_index=True)


def nw_t(x, lags=12):  # Newey-West t of a monthly mean: the 12-month plans overlap
    x = np.asarray(x) - np.mean(x)
    v = x @ x / len(x) + 2 * sum((1 - j / (lags + 1)) * (x[j:] @ x[:-j]) / len(x) for j in range(1, lags + 1))
    return np.sqrt(len(x)) / np.sqrt(v)


def line(d):  # every start month counts equally
    f = d.assign(gap=d.lump - d.dca, win=d.lump > d.dca, halved=d.lump < .5, halved_dca=d.dca < .5)
    return f.groupby("m")[["lump", "dca", "gap", "win", "halved", "halved_dca", "gone"]].mean().mean()


H, T = line(honest), line(naive)
member_months = sum(len(r) for r in ros.values())
print(f"{len(starts)} start months, {starts[0]} to {starts[-1]}; {member_months:,} roster lines, {len(honest):,} plans in force, "
      f"{len(naive):,} on today's list; {len(ids):,} securities; {applied} delisting returns applied")
print(f"{'':<38}{'in force':>10}{'today':>10}")
for k, lab in (("lump", "Lump sum, mean 12-month return"), ("dca", "12 instalments, mean return"),
               ("gap", "Lump sum minus instalments"), ("win", "Lump sum ends ahead"),
               ("halved", "Lump sum lost more than half"), ("halved_dca", "Instalments lost more than half"),
               ("gone", "Left the exchange within 12 months")):
    h, n = (r[k] - (k in ("lump", "dca")) for r in (H, T))
    print(f"{lab:<38}{h:>10.2%}{n:>10.2%}")
gm = lambda d: (d.lump - d.dca).groupby(d.m).mean()
x = gm(naive) - gm(honest)
print(f"Today's list adds {x.mean()*100:.2f} points to the gap (Newey-West t {x.mean()*nw_t(x):.2f}); "
      f"wider in {(x > 0).sum()} of {len(x)} start months")
for lab, d in (("in force", honest), ("today", naive)):
    g = gm(d)
    print(f"  gap by start month, {lab}: mean {g.mean()*100:.2f}, t {g.mean()*nw_t(g):.2f}")
wm = lambda d: (d.lump > d.dca).groupby(d.m).mean()
w = wm(naive) - wm(honest)
print(f"  lump-sum win rate: today's list higher in {(w > 0).sum()} of {len(w)} start months")
out = honest[~honest.e.isin(now)]
inn = honest[honest.e.isin(now)]
mem = pd.MultiIndex.from_frame(honest[["m", "e"]])
new = naive[~pd.MultiIndex.from_frame(naive[["m", "e"]]).isin(mem)]
print(f"\n{'group':<42}{'plans':>9}{'lump':>9}{'instal.':>9}{'gap':>8}{'win':>8}{'halved':>8}")
for lab, d in (("Members then and on today's list", inn), ("Members then, not on today's list", out),
               ("Not members then, on today's list", new)):
    r = line(d)
    print(f"{lab:<42}{len(d):>9,}{r['lump']-1:>9.2%}{r['dca']-1:>9.2%}{r['gap']*100:>8.2f}{r['win']:>8.1%}{r['halved']:>8.2%}")
print("\nBy calendar year of start month: gap in points (lump-sum win rate)")
for d in (honest, naive):
    d["y"] = d.m.dt.year
for y in sorted(honest.y.unique()):
    a, b = line(honest[honest.y == y]), line(naive[naive.y == y])
    print(f"{y}  in force {a['gap']*100:6.2f} ({a['win']:.0%})   today {b['gap']*100:6.2f} ({b['win']:.0%})")
f5 = lambda d, c: d.groupby("m")[c].quantile(.05).mean() - 1
print(f"5th percentile of outcomes, in force: lump {f5(honest,'lump'):.1%}, instalments {f5(honest,'dca'):.1%}; today {f5(naive,'lump'):.1%}, {f5(naive,'dca'):.1%}")

# ---- Chart
plt.rcParams.update({"figure.facecolor": "#0a0a0a", "axes.facecolor": "#0a0a0a", "text.color": "#e0e0e0",
                     "axes.labelcolor": "#e0e0e0", "xtick.color": "#e0e0e0", "ytick.color": "#e0e0e0",
                     "axes.edgecolor": "#3f3f3f", "font.size": 11})
fig, ax = plt.subplots(figsize=(10, 5))
t = starts.to_timestamp()
ax.axhline(0, color="#3f3f3f", lw=1)
ax.plot(t, gm(naive) * 100, color="#f97316", lw=1.6, label="Today's roster, traced back")
ax.plot(t, gm(honest) * 100, color="#3b82f6", lw=1.6, label="Roster in force")
ax.set_ylabel("Lump sum minus instalments (points)")
ax.set_xlabel("Month the plan starts")
ax.set_title("Dollar-Cost Averaging: Lump Sum Advantage by Roster")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig("dollar-cost-averaging-survivorship-bias-python.png", dpi=150, facecolor="#0a0a0a")
