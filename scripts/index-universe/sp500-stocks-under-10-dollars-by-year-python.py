# Full write-up: https://xfinlink.com/blog/sp500-stocks-under-10-dollars-by-year-python
#
# How many S&P 500 members closed each year under $10, 1979-2025, on the roster in force that day and
# the price that traded, against today's roster traced back on split-adjusted prices.
#
# Optional: set XFL_CACHE_DIR=/some/dir to save every API response and replay it later.
import hashlib
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

Y0, Y1, LIMIT = 1979, 2025, 10
years = range(Y0, Y1 + 1)
ros = {y: xfl.index("sp500", as_of=pd.date_range(f"{y}-12-01", f"{y}-12-31", freq="B")[-1].strftime("%Y-%m-%d"))
       for y in years}
today = xfl.index("sp500").dropna(subset=["entity_id"])
now = set(today.entity_id.astype(int))
ids = sorted(set(pd.concat(list(ros.values()) + [today]).entity_id.astype(int)))

# December bar: `close` is the last traded price of the year, `adj_close` the same price restated for later splits
px = pd.concat([xfl.prices(entity_id=ids[i:i + 100], start=f"{Y0}-12-01", end=f"{Y1}-12-31", interval="1mo",
                           fields=["close", "adj_close"], max_rows=250_000)
                for i in range(0, len(ids), 100)], ignore_index=True)
px["date"] = pd.to_datetime(px.date)
px = px[px.date.dt.month == 12].assign(y=lambda x: x.date.dt.year)
d = (pd.concat([r.assign(y=y) for y, r in ros.items()]).astype({"entity_id": int})
     .merge(px[["entity_id", "y", "close", "adj_close"]], on=["entity_id", "y"], how="left"))
unpriced = d[d.close.isna()]
d = d.dropna(subset=["close"])
t = px[px.entity_id.isin(now)].dropna(subset=["close"])     # today's roster, every year it has a price

low = d[d.close < LIMIT]
s = pd.DataFrame({"n": d.groupby("y").size(), "u5": d[d.close < 5].groupby("y").size(), "u10": low.groupby("y").size(),
                  "still": low[low.entity_id.isin(now)].groupby("y").size(), "med": d.groupby("y").close.median(),
                  "u100": d[d.close >= 100].groupby("y").size(), "adj10": d[d.adj_close < LIMIT].groupby("y").size(),
                  "tn": t.groupby("y").size(), "t10": t[t.close < LIMIT].groupby("y").size(),
                  "tadj10": t[t.adj_close < LIMIT].groupby("y").size(), "tmed": t.groupby("y").adj_close.median()}).fillna(0)

# ---- Five years later: is the member still on the roster?
K = 5
on = {y: set(r.entity_id.astype(int)) for y, r in ros.items()}
f = d[d.y + K <= Y1].copy()
f["stay"] = [e in on[y + K] for y, e in zip(f.y, f.entity_id)]
bands = [0, 5, 10, 20, 50, 100, 1e9]
f["band"] = pd.cut(f.close, bands, right=False, labels=["under $5", "$5-10", "$10-20", "$20-50", "$50-100", "$100+"])
tab = f.groupby("band", observed=True).stay.agg(["size", "mean"])
f["lo"] = f.close < LIMIT
by = f.groupby(["y", "lo"]).stay.mean().unstack().dropna()

# ---- One autumn 2008 session, for comparison with a press count of that week
r = xfl.index("sp500", as_of="2008-11-19").entity_id.astype(int).tolist()
nov = pd.concat([xfl.prices(entity_id=r[i:i + 100], start="2008-11-19", end="2008-11-19", fields=["close"])
                 for i in range(0, len(r), 100)])

# ---------------- report ----------------
print(f"{len(ros)} December rosters {Y0}-{Y1}, {len(ids):,} securities, {len(d):,} member-years priced "
      f"({len(unpriced)} members of December {', '.join(str(y) for y in sorted(unpriced.y.unique()))} with a first bar early the next year left out)")
print("\n        ---- roster in force, price as traded -----   -- adj_close --  --- today's roster traced back ---")
print("year  members  <$5  <$10  in index  $100+   median    members <$10    stocks  <$10  adj<$10  adj median")
for y, x in s.iterrows():
    print(f"{y}  {x.n:>7.0f} {x.u5:>4.0f} {x.u10:>5.0f}  {x.still:>8.0f}  {x.u100:>5.0f}  {x.med:>7.2f}  {x.adj10:>14.0f}  "
          f"{x.tn:>8.0f} {x.t10:>5.0f} {x.tadj10:>8.0f}  {x.tmed:>10.2f}")
print(f"\nUnder $10: {len(low):,} member-years, {low.entity_id.nunique()} securities, {low[low.entity_id.isin(now)].entity_id.nunique()} of them in the index today; "
      f"a year on average 1979-1999 {s.u10.loc[:1999].mean():.1f}, 2000-2012 {s.u10.loc[2000:2012].mean():.1f}, 2013-2025 {s.u10.loc[2013:].mean():.1f}")
print(f"Members whose adj_close reads under $10, all years: {s.adj10.sum():,.0f} member-years against {s.u10.sum():,.0f} as traded")
print(f"2008-11-19: {(nov.close < 10).sum()} of {len(nov)} members under $10, {(nov.close < 5).sum()} under $5")
print(f"\nStill on the roster five years later, December {Y0}-{Y1 - K}")
for b, x in tab.iterrows():
    print(f"  {b:<9} {x['size']:>6,.0f} member-years  {x['mean']:.1%}")
g = f.groupby("lo").stay.mean()
print(f"  under $10 {g[True]:.1%}, $10 or more {g[False]:.1%}; mean of yearly gaps {(by[False] - by[True]).mean() * 100:.1f} points, "
      f"under $10 lower in {(by[True] < by[False]).sum()} of {len(by)} years")
x8 = low[low.y == 2008].sort_values("close")
print(f"\nDecember 2008, under $10 ({len(x8)}); + = in the index today")
names = [f"{r.ticker}{'+' if r.entity_id in now else ''} {r.close:.2f}" for r in x8.itertuples()]
for i in range(0, len(names), 9):
    print("  " + ", ".join(names[i:i + 9]))

# ---- Chart
plt.rcParams.update({"figure.facecolor": "#0a0a0a", "axes.facecolor": "#0a0a0a", "text.color": "#e0e0e0",
                     "axes.labelcolor": "#e0e0e0", "xtick.color": "#e0e0e0", "ytick.color": "#e0e0e0",
                     "axes.edgecolor": "#3f3f3f", "font.size": 11})
fig, (p, q) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
p.bar(s.index, s.still, color="#f97316", label="In the index today")
p.bar(s.index, s.u10 - s.still, bottom=s.still, color="#3b82f6", label="No longer in the index")
p.set_ylabel("Members under $10")
p.legend(frameon=False, loc="upper left")
p.set_title("S&P 500 Stocks Under $10 at Each Year-End, 1979-2025")
q.plot(s.index, s.med, color="#3b82f6", lw=2, label="Roster in force, as traded")
q.plot(s.index, s.tmed, color="#f97316", lw=2, label="Today's roster, split-adjusted")
q.set_yscale("log")
q.set_yticks([2, 5, 10, 20, 50, 100], ["$2", "$5", "$10", "$20", "$50", "$100"])
q.minorticks_off()
q.set_ylabel("Median share price (log)")
q.set_xlabel("December")
q.legend(frameon=False, loc="lower right")
for ax in (p, q):
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("sp500-stocks-under-10-dollars-by-year-python.png", dpi=150, facecolor="#0a0a0a")
