# Full write-up: https://xfinlink.com/blog/best-and-worst-sp500-stocks-by-year-python
#
# Best and worst S&P 500 stock of every calendar year 1980-2024, chosen from the roster in force on
# the last business day of the previous December, against the same ranking on today's roster traced
# back. A stock's return is its total return while a member: a stock removed during the year counts
# through its last day in the index.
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

Y0, Y1 = 1980, 2024
years = range(Y0, Y1 + 1)
ros = {y: xfl.index("sp500", as_of=pd.date_range(f"{y-1}-12-01", f"{y-1}-12-31", freq="B")[-1].strftime("%Y-%m-%d"))
       for y in years}
today = xfl.index("sp500").dropna(subset=["entity_id"])
ids = sorted(set(pd.concat(list(ros.values()) + [today]).entity_id.astype(int)))
px = pd.concat([xfl.prices(entity_id=ids[i:i + 100], start="1979-12-01", end="2024-12-31", interval="1mo",
                           fields=["close", "adj_close", "return_daily"], max_rows=250_000)
                for i in range(0, len(ids), 100)], ignore_index=True)
px["month"] = pd.to_datetime(px.date).dt.to_period("M")
R = px.pivot_table(index="month", columns="entity_id", values="return_daily", aggfunc="first")
C = px.pivot_table(index="month", columns="entity_id", values="close", aggfunc="first")


def total_return(e, y, last=12):  # compounded monthly total returns, January to month `last`
    r = R[e].reindex(pd.period_range(f"{y}-01", periods=last, freq="M")) if last else pd.Series(dtype=float)
    return (1 + r.dropna()).prod() - 1


# ---- Roster in force: every December member, through year-end or its last day in the index
rows = []
for y in years:
    for x in ros[y].itertuples():
        e, out = int(x.entity_id), x.removed_date if isinstance(x.removed_date, str) else "9999"
        if out < f"{y}-01-01":     # last day in the index was the roster date itself
            continue
        out = out if out <= f"{y}-12-31" else None
        m = int(out[5:7]) if out else 12
        rows.append({"y": y, "e": e, "name": x.entity_name, "out": out, "ret": total_return(e, y, m),
                     "before": total_return(e, y, m - 1) if out else None})
d = pd.DataFrame(rows)
# Leavers near either end of the ranking: replace the exit month with daily returns to the last member day
for y, g in d.groupby("y"):
    hi, lo = g.ret.nlargest(40).min(), g.ret.nsmallest(40).max()
    for i, r in g[g.out.notna()].iterrows():
        if max(r.ret, r.before) >= hi or min(r.ret, r.before) <= lo:
            q = xfl.prices(entity_id=int(r.e), start=r.out[:8] + "01", end=r.out, fields=["close", "return_daily"])
            q = q.return_daily.dropna() if len(q) else pd.Series(dtype=float)
            d.loc[i, "ret"] = (1 + r.before) * (1 + q).prod() - 1

# ---- Today's roster traced back: its stocks with a price the previous December and all year
now = {int(x.entity_id): x for x in today.itertuples()}
t = pd.DataFrame([{"y": y, "e": e, "name": x.entity_name, "ret": total_return(e, y), "added": x.added_date}
                  for y in years for e, x in now.items()
                  if e in R and pd.notna(C[e].get(pd.Period(f"{y-1}-12"))) and
                  R[e].reindex(pd.period_range(f"{y}-01", periods=12, freq="M")).notna().all()])
member = set(zip(d.y, d.e))

out = []
for y in years:
    a, b = d[d.y == y].sort_values("ret"), t[t.y == y].sort_values("ret")
    out.append({"y": y, "bn": a.iloc[-1]["name"], "b": a.iloc[-1].ret, "b_in": a.iloc[-1].e in now, "be": a.iloc[-1].e,
                "wn": a.iloc[0]["name"], "w": a.iloc[0].ret, "w_in": a.iloc[0].e in now, "we": a.iloc[0].e, "w_out": a.iloc[0].out,
                "tbn": b.iloc[-1]["name"], "tb": b.iloc[-1].ret, "tb_mem": (y, b.iloc[-1].e) in member, "tbe": b.iloc[-1].e,
                "twn": b.iloc[0]["name"], "tw": b.iloc[0].ret, "tw_mem": (y, b.iloc[0].e) in member, "twe": b.iloc[0].e,
                "b10": sum(x in now for x in a.tail(10).e), "w10": sum(x in now for x in a.head(10).e)})
s = pd.DataFrame(out).set_index("y")

# ---------------- report ----------------
print(f"{len(ros)} December rosters {Y0-1}-{Y1-1}: {len(d):,} member-years; today's roster traced back: {len(t):,} stock-years; "
      f"{len(ids):,} securities, {len(px):,} monthly bars")
print("+ = in today's index; * = not an index member when the year began\n")
print(f"{'year':>4}  {'best, roster in force':<32}{'':>7}  {'worst, roster in force':<34}{'':>7}  {'best, today list':<27}{'':>8}  {'worst, today list':<27}{'':>7}")
for y, r in s.iterrows():
    print(f"{y:>4}  {r.bn[:29] + (' +' if r.b_in else ''):<32}{r.b:>7.1%}  {r.wn[:31] + (' +' if r.w_in else ''):<34}{r.w:>7.1%}  "
          f"{r.tbn[:24] + ('' if r.tb_mem else ' *'):<27}{r.tb:>8.1%}  {r.twn[:24] + ('' if r.tw_mem else ' *'):<27}{r.tw:>7.1%}")
n = len(s)
print(f"\nBest of the year still in the index today: {s.b_in.sum()} of {n}; worst: {s.w_in.sum()} of {n}")
print(f"  1980-1999 best {s.b_in.loc[:1999].sum()}/20, worst {s.w_in.loc[:1999].sum()}/20; 2000-2024 best {s.b_in.loc[2000:].sum()}/25, worst {s.w_in.loc[2000:].sum()}/25")
print(f"Ten best still in the index: {s.b10.sum()} of {n*10} ({s.b10.sum()/n/10:.0%}); ten worst: {s.w10.sum()} of {n*10} ({s.w10.sum()/n/10:.0%})")
print(f"All member-years still in the index: {d.e.isin(now).mean():.0%}")
print(f"Today's list names the same best stock in {(s.be == s.tbe).sum()} of {n} years and the same worst in {(s.we == s.twe).sum()}")
print(f"Today's-list best was not a member when the year began: {(~s.tb_mem).sum()} of {n}; worst: {(~s.tw_mem).sum()} of {n}")
print(f"Median best: {s.b.median():.1%} in force, {s.tb.median():.1%} today's list; median worst: {s.w.median():.1%} in force, {s.tw.median():.1%} today's list")
print(f"Worst stock down 90% or more: {(s.w <= -.9).sum()} years in force, {(s.tw <= -.9).sum()} today's list; removed in its worst year: {s.w_out.notna().sum()} of {n}")

# ---- Chart
plt.rcParams.update({"figure.facecolor": "#0a0a0a", "axes.facecolor": "#0a0a0a", "text.color": "#e0e0e0",
                     "axes.labelcolor": "#e0e0e0", "xtick.color": "#e0e0e0", "ytick.color": "#e0e0e0",
                     "axes.edgecolor": "#3f3f3f", "font.size": 11})
fig, (p, q) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for ax, real, trace in ((p, s.b, s.tb), (q, s.w, s.tw)):
    k = 1 if ax is p else 100
    ax.vlines(s.index, (1 + real if k == 1 else real * k), (1 + trace if k == 1 else trace * k), color="#3f3f3f", lw=1.2)
    ax.plot(s.index, (1 + real if k == 1 else real * k), "o", color="#3b82f6", ms=5.5, label="Roster in force")
    ax.plot(s.index, (1 + trace if k == 1 else trace * k), "o", color="#f97316", ms=4, label="Today's roster, traced back")
    ax.spines[["top", "right"]].set_visible(False)
p.set_yscale("log")
p.set_yticks([1.5, 2, 5, 10, 25], ["+50%", "+100%", "+400%", "+900%", "+2,400%"])
p.minorticks_off()
p.set_ylabel("Best stock's total return (log)")
p.legend(frameon=False, loc="upper left")
q.set_ylabel("Worst stock's total return (%)")
q.set_xlabel("Calendar year")
p.set_title("Best and Worst S&P 500 Stock Each Year, 1980-2024")
plt.tight_layout()
plt.savefig("best-and-worst-sp500-stocks-by-year-python.png", dpi=150, facecolor="#0a0a0a")
