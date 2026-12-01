# S&P 500 Stocks Under $10: Count by Year, 1979-2025

December 1, 2026 · INDEX-UNIVERSE

Description: How many S&P 500 stocks trade under $10: 73 members at the end of 2008, 51 in 2002, none in 2021, one in 2025. Counts use each year’s roster and traded prices.

Very few S&P 500 stocks trade under $10 now: one of 503 at the end of 2025, against 73 of 500 at the end of 2008 and 51 at the end of 2002. From 1979 to 2012 the year-end count never fell below seven and averaged 22.8; since 2013 it has averaged 3.2. Only 43 of the 274 securities that closed a year as members under $10 are in the index today.

## How many S&P 500 stocks trade under $10?

A share price says nothing about a company's size, because a company chooses how many shares to issue. It still matters in practice: screens exclude stocks under $5 or $10, and a price that falls there from $40 records a large loss.

Two shortcuts give the wrong history. Starting from today's member list removes the companies that fell and left, which is survivorship bias. Reading the split-adjusted price replaces the quote of the day with one restated for every later split: Apple closed 1999 at $102.81, and its adjusted price for that session is $0.92. The first usually lowers the count and the second raises it, so each needs its own fix.

## Counting 47 year-end rosters at the price that traded

1. Rosters: members on the last business day of each December 1979-2025 from `xfl.index("sp500", as_of=...)`, as listed under [historical S&P 500 constituents](/historical-sp500-constituents). Each share line counts once. Eight members of December 1983, seven of them from the AT&T break-up, have a first price bar early in 1984 and drop out of that year.
2. Prices: the last close of the December bar, both as traded (`close`) and restated for later splits, stock dividends and spin-offs (`adj_close`); the [price fields reference](/docs/price-fields) defines both.
3. Comparison: today's roster (1 December 2026), each stock counted in every year it has a price.
4. Outcome: whether the same share line is on the roster five Decembers later. Leavers include acquired companies as well as demoted and failed ones.

As a check, the method was run on one day in the financial crisis. It finds 101 members under $10 at the close of 19 November 2008; a [Dollars & Sense post of 20 November 2008](https://www.dollarsandsense.org/s-p-314/), citing Reuters, gives the same 101.

## Code

```python
import pandas as pd
import xfinlink as xfl

xfl.set_api_key("YOUR_API_KEY")  # free at https://xfinlink.com/signup

years = range(1979, 2026)
ros = {y: xfl.index("sp500", as_of=pd.date_range(f"{y}-12-01", f"{y}-12-31", freq="B")[-1].strftime("%Y-%m-%d"))
       for y in years}
today = xfl.index("sp500").dropna(subset=["entity_id"])
now = set(today.entity_id.astype(int))
ids = sorted(set(pd.concat(list(ros.values()) + [today]).entity_id.astype(int)))

# December bar: close is the last traded price of the year, adj_close the same price restated for later splits
px = pd.concat([xfl.prices(entity_id=ids[i:i + 100], start="1979-12-01", end="2025-12-31", interval="1mo",
                           fields=["close", "adj_close"], max_rows=250_000)
                for i in range(0, len(ids), 100)], ignore_index=True)
px["date"] = pd.to_datetime(px.date)
px = px[px.date.dt.month == 12].assign(y=lambda x: x.date.dt.year)
d = (pd.concat([r.assign(y=y) for y, r in ros.items()]).astype({"entity_id": int})
     .merge(px[["entity_id", "y", "close", "adj_close"]], on=["entity_id", "y"], how="left").dropna(subset=["close"]))
t = px[px.entity_id.isin(now)].dropna(subset=["close"])   # today's roster traced back

on = {y: set(r.entity_id.astype(int)) for y, r in ros.items()}
for y, g in d.groupby("y"):
    low, tr = g[g.close < 10], t[t.y == y]
    print(y, len(g), "under $10:", len(low), "of them in the index today:", low.entity_id.isin(now).sum(),
          f"median ${g.close.median():.2f}", "adj_close under $10:", (g.adj_close < 10).sum(),
          "| today's roster:", len(tr), "adj_close under $10:", (tr.adj_close < 10).sum())

f = d[d.y + 5 <= 2025].copy()      # still on the roster five Decembers later?
f["stay"] = [e in on[y + 5] for y, e in zip(f.y, f.entity_id)]
print(f.groupby(f.close < 10).stay.mean())
```

Full script with formatting and visualisation: [sp500-stocks-under-10-dollars-by-year-python.py](https://github.com/xfinlink/xfinlink-examples/blob/main/scripts/index-universe/sp500-stocks-under-10-dollars-by-year-python.py)

## Output

![Top panel: S&P 500 members closing each year under $10, 1979 to 2025, split by whether they are in the index today; the bars reach 44 in 1990, 51 in 2002 and 73 in 2008, stay below ten from 2013 and reach zero in 2021. Bottom panel: median share price on the roster in force, $26 to $45 until 2012 and $136 in 2025, against today's roster on split-adjusted prices, which starts at $1.96 in 1979](https://xfinlink.com/blog-images/sp500-stocks-under-10-dollars-by-year-python.png)

```
47 December rosters 1979-2025, 1,564 securities, 23,540 member-years priced (8 members of December 1983 with a first bar early the next year left out)

        ---- roster in force, price as traded -----   -- adj_close --  --- today's roster traced back ---
year  members  <$5  <$10  in index  $100+   median    members <$10    stocks  <$10  adj<$10  adj median
1979      500    3    26         0      2    28.56             251       167     4      154        1.96
1980      500    6    23         0      9    31.94             221       174     5      157        2.51
1981      500    7    20         0      2    29.00             234       177     5      162        2.32
1982      500    5    19         0      6    32.69             226       179     2      161        2.97
1983      492    1    15         0      9    36.06             199       192     6      162        3.44
1984      500    5    26         0      5    33.56             219       199    13      169        3.50
1985      500    8    25         0     17    38.50             197       206     7      164        4.49
1986      500   11    30         0     16    36.88             192       214    11      164        4.64
1987      500   11    35         3      8    30.00             203       221    22      174        4.50
1988      500    7    30         2      9    31.81             185       224    18      167        4.99
1989      500   10    19         1     14    35.94             164       230    18      161        5.95
1990      500   21    44         3      7    29.31             199       233    25      165        5.35
1991      500    5    27         0     14    36.50             146       243     8      152        7.32
1992      500    6    19         0     11    36.25             132       250    11      142        8.04
1993      500    1    19         0     13    37.12             108       265    12      142        9.25
1994      500    3    16         0      7    33.25             107       275    13      151        8.65
1995      500    1    12         0     12    40.00              81       291     7      123       12.07
1996      500    1    12         1     19    42.69              70       296     6      109       13.72
1997      500    3     7         0     27    45.22              50       312     6      104       16.69
1998      500    1     8         0     19    43.62              42       322     8       80       18.07
1999      500    0    13         1     27    39.97              45       335    13       89       19.56
2000      500    2    11         1     12    39.94              38       345    15       82       22.81
2001      500    5    16         2      6    36.03              41       358    14       76       20.91
2002      500   21    51        12      2    28.70              78       364    37      108       16.34
2003      500    9    24         6      5    36.92              36       364    15       63       22.93
2004      500    8    22         2      9    41.62              27       375    12       49       27.00
2005      500    9    22         3     13    41.48              25       382    10       49       28.73
2006      500    2    12         1     18    45.48              18       388     6       38       32.99
2007      500    3    15         3     25    43.98              25       400     7       40       33.62
2008      500   28    73        25      6    26.18              87       404    46       85       21.89
2009      500    7    26         9     16    35.22              39       408    19       53       27.95
2010      500    2    19         9     29    41.59              31       418    13       40       32.86
2011      500    2    23        11     33    40.22              34       425    18       41       32.02
2012      500    2    17         8     43    44.50              29       432    14       37       37.17
2013      500    1     5         2     81    57.05              13       442     5       21       49.33
2014      502    0     5         0    115    65.48              11       448     1       14       54.66
2015      504    2     9         4    104    60.04              15       455     7       19       54.48
2016      505    1     4         0    133    67.95               6       457     0       10       62.05
2017      505    1     1         0    181    76.83               3       463     0        5       69.51
2018      505    0     4         2    161    71.34               7       469     5        8       66.76
2019      505    0     1         1    231    91.21               4       476     2        4       85.04
2020      505    0     4         1    247    97.76               5       483     1        2       92.43
2021      505    0     0         0    293   119.92               1       489     0        1      112.98
2022      503    0     3         1    258   101.53               4       490     4        5       93.47
2023      503    0     1         1    280   116.89               1       493     1        0      109.02
2024      503    0     3         2    291   119.45               3       497     2        1      120.35
2025      503    0     1         1    309   136.07               0       500     1        0      136.19

Under $10: 817 member-years, 274 securities, 43 of them in the index today; a year on average 1979-1999 21.2, 2000-2012 25.5, 2013-2025 3.2
Members whose adj_close reads under $10, all years: 3,852 member-years against 817 as traded
2008-11-19: 101 of 500 members under $10, 35 under $5

Still on the roster five years later, December 1979-2020
  under $5     221 member-years  38.9%
  $5-10        588 member-years  49.0%
  $10-20     2,403 member-years  67.2%
  $20-50    10,349 member-years  78.4%
  $50-100    5,739 member-years  85.0%
  $100+      1,723 member-years  86.7%
  under $10 46.2%, $10 or more 79.6%; mean of yearly gaps 38.4 points, under $10 lower in 41 of 42 years

December 2008, under $10 (73); + = in the index today
  ETFC 1.15, THC 1.15, AIG+ 1.57, NCC 1.81, S 1.83, DYN 2.00, AMD+ 2.16, F+ 2.29, MU+ 2.64
  GNW 2.83, ODP 2.98, SOV 2.98, GM 3.20, ACAS 3.24, LSI 3.29, Q 3.64, JDSU 3.65, XL 3.70
  JAVA 3.82, NOVL 3.89, IPG 3.96, MBI 4.07, TLAB 4.12, TER+ 4.22, CBG+ 4.32, MOT+ 4.43, CIT 4.54
  DDR 4.88, WB 5.54, JNY 5.86, GT 5.97, CVG 6.41, WYN 6.55, EK 6.58, CIEN+ 6.70, C+ 6.71
  JBL+ 6.75, CPWR 6.75, DHI+ 7.07, NYT 7.33, HST+ 7.57, HBAN+ 7.66, BSX+ 7.74, EP 7.83, RF+ 7.96
  XRX 7.97, GCI 8.00, JNS 8.03, NVDA+ 8.07, CBS 8.19, AES+ 8.24, EXPE+ 8.24, FITB+ 8.26, KEY+ 8.52
  LUV+ 8.62, MTW 8.66, LEN+ 8.67, FTR 8.74, TSN+ 8.76, TIE 8.81, SLM 8.90, NWSA 9.09, WIN 9.20
  AKS 9.32, WFMI 9.44, SBUX+ 9.46, GLW+ 9.53, DFS 9.53, SNDK 9.60, NWL 9.78, SLE 9.79, AN 9.88
  MYL 9.89
```

## Single-digit prices peaked in 2008 and nearly vanished after 2012

The counts peak in or just after bear markets (44 in 1990, 51 in 2002, 73 in 2008), then fall as prices recover or the companies leave. The median member closed between $26.18 and $45.48 in every year from 1979 to 2012, passed $50 in 2013 and $100 in 2021, and stood at $136.07 in 2025. Weld, Michaely, Thaler and Benartzi ([Journal of Economic Perspectives, 2009](https://ideas.repec.org/a/aea/jecper/v23y2009i2p121-42.html)) described a similar constancy: New York Stock Exchange shares averaged about $35 from the Great Depression on, held there by stock splits. [A year-by-year count of S&P 500 stock splits](/blog/sp500-stock-splits-by-year-python) covers that habit among index members.

A low price also marked members on the way out. Of the member-years under $10, 46.2% were still on the roster five years later, against 79.6% at $10 or more; the low-priced group stayed less often in 41 of 42 starting years. The rate rises through every price band, from 38.9% under $5 to 86.7% at $100 and above. None of the 184 member-years under $10 from 1979 to 1986 belongs to a stock in the index today. For 2008 the survivors are 25 of 73, among them NVIDIA ($8.07), Starbucks ($9.46) and Ford ($2.29); National City, the old General Motors and Wachovia are in the other 48.

The adjusted price errs far more than the roster. On `adj_close`, 251 of the 500 members of 1979 read below $10, against 26 as traded, and over all years the count is 3,852 member-years instead of 817. Today's roster on adjusted prices puts 154 of its 167 stocks trading in 1979 under $10, with a median of $1.96. Reverse splits work the other way: Amcor, the one member under $10 at the end of 2025, closed at $8.34 and now reads $41.70 in `adj_close`.

## Setting a minimum-price rule on past rosters

A $10 floor has removed between zero and four S&P 500 stocks at each year-end since 2016, but it removed 10% of members in 2002 and 15% in 2008, when the group held future leaders beside future failures. A backtest should apply the floor to `close` on the roster of that date. Applied to `adj_close`, it would discard half of the 1979 index, although 225 of those 251 stocks were quoted at $10 or more that day; [a test of split-adjusted prices in a backtest](/blog/lookahead-bias-split-adjusted-prices-python) examines that error as a trading rule.

The exit rates describe companies that had already fallen; they do not show that a low quote causes removal, and a company can change its quote overnight with a reverse split. Market value is harder to restate, and [a ranking of S&P 500 removals by market value](/blog/sp500-removals-market-cap-at-removal-python) takes up that measure.

*Built with [xfinlink](https://xfinlink.com) — free financial data API for Python. `pip install -U xfinlink`*
