"""Rebuild data/ from the pinned public repositories. Usage: python prepare.py <folder with the clones>."""
import sys
from pathlib import Path
import pandas as pd

PINS = {  # repo folder -> commit used for the shipped data/
    "nsedata": "github.com/AdityaThorat94/NSEDATA4ME branch data @ fcb37141b8296f3b4b6dcac129064884ecb4ae1d",
    "india-index-pit-universe": "github.com/marketcalls/india-index-pit-universe @ 10bd1e25f93327b8b2d5f199ffcdc23bfe4c9b97",
    "nse-quant-lab": "github.com/Harshrathore-debug/nse-quant-lab @ ac516542461fd30873752d5803c6a23b6b240423",
}
SECTORS = ["NIFTYPSUBANK", "NIFTYPVTBANK", "NIFTYFINSERV", "NIFTYIT", "NIFTYPHARMA", "NIFTYHEALTHCARE", "NIFTYAUTO",
           "NIFTYFMCG", "NIFTYMETAL", "NIFTYOILGAS", "NIFTYPOWER", "NIFTYCEMENT", "NIFTYCAPGOODS", "NIFTYCHEMICALS",
           "NIFTYTELECOM", "NIFTYREALTY", "NIFTYCONSRDURBL", "NIFTYCONSTRUCT"]


def main(src: Path):
    out = Path(__file__).parent / "data"
    store, pit = src / "nsedata/data", src / "india-index-pit-universe"
    sm = pd.read_parquet(store / "symbol_master.parquet")
    sm = sm[~sm.is_sme].fillna({"previous_isins": "", "isin": ""})
    by_isin, by_sym = {}, {}
    for r in sm.itertuples():
        for i in [r.isin, *str(r.previous_isins).replace("|", ",").split(",")]:
            if i.strip():
                by_isin.setdefault(i.strip(), r.key)
        by_sym[r.symbol] = r.key

    mem = pd.read_parquet(pit / "broad/snapshots/NIFTY100.parquet")
    mem = mem[~mem.is_extra].copy()
    mem["sid"] = [by_isin.get(i) or by_sym.get(c) or by_sym.get(s) for i, c, s in zip(mem["isin"], mem.current_symbol, mem.symbol)]
    missing = sorted(mem[mem.sid.isna()].current_symbol.unique())

    sector = {}  # (month, current symbol) -> first matching sector index
    for name in SECTORS:
        f = next(pit.glob(f"*/snapshots/{name}.parquet"), None)
        if f:
            for d, c in pd.read_parquet(f)[["date", "current_symbol"]].itertuples(index=False):
                sector.setdefault((d, c), name)
    mem["sector"] = [sector.get((d, c), "OTHER") for d, c in zip(mem.date, mem.current_symbol)]
    mem = mem.dropna(subset=["sid"])[["date", "sid", "sector"]].drop_duplicates(["date", "sid"])

    frames = []
    for sid in sorted(mem.sid.unique()):
        d = pd.read_parquet(store / f"store/{sid.lower()}.parquet", columns=["date", "close", "adj_factor", "turnover"])
        d = d[d.date >= "2013-01-01"]
        frames.append(pd.DataFrame({"date": d.date, "sid": sid, "close": d.close / d.adj_factor, "turnover": d.turnover}))
    px = pd.concat(frames).drop_duplicates(["date", "sid"]).sort_values(["sid", "date"]).reset_index(drop=True)

    # Demergers show as price crashes. Scale earlier prices so the ex-date return is zero.
    # shortcut: assumes the spun-off shares equal the price drop; use their listing price for better accuracy.
    act = pd.read_parquet(store / "actions/actions.parquet")
    act = act[act.purpose.fillna("").str.contains("demerg|arrangement|spin", case=False)]
    fixed = []
    for sid, ex in act[["key", "ex_date"]].drop_duplicates().itertuples(index=False):
        rows = px.index[px.sid == sid]
        hit = rows[px.date[rows] == ex]
        if len(hit) and hit[0] > rows[0]:
            ratio = px.close[hit[0]] / px.close[hit[0] - 1]
            if ratio < 0.96:
                px.loc[rows[rows < hit[0]], "close"] *= ratio
                fixed.append(f"{sid} {ex.date()} ({ratio - 1:+.0%})")

    idx = pd.read_parquet(store / "indices/nifty_100.parquet")
    old = pd.read_parquet(store / "indices/cnx_100.parquet")
    idx = pd.concat([old, idx]).drop_duplicates("date", keep="last").sort_values("date")
    idx[["date", "close"]].to_csv(out / "benchmark.csv", index=False)
    ew = pd.concat([pd.read_parquet(store / f"indices/{n}_equal_weight.parquet") for n in ["cnx_100", "nifty100"]])
    ew.drop_duplicates("date", keep="last").sort_values("date")[["date", "close"]].to_csv(out / "benchmark_ew.csv", index=False)
    rf = pd.read_csv(src / "nse-quant-lab/data/raw/nifty 1d rate index.csv", parse_dates=["Date"])
    rf[["Date", "Close"]].rename(columns=str.lower).to_csv(out / "rate_index.csv", index=False)
    px.to_parquet(out / "prices.parquet", index=False)
    mem.to_csv(out / "membership.csv", index=False)
    (out / "SOURCES.md").write_text("# Data sources\n\n" + "".join(f"- {v}\n" for v in PINS.values()) +
        f"\nMembers with no price file: {missing or 'none'}\n\nPrices are NSE end-of-day data, adjusted for splits and "
        "bonuses, not for dividends.\n\n" + f"Demerger days neutralised: {', '.join(sorted(fixed))}.\n\n" + "Research use only. Check each source's licence before redistributing.\n")
    print("securities", px.sid.nunique(), "rows", len(px), "unmapped", missing, "months", mem.date.nunique())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
