"""Season-by-season data coverage, printed as Markdown. Counting only: no results analysis.

usage: python3 scripts/coverage_report.py [DOWNLOADS_FOLDER]

Table 1 reads data/v1/processed/core and data/v1/raw. Table 2 is printed only when DOWNLOADS_FOLDER holds
nflverse-data release files that the project does not ingest (names as published). An optional
DOWNLOADS_FOLDER/headers.tsv (file, tag, status, last_modified, bytes) adds a Last-Modified list.
The script does not use the network.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data" / "v1"
CORE, RAW = ROOT / "processed" / "core", ROOT / "raw"
SEASONS = range(1999, 2027)


def core(name, cols):
    return pd.read_csv(CORE / f"{name}.csv.gz", usecols=cols, keep_default_na=False, na_values=[""],
                       low_memory=False)


def md(rows):
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def truthy(s):
    return s.astype(str).str.lower() == "true"


def table1():
    g = core("dim_game", ["game_id", "season", "game_type", "is_played", "has_pbp", "has_snaps", "overtime",
                          "neutral_site", "kickoff_estimated", "roof", "temp", "wind", "home_qb_id",
                          "away_qb_id"])
    for c in ["is_played", "has_pbp", "has_snaps", "overtime", "neutral_site", "kickoff_estimated"]:
        g[c] = truthy(g[c])
    inj = core("injury_coverage", ["game_id", "season", "status"]).merge(g[["game_id", "is_played"]],
                                                                          on="game_id")
    dc = core("depth_chart", ["season", "regime"]).drop_duplicates()
    lines = pd.read_csv(RAW / "games" / "games.csv", low_memory=False,
                        usecols=["season", "spread_line", "home_moneyline", "away_moneyline", "total_line"])
    rows = []
    for s in SEASONS:
        x = g[g.season == s]
        p = x[x.is_played]
        indoor = p.roof.isin(["dome", "closed"])
        out = p[~indoor]
        i = inj[inj.season == s]
        m = lines[lines.season == s]
        regimes = sorted(dc[dc.season == s].regime)
        if i.empty:
            injury = "no source"
        else:
            miss = i.status == "no_report_rows"
            injury = (f"{(i.status == 'timed').sum()} / {(i.status == 'untimed').sum()} / "
                      f"{(miss & i.is_played).sum()}")
            future = (miss & ~i.is_played).sum()
            if future:
                injury += f" (+{future} unplayed)"
        rows.append({
            "season": s,
            "sched": len(x),
            "REG played": (p.game_type == "REG").sum(),
            "post played": (p.game_type != "REG").sum(),
            "with pbp": p.has_pbp.sum(),
            "OT": p.overtime.sum(),
            "neutral": x.neutral_site.sum(),
            "kickoff known": (~x.kickoff_estimated).sum(),
            "temp+wind / not dome-closed": f"{(out.temp.notna() & out.wind.notna()).sum()} / {len(out)}",
            "dome-closed": indoor.sum(),
            "both QBs listed": (p.home_qb_id.notna() & p.away_qb_id.notna()).sum(),
            "injury team-games timed/untimed/missing": injury,
            "depth chart": ", ".join(r.replace("weekly_2001_2024", "weekly, untimed")
                                     .replace("timestamped_2025plus", "daily, timestamped")
                                     for r in regimes) or "none",
            "snap games": p.has_snaps.sum(),
            "spread": m.spread_line.notna().sum(),
            "moneyline": (m.home_moneyline.notna() & m.away_moneyline.notna()).sum(),
            "total": m.total_line.notna().sum(),
        })
    return rows, g


def table2(folder, g):
    played = g[g.is_played].groupby("season").size()

    def read(name, cols):
        f = folder / name
        return pd.read_csv(f, usecols=cols, low_memory=False) if f.exists() else None

    def per_season(df, keys):
        return df.drop_duplicates(keys).groupby("season").size() if df is not None else pd.Series(dtype=int)

    ngs, qbr_max = {}, {}
    for k in ("passing", "rushing", "receiving"):
        d = read(f"ngs_{k}.csv.gz", ["season", "week", "team_abbr"])
        if d is not None:
            d = d[d.week > 0]
            ngs[k] = per_season(d, ["season", "week", "team_abbr"])
    q = read("qbr_week_level.csv", ["season", "season_type", "week_num", "team_abb"])
    qbr = per_season(q, ["season", "season_type", "week_num", "team_abb"])
    ct = read("historical_contracts.csv.gz", ["year_signed"])
    contracts = ct.year_signed.value_counts() if ct is not None else pd.Series(dtype=int)
    off = per_season(read("officials.csv", ["season", "game_id"]), ["game_id"])

    def cell(series, s, denom=None):
        n = int(series.get(s, 0))
        if not n:
            return "-"
        return f"{n}/{denom}" if denom and s != max(SEASONS) else str(n)

    rows = []
    for s in SEASONS:
        n = int(played.get(s, 0))
        live = s == max(SEASONS)  # downloads may be newer than the held schedule, so no denominators
        r = {"season": s, "games played": n}
        for k, label in (("passing", "NGS pass tg"), ("rushing", "NGS rush tg"), ("receiving", "NGS rec tg")):
            r[label] = cell(ngs.get(k, pd.Series(dtype=int)), s, 2 * n)
        for k in ("pass", "rush", "rec", "def"):
            d = read(f"advstats_week_{k}_{s}.csv", ["season", "game_id", "team"])
            r[f"PFR {k} tg"] = cell(per_season(d, ["game_id", "team"]), s, 2 * n)
        d = read(f"pbp_participation_{s}.csv", ["nflverse_game_id"])
        total = "" if live else f"/{n}"
        r["participation g"] = f"{d.nflverse_game_id.nunique()}{total}" if d is not None else "-"
        d = read(f"ftn_charting_{s}.csv", ["nflverse_game_id"])
        r["FTN g"] = f"{d.nflverse_game_id.nunique()}{total}" if d is not None else "-"
        r["QBR tg"] = cell(qbr, s, 2 * n)
        d = read(f"stats_player_week_{s}.csv.gz", ["season", "game_id"])
        r["player stats g"] = cell(per_season(d, ["game_id"]), s, n)
        d = read(f"roster_weekly_{s}.csv", ["season", "game_type", "week", "team"])
        r["weekly roster team-weeks"] = cell(per_season(d, ["game_type", "week", "team"]), s)
        r["contracts signed"] = cell(contracts, s)
        r["officials g"] = cell(off, s, n)
        rows.append(r)
    return rows


def main():
    rows, g = table1()
    print("## Table 1: data the project holds\n")
    print(md(rows))
    print(f"\nTotals: {len(g)} games scheduled, {g.is_played.sum()} played, "
          f"{(g.is_played & ~g.has_pbp).sum()} played without play-by-play.")
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        print("\n## Table 2: nflverse files not ingested\n")
        print(md(table2(folder, g)))
        head = folder / "headers.tsv"
        if head.exists():
            h = pd.read_csv(head, sep="\t")
            h = h[h.status == 200].copy()
            h["group"] = h.file.str.replace(r"_?(19|20)\d\d(?=\.)", "", regex=True)
            h["season"] = h.file.str.extract(r"((?:19|20)\d\d)(?=\.)")
            h["date"] = pd.to_datetime(h.last_modified, format="%a, %d %b %Y %H:%M:%S GMT").dt.strftime("%Y-%m-%d")
            print("\n### Last-Modified of each file (UTC date of the latest upload)\n")
            out = []
            for (tag, group), x in h.groupby(["tag", "group"], sort=False):
                by = x.groupby("date", sort=True).season.apply(lambda v: v.dropna().tolist())
                parts = [f"{d}" + (f" ({v[0]}-{v[-1]})" if len(v) > 1 else f" ({v[0]})" if v else "")
                         for d, v in by.items()]
                out.append({"tag": tag, "file": group, "files": len(x), "Last-Modified (seasons)": "; ".join(parts)})
            print(md(out))


if __name__ == "__main__":
    main()
