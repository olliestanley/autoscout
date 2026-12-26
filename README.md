# autoscout

Football scouting and analytics using Pannadata’s Opta releases.

## Quickstart

Use Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```shell
git clone https://github.com/olliestanley/autoscout.git
cd autoscout
uv sync
uv run python scripts/data/download_pannadata.py --competition eng1 --season 2026
```

The command exports the completed 2025–26 Premier League season. Pass the season’s
ending year and one of `eng1`, `spa1`, `ger1`, `ita1`, or `fra1`. The first run
downloads two all-league Parquet files. Subsequent runs download changed assets,
or you can pass `--offline` to reuse the cache.

The export in `data/pannadata/eng1/2026/` contains three tables.

| File | Rows |
| --- | --- |
| `player_matches.csv` | One per positive-minute appearance |
| `players.csv` | One per player and club for the season |
| `team_matches.csv` | One per team per match, with the opponent, xG totals, and pass share |

Player positions use the most minutes in a starting role. The field is blank for
substitute-only players. Use player and team IDs to distinguish namesakes.
Missing or incomplete shot data leaves xG blank. A player with no shots receives
zero. Non-penalty xG excludes penalties.

## Player scouting

```shell
uv run python examples/scout_players.py data/pannadata/eng1/2026/players.csv
uv run python examples/rate_players.py data/pannadata/eng1/2026/players.csv config/rating_inputs.json
```

The scouting example compares the leading npxG-per-90 player to other outfield
players with at least 450 minutes. It prints the closest profiles and saves
`player_radar.png` beside the CSV. The radar compares the player with the median
for their position, using the whole eligible pool if that position has fewer
than two players. To use your own group, pass a Polars DataFrame with stats in
the same units to `plot_radar(..., peers=peers, index_compare="median")`. Omit
`index_compare` to use peer ranges without drawing a comparison.

The second example prints style ratings on a 0–100 scale relative to the
eligible players in that export. To rate a different player pool on the same
scale, pass `--reference path/to/reference/players.csv`.

In Python, fit once with `StyleRatings.fit(reference, config)` from
`autoscout.analyse`, then call `model.transform(players)` on each new batch.
Fit and transform expect complete configured stats and positive minutes.
Transform reuses the reference clipping bounds, scaling, and PCA. Scores beyond
the reference score range are capped at 0 or 100.

## Team trends

```shell
uv run python examples/plot_team_rolling_xg.py data/pannadata/eng1/2026/team_matches.csv "Manchester United"
```

Use an exact team name from the CSV. The example saves `rolling_xg.html` beside
the CSV and leaves gaps for incomplete five-match windows.

## Possession-adjusted defensive stats

Use `pass_share_pct` from the exported `team_matches.csv` as the possession
estimate for PAdj. AutoScout sums each team's attempted passes from player
appearances and divides by the match total. Pass share stays blank if either
side has no reported passes. It measures passing share and can differ from
published possession figures.

```python
from pathlib import Path

import polars as pl

from autoscout.preprocess import adjust_defensive_stats

season = Path("data/pannadata/eng1/2026")
appearances = pl.read_csv(season / "player_matches.csv")
possession = pl.read_csv(season / "team_matches.csv").select(
    "match_id", "team_id", possession_pct=pl.col("pass_share_pct")
)
adjusted = adjust_defensive_stats(
    appearances, possession, ["tackles_won", "interceptions"]
)
```

The adjustment appends `padj_tackles_won` and `padj_interceptions` beside the
raw counts. The multiplier is 1 at 50% possession, rises as possession increases,
and falls as it decreases. Adjustments stay null for appearances without a
possession value.

## Development

```shell
uv run pytest -m "not integration"
uv run pytest -s tests/test_integration.py
```

The live test checks the complete 2025–26 Premier League export, including
match counts, player and team totals, and xG coverage. CI runs it on pushes
to the default branch.

For notebook work, install the optional kernel with `uv sync --extra notebooks`.
For a runtime-only pip installation, use `pip install -e .`.
