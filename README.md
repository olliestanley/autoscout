# autoscout

Football (soccer) scouting and analytics using Pannadata’s Opta releases.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

## Installation

```shell
git clone https://github.com/olliestanley/autoscout.git
cd autoscout
uv sync
```

Or with pip:

```shell
pip install -e ".[dev]"
```

## Usage

### Player scouting

Refresh the [Opta release](https://github.com/peteowen1/pannadata/releases/tag/opta-latest) and export the 2026–27 Premier League. Use the **ending year** and one of `eng1`, `spa1`, `ger1`, `ita1`, `fra1`.

```shell
uv run python scripts/data/download_pannadata.py --competition eng1 --season 2027
```

Rerun after matchdays. Pannadata schedules daily updates. The first run downloads two consolidated, all-league Parquets. Subsequent runs check each asset’s update timestamp and size. Use `--offline` to reuse the cache. The command reports the latest included match date and how many matches lack complete xG. Check these before drawing conclusions from a new round.

Under `data/pannadata/eng1/2027/`, `player_matches.csv` contains positive-minute appearances, `players.csv` has one row per player and club (including keepers), and `team_matches.csv` has one row per side per game. Position uses the most minutes in a starting role and is blank for substitute-only players. Use IDs to distinguish namesakes.

```python
import polars as pl

from autoscout import analyse, preprocess, search, util
from autoscout.vis import radar

players = util.load_csv("data/pannadata/eng1/2027/players.csv")
pool = search.search(players, {"gte": {"minutes": 450}}).drop_nulls("npxg")
pool = pool.filter(pl.col("position") != "Goalkeeper")
columns = ["npxg", "shots", "key_passes", "touches_att_pen_area", "ball_recoveries"]
rates = preprocess.adjust_per_90(pool, columns)
target = rates["npxg"].arg_max()  # or choose any row in the pool
similar = search.search_similar(rates, columns, target, num=6)
ratings = analyse.estimate_style_ratings(
    pool, util.load_json("config/rating_inputs.json")
)
rdr, fig, ax = radar.plot_radar(rates, columns, target)
```

### Team trends

Use an exact team name from the export. The example saves `rolling_xg.html` beside the CSV.

```shell
uv run python examples/plot_team_rolling_xg.py data/pannadata/eng1/2027/team_matches.csv "Manchester United"
```

The importer sums modelled shot xG and excludes penalties for npxG. If shot counts disagree or xG is missing, the affected totals stay blank. A player with no shots receives zero. The chart leaves gaps for incomplete five-match windows.

### Validation

```shell
uv run pytest -m "not integration"
uv run pytest -s tests/test_integration.py
```

The live test refreshes the shared cache and checks the completed 2025–26 Premier League season for 380 matches, 38 matches per club, player and team totals, and at least 95% team xG coverage. It runs once on pushes to the default branch.
