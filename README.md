# autoscout

Football scouting and analytics using Pannadata’s Opta releases.

## Quickstart

Install AutoScout with Python 3.12 or later. Run the download command from the
directory where you want to store the data.

```shell
python -m pip install autoscout
autoscout download --competition eng1 --season 2026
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

The Polars schemas and keys live in `autoscout.data.schema`. Providers supply
`PLAYER_MATCHES` in date order for one competition-season. Both summaries
are derived from those appearances.

```python
from pathlib import Path

from autoscout.data import pannadata, season_players, team_matches

matches = pannadata.load_matches(Path("data/pannadata/cache"), "eng1", 2026)
players = season_players(matches)
teams = team_matches(matches)
```

### Extended player counts (schema 2)

Re-export cached seasons to pick up the additional columns. Both player tables
include 250 additional counts covering shooting, passing, possession, defence,
duels, discipline and goalkeeping. For example:

```python
players.select("player", "team", "shots_on_target", "progressive_carries",
               "take_ons_won", "tackles", "aerials_lost", "saves")
```

See `autoscout.data.schema.EXTRA_STATS` for the full list and
`pannadata.EXTRA_COUNTS` for the source-to-output mapping. Values preserve
Opta definitions. A missing optional source column yields null, including in
season totals if any appearance lacks that column. Blanks in a supplied count
column count as zero, so a zero alone cannot establish historical coverage.
Appearance rows also retain position side, formation slot, substitute position
and name components when available. Formation slots are strings, never totals.

## Player stat registry

`autoscout.stats.STATS` maps column names to immutable metadata. Use
`stat_names(category="passing", position="CM", per_90=True)` to select
passing totals suitable for rates. All filters are optional. Check the
column exists in your table before selecting it. Position eligibility is
a reporting recommendation. Pool additive totals before normalising.
Recompute `passes_pct` from summed completions and attempts.

## Peer percentiles

```python
from autoscout.percentiles import percentiles
from autoscout.preprocess import adjust_per_90

rates = adjust_per_90(players, ["shots", "npxg"])
ranked = percentiles(rates, ["shots", "npxg"], by="position",
                     min_minutes=450, include_counts=True)
```

This appends `shots_percentile`, `shots_peers` and corresponding npxG columns.
Use `by="position_group"` on profiles with scouting groups. The minutes cutoff
applies only to peers. Each row excludes itself by default. Pass a separate
`reference` table to score against a fixed distribution, optionally with
`exclude_by=["team_id", "player_id"]` to remove overlapping records. Use
comparable units in both tables. Percentiles count lower values plus half
of ties on a 0–100 scale. Missing and non-finite values are omitted per stat.
An empty pool or missing target gives a null percentile.

## Dataset provenance

Each download writes `manifest.json` beside the tables. It records the installed
AutoScout version, schema version, UTC export time, provider, competition and
season. Each source has a SHA-256 checksum, byte count and GitHub asset update
time (`revision`, null if unknown). Each output has a checksum, size and row
count. Offline exports hash the local files without contacting GitHub.

Treat the manifest's `outputs` as the list of files in that export. A later
download without `--events` leaves any older event files on disk but excludes
them from the new manifest. Archive the manifest and its listed files together
to reproduce an experiment. A checksum alone cannot recover a previous release.

## Match events

Providers implement `events.EventProvider.load_events(cache, competition, season)`
and return the ordered Polars schema `autoscout.data.schema.EVENTS`. Pass a
module or instance with that method to `events.load(..., provider=..., cache=...)`.
Pannadata is the default. Use `EVENT_KEY` within one provider. **Since 0.2.0,
event IDs are opaque strings** to support non-numeric identifiers. Re-export
older event files before combining seasons or cast their IDs to strings.

The canonical attacking goal is at (100, 50) for the acting team. Adapters
must orient locations accordingly and leave unavailable attributes null.
`outcome` describes success for that event type. Use `is_goal` for goals.
The nullable `type_id` and `qualifier_json` fields are provider metadata.

Add `--events` to download the league's full event history (about 300 MB for
the Premier League) and export just the requested season. The usual three
tables are unchanged. Use `--offline --events` to reuse the local files.

```shell
autoscout download --competition eng1 --season 2026 --events
```

This adds `events.parquet` and `event_coverage.csv` to the season directory.
Read the Parquet lazily or build the same Polars frame from the raw cache.

```python
import polars as pl
from autoscout import events

stream = events.load("eng1", 2026)
crosses = stream.filter(pl.col("is_cross"))
shots = stream.filter(pl.col("event_type") == "shot")

seasons = pl.scan_parquet("data/pannadata/eng1/*/events.parquet")
```

- Each row represents a full-feed event keyed by `match_id` and `event_id`.
  The zero-based `event_index` orders events within each match by period and
  clock, with pre-match setup first and source order breaking same-second ties.
  Ties do not guarantee causal order. Administrative, deleted and unknown
  events remain in the stream. Filter them before reconstructing possessions.
- `competition` uses AutoScout codes and `season` is the ending year.
  Dates come from player stats. Player IDs can be null. The original
  `type_id`, `outcome` flag and `qualifier_json` sit alongside `event_type`.
  Unknown codes map to `unknown`. Coordinates retain the provider's 0–100
  scale, including out-of-play values beyond the pitch. Missing end
  coordinates are null. Pass flags include crosses, through balls, throw-ins
  and goal kicks. Offside passes have their own event type.
- Shots include penalties and own goals. Shot details such as `body_part`,
  `situation`, `is_goal`, `is_own_goal`, `provider_xg` and `provider_xgot` are
  joined by event key. Locations come from the full stream. Duplicate keys or
  conflicting shot identities raise errors. Unmatched shots trigger a warning.
  Shots present only in the shot file have no row in the stream.
- `events.audit(stream, appearances)` produces the coverage CSV. It compares
  shots and goals excluding flagged own goals with each side's player totals,
  flags missing sides and counts shots without enrichment. Check both sides
  before using a match. Early seasons can lack appearance minutes even when
  events are present. Agreement does not guarantee complete pass sequences
  or detect fixtures absent from both feeds.

The cache and exports are refreshed in place. Preserve a copy for reproducible
experiments. Full-match totals, raw qualifiers, shot outcome codes and provider
predictions can leak information into pre-shot models.

## Position groups and inferred links (0.3.0)

Use one competition-season at a time. This example uses the cached appearances
and events above. Opta-specific qualifiers are decoded separately so other
providers can supply the same optional context columns.

```python
import polars as pl
from autoscout.data import opta, position_group, season_positions

starters = matches.with_columns(position_group())
context = opta.with_link_context(stream)
roles = season_positions(matches, context)
profiles = players.join(roles, on=["team_id", "player_id"])

links = events.link_actions(context)
tackles = events.link_tackles(context)
assisted = links.filter(pl.col("link_type") == "shot_assist").join(
    stream.select("match_id", "event_id", "provider_xg", "is_goal"),
    left_on=["match_id", "target_event_id"],
    right_on=["match_id", "event_id"],
)
```

- GK covers goalkeepers, CB central defenders, FB full-backs and wing-backs,
  CM central and defensive midfielders, FW wide and attacking midfielders,
  and ST strikers. Unknown roles remain null. Season groups use the most
  minutes in classified starts, breaking ties alphabetically. Pass
  `by_team=False` to pool clubs. Without classified starts, `estimated`
  marks roles inferred from substitute keeper metadata or the incoming
  formation slot matched to the original lineup. Tactical changes can
  make those assignments inaccurate. The stream is optional for roles.
- Links carry both event and player IDs. Always join event IDs with
  `match_id`. A reception targets the next eligible teammate action.
  A continuation connects consecutive actions by the same player after
  successful control. Both use a 12-second window. A shot assist links
  a pass to an assisted shot within 12 seconds. Creation links capture up
  to two preceding actions within 20 seconds (65 for fouls won). These
  overlap with assists, so filter by link type before counting.
- Tackles pair failed take-ons to opposing tackles in either feed order
  using time and mirrored coordinates. All links are estimates. Period
  boundaries, selected stoppages and turnovers break sequences. Missing
  links do not prove an action was unassisted.
- For other providers, supply string `incoming_slot` on player-on events
  for substitute inference. Boolean `is_assisted` enables shot assists.
  Optional booleans `is_setup`, `is_restart` and `has_opponent_link`
  flag pass setups, restarts and paired duels. Canonical events alone
  support receptions, continuations, creation estimates and tackle pairing.

## Derived event totals

```python
from autoscout.stats import stat_names

derived = events.player_stats(context)
profiles = season_players(matches, event_stats=derived)
print(profiles.select("player", "team", "progressive_passes", "xag", "sca"))
print(stat_names(source="event", category="possession"))
```

Use the full season with `context = opta.with_link_context(stream)`.
`events.player_stats` returns one row per observed match, team and player.
The 50 additional fields are additive, including distances in metres.
`season_players` can also take just the three keys and selected event
columns. Missing player-match rows or null measurements invalidate the
affected season totals. Audit first. Partial streams can still undercount.

- Event pass counts include throws and crosses. Offside passes are separate.
  Length bands are 5 to under 15 yards, 15 through 30, and over 30.
  Switches travel at least 40 yards laterally. Completed passes contribute
  total distance and positive downfield distance.
- Entries require a completed live pass crossing the final-third or box
  boundary. Progressive passes enter the box or begin at least 40% upfield
  and gain 10 yards towards goal. Restarts depend on provider flags.
- Inferred carries cover 1–60 yards within 10 seconds from a reception
  location or successful control to the next action. These estimates have
  different definitions from provider carry counts.
- xAG sums provider xG on linked assisted shots. Without an `is_assisted`
  column, xAG and assisted shot counts are null. Unlinked attempts contribute
  nothing. SCA and GCA count creation links by action type before shots and
  goals. Own goals are excluded. Non-penalty shot distance is a sum, so
  divide by non-penalty shots for an average.
- Use `stat_names(source="player")` for the regular CSVs and
  `stat_names(source="event")` for event-derived columns. These additional
  aggregates are opt-in and leave standard exports unchanged.

## Event geometry

Use `autoscout.events.geometry` with eager or lazy Polars frames. Coordinates
are percentages of pitch length and width, with the acting team attacking
towards (100, 50). Distances are metres and angles are radians. The default
pitch is 105 × 68 m with a 7.32 m goal. Override dimensions with
`pitch=geometry.Pitch(length=100, width=64)` when ground dimensions are known.

```python
import polars as pl
from autoscout.events import geometry

stream = pl.scan_parquet("data/pannadata/eng1/2026/events.parquet")
shots = stream.filter(pl.col("event_type") == "shot").with_columns(
    distance=geometry.distance_to_goal(),
    angle=geometry.goal_angle(),
)
passes = stream.filter(pl.col("event_type") == "pass").with_columns(
    length=geometry.action_length(),
    direction=geometry.action_angle(),
    progression=geometry.progression(),
    box_entry=geometry.enters_penalty_area(),
)
```

`goal_angle` measures the opening between the posts. `action_angle` measures
direction from +x towards +y. The angle at a post and the direction of a
stationary action are undefined (null). Progression is the reduction in
distance to goal. Penalty area lines count as inside. Missing coordinates
propagate to nulls. Coordinates are never clipped.

Location functions accept column names or Polars expressions, e.g.
`geometry.in_penalty_area("end_x", "end_y")`. Use `geometry.rotate()` to
switch perspectives by 180 degrees, and `geometry.to_metres()` to scale
coordinates from the (0, 0) corner. Both return a pair of expressions.

## Player scouting examples

Run the [examples](examples/) from a checkout. These commands use the
season ending in 2026. Use the same season and competition throughout.

```shell
uv run autoscout download --competition eng1 --season 2026 --events
uv run python examples/event_profiles.py --competition eng1 --season 2026
uv run python examples/scout_players.py data/eng1-2026-profiles.parquet
```

1. The download populates the cache. Add `--offline` to reuse cached assets.
2. [Build profiles](examples/event_profiles.py) reads the cache, audits
   event coverage and writes one record per player and club. It joins the
   six position groups and event totals. If either side fails reconciliation,
   it withholds both sides' event totals for that match. Affected player-season
   event totals remain null. The original appearance minutes are preserved.
3. [Scout players](examples/scout_players.py) prints a per-90 profile with
   peer percentiles, sample sizes and five similar players, then saves
   `player_radar.png` beside the input. The radar compares the target with
   the peer median. Similarity gives double weight to npxG for outfield
   players or saves for goalkeepers. Each club spell is a separate peer,
   and the target's other clubs are excluded.

By default the target is the outfield leader for non-penalty xG per 90
among players with at least 450 minutes. Use `--min-minutes` to change
the cutoff. To select a player directly, pass `--player-id` and, for
transferred players, `--team-id`. A selected player can fall below the cutoff.
To find the IDs, read the profile table in Python:

```python
import polars as pl

profiles = pl.read_parquet("data/eng1-2026-profiles.parquet")
keepers = profiles.filter(pl.col("position_group") == "GK").sort("minutes", descending=True)
print(keepers.select("player", "player_id", "team", "team_id").head().to_dicts())
```

### Using the regular exports

These examples also work without downloading events:

```shell
uv run python examples/scout_players.py data/pannadata/eng1/2026/players.csv
uv run python examples/rate_players.py data/pannadata/eng1/2026/players.csv config/rating_inputs.json
```

CSV scouting uses the original starting position and omits event-only features.
[Style ratings](examples/rate_players.py) checks configured inputs against the
stat registry and prints 0–100 scores relative to the eligible players.
To rate another export on the same scale, pass
`--reference path/to/reference/players.csv`.

In Python, fit once with `StyleRatings.fit(reference, config)` from
`autoscout.analyse`, then call `model.transform(players)` on each new batch.
Fit and transform expect complete configured stats and positive minutes.
Transform reuses the reference clipping bounds, scaling, and PCA. Scores beyond
the reference score range are capped at 0 or 100.

## Team trends

```shell
uv run python examples/plot_team_rolling_xg.py data/pannadata/eng1/2026/team_matches.csv "Manchester United"
```

Use an exact team name from the CSV. The example saves `rolling_xg.png` beside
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

Use [uv](https://docs.astral.sh/uv/) to run the examples and tests from source.

```shell
git clone https://github.com/olliestanley/autoscout.git
cd autoscout
uv sync
uv run pytest -m "not integration"
uv run pytest -s tests/test_integration.py
```

The live test checks the complete 2025–26 Premier League export, including
match counts, player and team totals, xG coverage and event reconciliation. CI runs it on pushes
to the default branch.

For notebook work, install the optional kernel with `uv sync --extra notebooks`.

## Migrating to 0.4.0

- Use `pl.concat(frames, how="diagonal_relaxed")` to keep the union of
  columns, or explicitly select common columns before concatenating.
  The old `combine_data`, `fit_kmeans` and `vis.chart.scatter` wrappers
  have been removed. Call scikit-learn and your plotting library directly.
- `get_record`, `search_similar` and radar selection accept exact key mappings
  such as `{"player_id": "p", "team_id": "t"}`. Missing or ambiguous
  records raise an error. Namesakes with different IDs require a key.
- `search_similar` accepts an optional candidate `reference`, matching
  group columns in `by`, a feature-to-weight mapping, `exclude_self` and
  `include_distance`. Use comparable rates. Non-finite candidates are skipped.
- Per-90 conversion returns null for invalid minutes. Clipping accepts a
  separate reference pool. Custom category filters deduplicate shared fields.
