"""Write a season export with a manifest identifying the bytes used and produced."""

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from .schema import SCHEMA_VERSION


def _fingerprint(path: Path) -> dict[str, str | int]:
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"sha256": digest, "bytes": path.stat().st_size}


def export(
    output: Path,
    tables: Mapping[str, pl.DataFrame],
    *,
    provider: str,
    competition: str,
    season: int,
    sources: Mapping[Path, str | None],
) -> None:
    """Stage tables and publish manifest.json last. Sources map assets to revisions."""
    output.mkdir(parents=True, exist_ok=True)
    inputs = {
        path.name: {"revision": revision, **_fingerprint(path)}
        for path, revision in sources.items()
    }
    if len(inputs) != len(sources):
        raise ValueError("Source asset filenames must be unique")
    with TemporaryDirectory(dir=output) as tmp:
        staged = Path(tmp)
        outputs = {}
        for name, table in tables.items():
            if Path(name).name != name:
                raise ValueError(f"Expected a filename: {name}")
            path = staged / name
            if path.suffix == ".csv":
                table.write_csv(path)
            elif path.suffix == ".parquet":
                table.write_parquet(path)
            else:
                raise ValueError(f"Unsupported export format: {name}")
            outputs[name] = {"rows": table.height, **_fingerprint(path)}

        manifest = {
            "autoscout_version": version("autoscout"),
            "schema_version": SCHEMA_VERSION,
            "exported_at": datetime.now(UTC).isoformat(),
            "provider": provider,
            "competition": competition,
            "season": season,
            "sources": inputs,
            "outputs": outputs,
        }
        stamp = output / "manifest.json"
        (staged / stamp.name).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        # A partial replacement must never look like a completed dataset.
        stamp.unlink(missing_ok=True)
        for name in outputs:
            (staged / name).replace(output / name)
        (staged / stamp.name).replace(stamp)
