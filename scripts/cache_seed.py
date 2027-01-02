"""Export or restore the small, expensive part of the Artifact Cache.

The full cache (about 930 MB) is not in git. Dense embeddings make up 95% of it and are cheap to
recreate (about $0.30 of Voyage spend for BRIGHT/pony and Direct Codebase). Everything else is
small and either paid for (LLM contexts, rerank scores, sub-queries, answers, judge verdicts) or
slow to recompute (SPLADE / miniCOIL vectors on CPU), so it is kept in `cache_seed/`.

    python scripts/cache_seed.py export    # cache/ -> cache_seed/artifact_cache_seed.sqlite3.gz
    python scripts/cache_seed.py restore   # cache_seed/ -> cache/ (existing entries are kept)
"""

from __future__ import annotations

import gzip
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DB = ROOT / "cache" / "artifact_cache.sqlite3"
SEED = ROOT / "cache_seed" / "artifact_cache_seed.sqlite3.gz"
EXCLUDED_NAMESPACES = ("dense_embeddings", "contextualized_dense_embeddings")
SCHEMA = """
CREATE TABLE IF NOT EXISTS artifacts (
    cache_key TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    value_json TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""


def _copy_rows(source: Path, target: Path, *, skip_excluded: bool) -> int:
    conn = sqlite3.connect(str(target))
    try:
        conn.execute(SCHEMA)
        conn.execute("ATTACH DATABASE ? AS src", (str(source),))
        where = ""
        if skip_excluded:
            names = ", ".join(f"'{name}'" for name in EXCLUDED_NAMESPACES)
            where = f"WHERE namespace NOT IN ({names})"
        cursor = conn.execute(
            f"INSERT OR IGNORE INTO artifacts SELECT * FROM src.artifacts {where}"
        )
        conn.commit()
        return cursor.rowcount
    finally:
        conn.close()


def export_seed() -> None:
    SEED.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        plain = Path(tmp) / "seed.sqlite3"
        rows = _copy_rows(CACHE_DB, plain, skip_excluded=True)
        with plain.open("rb") as src, gzip.open(SEED, "wb", compresslevel=9) as dst:
            shutil.copyfileobj(src, dst)
    print(f"exported {rows} entries to {SEED} ({SEED.stat().st_size / 1e6:.1f} MB)")


def restore_seed() -> None:
    CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        plain = Path(tmp) / "seed.sqlite3"
        with gzip.open(SEED, "rb") as src, plain.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        rows = _copy_rows(plain, CACHE_DB, skip_excluded=False)
    print(f"restored {rows} new entries into {CACHE_DB}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "export":
        export_seed()
    elif command == "restore":
        restore_seed()
    else:
        sys.exit(__doc__)
