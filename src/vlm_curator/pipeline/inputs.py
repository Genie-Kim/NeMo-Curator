"""One deterministic stream for files and sharded JSONL directories."""

from collections.abc import Iterator
from pathlib import Path


def parts(source: Path) -> list[Path]:
    if not source.is_dir():
        return [source]
    files = sorted(source.glob("*.jsonl"))
    if not files:
        raise ValueError(f"{source} contains no JSONL shards")
    for file in files:
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"Expected a regular JSONL shard: {file.name}")
    return files


def lines(source: Path) -> Iterator[tuple[Path, int, str]]:
    """Open at most one shard at a time. Keep source locations for validation errors."""
    for file in parts(source):
        with file.open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                yield file, number, line


def rows(source: Path) -> Iterator[str]:
    for _, _, line in lines(source):
        yield line
