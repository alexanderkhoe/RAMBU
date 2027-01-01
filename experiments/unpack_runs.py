"""Unpacks the stored rows of all runs (runs/*/*.json.gz), about 110 MB. Needed once before tables are made again from stored runs."""
import gzip
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"


def unpack():
    for f in sorted(RUNS.glob("*/*.json.gz")):
        out = f.with_suffix("")
        if not out.exists():
            out.write_bytes(gzip.decompress(f.read_bytes()))


if __name__ == "__main__":
    unpack()
