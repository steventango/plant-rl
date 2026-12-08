"""Per-day raw dataset files, ``raw_YYYY-MM-DD.parquet``.

The format is the one the archive on vulcan was converted to from the old
``raw_YYYY-MM-DD.csv`` files, so new runs and converted runs read the same:

* column types are what polars infers from the CSV the logger used to write
  (``pl.read_csv(..., infer_schema_length=None)``), so ``time`` stays a string
  and ``frame`` a float, exactly as in the converted files;
* ``warped_image`` holds the raw JPEG bytes (Binary) instead of base64 text;
* ``cls_token`` is a ``List(Float32)`` instead of a stringified list;
* zstd compression.

Rows are built the old way (pandas ``to_csv``) and read back with those same
rules, which keeps the types identical to the converted archive.

Run as a script to convert old CSVs, writing a sibling .parquet and leaving
the CSV in place::

    python src/utils/raw_dataset.py /data/plant-rl/online/E24/**/raw_*.csv
"""

import argparse
import ast
import base64
import io
import logging
from datetime import date
from pathlib import Path

import pandas as pd
import polars as pl

logger = logging.getLogger(__name__)


def raw_path(dataset_path: Path, day: date) -> Path:
    return dataset_path / f"raw_{day.isoformat()}.parquet"


def _decode_columns(df: pl.DataFrame) -> pl.DataFrame:
    if df.schema.get("warped_image") == pl.String:
        decoded = [
            base64.b64decode(s, validate=True) if s else None
            for s in df["warped_image"].to_list()
        ]
        df = df.with_columns(pl.Series("warped_image", decoded, dtype=pl.Binary))
    if df.schema.get("cls_token") == pl.String:
        parsed = [
            [float(v) for v in ast.literal_eval(s)] if s else None
            for s in df["cls_token"].to_list()
        ]
        df = df.with_columns(pl.Series("cls_token", parsed, dtype=pl.List(pl.Float32)))
    return df


def read_csv(source) -> pl.DataFrame:
    """Read a raw CSV (path or buffer) into the parquet schema."""
    return _decode_columns(pl.read_csv(source, infer_schema_length=None))


def from_pandas(df: pd.DataFrame) -> pl.DataFrame:
    """Rows as the CSV logger wrote them, typed as the converted archive."""
    return read_csv(io.BytesIO(df.to_csv(index=False).encode()))


def _untype_empty(df: pl.DataFrame) -> pl.DataFrame:
    # A column with no values yet reads as String; mark it Null so the first
    # real value decides its type, as it would across a whole day's CSV.
    empty = [c for c in df.columns if df.height and df[c].null_count() == df.height]
    return df.with_columns(pl.col(c).cast(pl.Null) for c in empty)


def _type_like_csv(df: pl.DataFrame) -> pl.DataFrame:
    # What the whole-day CSV would have read as: a column never filled in is
    # String, and pandas wrote an integer column with gaps as floats (0.0).
    casts = []
    for c, t in df.schema.items():
        if t == pl.Null:
            casts.append(pl.col(c).cast(pl.String))
        elif t.is_integer() and df[c].null_count():
            casts.append(pl.col(c).cast(pl.Float64))
    return df.with_columns(casts)


def append_rows(path: Path, rows: pd.DataFrame) -> None:
    """Append rows to a day's parquet file, rewriting it atomically.

    If that day was started by an older logger as raw_*.csv, its rows are
    carried into the parquet and the CSV is renamed to *.csv.migrated.
    """
    legacy = path.with_suffix(".csv")
    frames = []
    if path.exists():
        frames.append(pl.read_parquet(path))
    elif legacy.exists():
        logger.info(f"Carrying {legacy} into {path}")
        frames.append(read_csv(legacy))
    frames.append(from_pandas(rows))
    df = pl.concat([_untype_empty(f) for f in frames], how="diagonal_relaxed")
    tmp = path.with_suffix(".tmp.parquet")
    _type_like_csv(df).write_parquet(tmp, compression="zstd")
    tmp.replace(path)
    if legacy.exists():
        legacy.rename(legacy.with_suffix(".csv.migrated"))


def convert_csv(csv_path: Path) -> Path:
    """Write csv_path's rows to a sibling .parquet; the CSV is left in place."""
    parquet_path = csv_path.with_suffix(".parquet")
    df = read_csv(csv_path)
    tmp = parquet_path.with_suffix(".tmp.parquet")
    df.write_parquet(tmp, compression="zstd")
    check = pl.read_parquet(tmp)
    if check.height != df.height or check.columns != df.columns:
        tmp.unlink()
        raise RuntimeError(f"{csv_path}: parquet does not match the CSV")
    tmp.replace(parquet_path)
    return parquet_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert raw_*.csv to parquet.")
    parser.add_argument("csv", nargs="+", type=Path)
    args = parser.parse_args()
    for csv_path in args.csv:
        parquet_path = convert_csv(csv_path)
        print(
            f"{csv_path} -> {parquet_path.name} "
            f"({csv_path.stat().st_size / 1e6:.1f} MB -> "
            f"{parquet_path.stat().st_size / 1e6:.1f} MB)"
        )


if __name__ == "__main__":
    main()
