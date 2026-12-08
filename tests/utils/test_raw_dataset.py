import base64
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import polars as pl
from polars.testing import assert_frame_equal

from utils import raw_dataset

JPEG = b"\xff\xd8\xff\xe0fake-jpeg\xff\xd9"


def _row(i: int, with_plants: bool) -> pd.DataFrame:
    """One logged step the way append_row builds it: a row, maybe x plants."""
    t = datetime(2026, 12, 3, tzinfo=timezone.utc) + timedelta(minutes=5 * i)
    row = pd.DataFrame(index=[0])
    row.at[0, "time"] = t
    row.at[0, "timezone"] = "Etc/GMT+7"
    row.at[0, "frame"] = i
    row.at[0, "action.0"] = 0.25
    row.at[0, "episode"] = None
    row.at[0, "agent_action"] = "[0.1, 0.2]"
    if not with_plants:
        return row
    row.at[0, "reward"] = 0.5 * i
    row.at[0, "terminal"] = False
    plants = pd.DataFrame(
        {
            "area": [10.0 + i, 20.0],
            "in_bounds": [True, False],
            "cls_token": [[0.1, 0.2, 0.3], [1.5, -2.0, 3.25]],
            "warped_image": [base64.b64encode(JPEG).decode(), None],
        }
    )
    plants["plant_id"] = plants.index
    row["frame"] = row["frame"].astype(float)
    plants["frame"] = float(i)
    return row.merge(plants, how="left", on="frame")


def _vulcan_conversion(rows: list[pd.DataFrame], tmp_path) -> pl.DataFrame:
    """What the old logger wrote for the day, run through vulcan's converter."""
    (tmp_path / "ref").mkdir()
    csv = tmp_path / "ref" / "raw_2026-12-03.csv"
    pd.concat(rows, ignore_index=True).to_csv(csv, index=False)
    return pl.read_parquet(raw_dataset.convert_csv(csv))


def test_appending_rows_matches_converted_csv(tmp_path):
    # The first rows of the day have no reward or plants yet.
    rows = [_row(i, with_plants=i >= 2) for i in range(5)]
    path = raw_dataset.raw_path(tmp_path, date(2026, 12, 3))
    for row in rows:
        raw_dataset.append_rows(path, row)

    got = pl.read_parquet(path)
    assert_frame_equal(got, _vulcan_conversion(rows, tmp_path))
    assert got.schema["time"] == pl.String
    assert got.schema["frame"] == pl.Float64
    assert got.schema["reward"] == pl.Float64
    assert got.schema["in_bounds"] == pl.Boolean
    assert got.schema["episode"] == pl.String
    assert got.schema["warped_image"] == pl.Binary
    assert got.schema["cls_token"] == pl.List(pl.Float32)
    assert got["warped_image"].drop_nulls().to_list() == [JPEG] * 3
    assert not list(tmp_path.glob("*.tmp.parquet"))


def test_column_empty_all_day_reads_as_string(tmp_path):
    path = raw_dataset.raw_path(tmp_path, date(2026, 12, 3))
    for i in range(3):
        raw_dataset.append_rows(path, _row(i, with_plants=False))
    assert pl.read_parquet(path).schema["episode"] == pl.String


def test_day_started_as_csv_is_carried_into_parquet(tmp_path):
    rows = [_row(i, with_plants=True) for i in range(4)]
    legacy = tmp_path / "raw_2026-12-03.csv"
    pd.concat(rows[:2], ignore_index=True).to_csv(legacy, index=False)

    path = raw_dataset.raw_path(tmp_path, date(2026, 12, 3))
    for row in rows[2:]:
        raw_dataset.append_rows(path, row)

    expected = _vulcan_conversion(rows, tmp_path)
    assert_frame_equal(pl.read_parquet(path), expected)
    assert not legacy.exists()
    assert (tmp_path / "raw_2026-12-03.csv.migrated").exists()


def test_convert_csv_keeps_the_csv(tmp_path):
    csv = tmp_path / "raw_2026-12-03.csv"
    pd.concat([_row(i, with_plants=True) for i in range(2)]).to_csv(csv, index=False)
    parquet = raw_dataset.convert_csv(csv)
    assert parquet == tmp_path / "raw_2026-12-03.parquet"
    assert csv.exists()
    assert pl.read_parquet(parquet).height == 4
