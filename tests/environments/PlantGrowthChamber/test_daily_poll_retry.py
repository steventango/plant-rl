"""Daily-poll camera retry: ride out the nightly 07:00 UTC network outage.

At chamber 09:00 (the step the agent decides on) a camera that misses the
normal LAN budget is retried with fresh requests until a deadline, instead of
falling back to the previous (pre-dawn) frame. Other steps are unchanged.
"""

import asyncio
import io
import logging
from datetime import datetime
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest
from PIL import Image

import environments.PlantGrowthChamber.PlantGrowthChamber as pgc
from environments.PlantGrowthChamber.PlantGrowthChamber import PlantGrowthChamber

UTC = ZoneInfo("Etc/UTC")
CHAMBER_TZ = "Etc/GMT-2"  # E25/P1 zones: chamber 09:00 == 07:00 UTC


def _png(value: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (value, value, value)).save(buf, format="PNG")
    return buf.getvalue()


class _Response:
    def __init__(self, data: bytes):
        self._data = data

    async def read(self):
        return self._data


class _Get:
    def __init__(self, behaviour):
        self._behaviour = behaviour

    async def __aenter__(self):
        if self._behaviour == "hang":
            await asyncio.sleep(3600)
        if self._behaviour == "fail":
            raise ConnectionError("outage")
        return _Response(self._behaviour)

    async def __aexit__(self, *exc):
        return False


class FakeCameraSession:
    """Returns each scripted behaviour in turn; the last one repeats."""

    def __init__(self, *behaviours):
        self.behaviours = list(behaviours)
        self.calls = 0

    def get(self, url):
        behaviour = self.behaviours[min(self.calls, len(self.behaviours) - 1)]
        self.calls += 1
        return _Get(behaviour)


@pytest.fixture
def chamber(monkeypatch):
    env = PlantGrowthChamber(zone="alliance-zone01", timezone=CHAMBER_TZ)
    env.smart_plug_client = None
    env.images = {"left": Image.open(io.BytesIO(_png(0)))}  # stale dark frame
    env.get_plant_stats = AsyncMock()
    monkeypatch.setattr(pgc, "LAN_BUDGET_S", 0.05)
    monkeypatch.setattr(pgc, "DAILY_POLL_RETRY_INTERVAL_S", 0.01)
    monkeypatch.setattr(pgc, "DAILY_POLL_DEADLINE_S", 1.0)
    return env


def _at_utc(env, monkeypatch, hour, minute):
    t = datetime(2026, 12, 1, hour, minute, tzinfo=UTC)
    monkeypatch.setattr(env, "get_time", lambda: t)


def _use_session(env, session):
    env._ensure_image_session = AsyncMock(return_value=session)


def _pixel(env):
    return env.image[0, 0, 0]


@pytest.mark.asyncio
async def test_daily_poll_retries_until_camera_recovers(chamber, monkeypatch):
    _at_utc(chamber, monkeypatch, 7, 0)
    session = FakeCameraSession("fail", "fail", _png(200))
    _use_session(chamber, session)

    await chamber.get_raw_observation()

    assert session.calls == 3
    assert _pixel(chamber) == 200
    chamber.get_plant_stats.assert_awaited_once()


@pytest.mark.asyncio
async def test_stuck_connection_is_abandoned_for_a_fresh_request(chamber, monkeypatch):
    _at_utc(chamber, monkeypatch, 7, 0)
    session = FakeCameraSession("hang", "hang", _png(150))
    _use_session(chamber, session)

    await chamber.get_raw_observation()

    assert session.calls == 3
    assert _pixel(chamber) == 150


@pytest.mark.asyncio
async def test_retries_stop_at_deadline_and_keep_previous_frame(
    chamber, monkeypatch, caplog
):
    monkeypatch.setattr(pgc, "DAILY_POLL_DEADLINE_S", 0.2)
    _at_utc(chamber, monkeypatch, 7, 0)
    session = FakeCameraSession("fail")
    _use_session(chamber, session)

    with caplog.at_level(logging.WARNING, logger="plant_rl.PlantGrowthChamber"):
        await chamber.get_raw_observation()

    assert session.calls > 1
    assert _pixel(chamber) == 0
    assert "still unreachable" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("hour,minute", [(6, 59), (7, 1), (12, 0)])
async def test_other_steps_do_not_retry(chamber, monkeypatch, hour, minute):
    _at_utc(chamber, monkeypatch, hour, minute)
    session = FakeCameraSession("fail", _png(200))
    _use_session(chamber, session)

    await chamber.get_raw_observation()

    assert session.calls == 1
    assert _pixel(chamber) == 0


@pytest.mark.asyncio
async def test_healthy_daily_poll_makes_one_request(chamber, monkeypatch):
    _at_utc(chamber, monkeypatch, 7, 0)
    session = FakeCameraSession(_png(120))
    _use_session(chamber, session)

    await chamber.get_raw_observation()

    assert session.calls == 1
    assert _pixel(chamber) == 120


@pytest.mark.asyncio
async def test_daily_poll_extends_observation_ceiling(chamber, monkeypatch):
    # Recovery takes longer than the normal get_observation ceiling.
    monkeypatch.setattr(pgc, "GET_OBSERVATION_TIMEOUT_S", 0.05)
    _at_utc(chamber, monkeypatch, 7, 0)
    session = FakeCameraSession("hang", "hang", _png(90))
    _use_session(chamber, session)

    await chamber.get_raw_observation()

    assert _pixel(chamber) == 90


def test_daily_poll_is_chamber_0900_of_the_stamped_time(chamber):
    chamber.time = datetime(2026, 12, 1, 7, 0, 30, tzinfo=UTC)
    assert chamber.is_daily_poll()
    chamber.time = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)  # 11:00 chamber
    assert not chamber.is_daily_poll()


def test_restored_env_without_stamp_is_not_daily_poll():
    env = PlantGrowthChamber.__new__(PlantGrowthChamber)
    env.tz = ZoneInfo(CHAMBER_TZ)
    assert not env.is_daily_poll()
