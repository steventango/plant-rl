# ruff: noqa
import asyncio
import io
import base64
import logging
import time
from collections import defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


class ConnectionIssueTracker:
    """Suppress transient connection warnings; send one alert after 4 consecutive minutes of failures."""

    ALERT_THRESHOLD = timedelta(minutes=4)

    def __init__(self):
        self._first_failure: datetime | None = None
        self._alert_sent = False

    def record_failure(self, now: datetime) -> bool:
        """Return True the first time the failure window crosses ALERT_THRESHOLD."""
        if self._first_failure is None:
            self._first_failure = now
        if not self._alert_sent and (now - self._first_failure) >= self.ALERT_THRESHOLD:
            self._alert_sent = True
            return True
        return False

    def record_success(self) -> bool:
        """Return True if an alert was previously sent (connectivity now resolved)."""
        was_alerted = self._alert_sent
        self._first_failure = None
        self._alert_sent = False
        return was_alerted


import numpy as np
from PIL import Image

from environments.PlantGrowthChamber.specs.observations import (
    RawObservation,
    iqm_log_clean_area,
)
from environments.PlantGrowthChamber.utils import (
    ACTION_BUDGET_S,
    create_action_session,
    create_cv_session,
    create_image_session,
    DAILY_POLL_DEADLINE_S,
    DAILY_POLL_HOUR,
    DAILY_POLL_MINUTE,
    DAILY_POLL_RETRY_INTERVAL_S,
    GET_OBSERVATION_TIMEOUT_S,
    LAN_BUDGET_S,
    mean_clean_area,
)
from utils.constants import BALANCED_ACTION_105, DIM_ACTION
from utils.functions import normalize
from utils.metrics import UnbiasedExponentialMovingAverage as UEMA
from utils.RlGlue.environment import BaseAsyncEnvironment
import pandas as pd
from pathlib import Path
from .CVPipelineClient import CVPipelineClient
from .SmartPlugClient import POWER_KEYS, SmartPlugClient
from .zones import load_zone_from_config

logger = logging.getLogger("plant_rl.PlantGrowthChamber")


class PlantGrowthChamber(BaseAsyncEnvironment):
    def __init__(
        self,
        zone: str | None = None,
        timezone: str = "Etc/UTC",
        **kwargs,
    ):
        if zone is not None:
            self.zone = load_zone_from_config(zone) if isinstance(zone, str) else zone
        self.images = {}
        self.image = None
        self.timezone = timezone
        self.tz = ZoneInfo(timezone)
        self.sparse_reward = kwargs.get("sparse_reward", False)
        self.enable_cv_pipeline = kwargs.get("enable_cv_pipeline", True)
        self.tz_utc = ZoneInfo("Etc/UTC")
        self.time = self.get_time()
        # Two aiohttp sessions: fast-fail for LAN endpoints (lightbar +
        # cameras), generous-timeout for the CV pipeline. They have very
        # different latency profiles (lightbar ~400 ms, CV ~50 s under load)
        # so a shared retry budget can't serve both without one or the other
        # blowing the env step's 60 s/cycle budget.
        self.action_session = None
        self.image_session = None
        self.cv_session = None
        self.dataset_path = None
        self.cv_client = CVPipelineClient()

        # Smart plug
        # self.power: agent-facing carry-over of last successful reading
        # self.power_record: per-step audit value sent to CSV/WandB; sticky between fetches, None on failure
        self.smart_plug_client = (
            SmartPlugClient()
            if zone is not None and self.zone.smart_plug_host is not None
            else None
        )
        self.power = dict.fromkeys(POWER_KEYS, 0.0)
        self.power_record: dict = {}
        self.last_smart_plug_time = None
        self.smart_plug_interval = timedelta(minutes=5)

        # Cleaning state
        self.cv_state = None
        self.last_cv_time = None
        self.cv_interval = timedelta(hours=1)

        self.clean_areas = []
        # i.e. a mapping from datetime to the mean clean area
        self.daily_mean_clean_areas = defaultdict(float)
        self.gamma = 0.99
        self.n_step = 0
        self.duration = timedelta(minutes=1)
        self.clean_area_lower, self.clean_area_upper = 0.1, 0.3

        self.dli = 0

        self.last_action = np.zeros(6)
        self.last_calibrated_action = np.zeros(6)
        self.plant_areas = np.array([])
        self.last_step_time = None

        self.df = pd.DataFrame()

        self._camera_trackers: dict[str, ConnectionIssueTracker] = {}
        self._lightbar_tracker = ConnectionIssueTracker()
        self._lan_tracker = ConnectionIssueTracker()

    async def _ensure_action_session(self):
        """RetryClient for lightbar PUT."""
        if self.action_session is None:
            self.action_session = await create_action_session()
        return self.action_session

    async def _ensure_image_session(self):
        """RetryClient for camera GET."""
        if self.image_session is None:
            self.image_session = await create_image_session()
        return self.image_session

    async def _ensure_cv_session(self):
        """Generous-timeout session for CV pipeline detect/propagate."""
        if self.cv_session is None:
            self.cv_session = await create_cv_session()
        return self.cv_session

    def set_dataset_path(self, path: Path):
        self.dataset_path = path
        self.cv_client.set_dataset_path(path)

    async def get_raw_observation(self):
        self.time = self.get_time()
        # Hard ceiling for image fetch + optional CV within one observation.
        timeout = GET_OBSERVATION_TIMEOUT_S
        if self.is_daily_poll():
            timeout += DAILY_POLL_DEADLINE_S
        try:
            await asyncio.wait_for(self._get_observation_inner(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning(
                "get_observation exceeded %s s; reusing previous frame/df", timeout
            )
        return RawObservation(
            local_time=self.get_local_time(),
            df=self.df,
            dli=self.dli,
        )

    def is_daily_poll(self) -> bool:
        """True on the step the agent decides on (chamber 09:00, stamped time)."""
        stamped = getattr(self, "time", None)
        if stamped is None:
            return False
        local = stamped.astimezone(self.tz)
        return local.hour == DAILY_POLL_HOUR and local.minute == DAILY_POLL_MINUTE

    def _camera_urls(self) -> dict[str, str]:
        urls = {}
        if self.zone.camera_left_url:
            urls["left"] = self.zone.camera_left_url
        if self.zone.camera_right_url:
            urls["right"] = self.zone.camera_right_url
        return urls

    async def _retry_missing_cameras(self, deadline_s: float) -> None:
        """Re-fetch cameras that missed this step's LAN budget until a deadline.

        Each attempt keeps the normal LAN_BUDGET_S cap and opens a fresh request,
        so a connection stuck in an outage (TCP backoff) cannot eat the whole
        deadline. The cameras capture on request, so a late success is still a
        frame of this step, not a stale one.
        """
        deadline = time.monotonic() + deadline_s
        attempts = 0
        while True:
            missing = {
                side: url
                for side, url in self._camera_urls().items()
                if side not in self._fresh_sides
            }
            remaining = deadline - time.monotonic()
            if not missing or remaining <= 0:
                break
            await asyncio.sleep(min(DAILY_POLL_RETRY_INTERVAL_S, remaining))
            attempts += 1
            session = await self._ensure_image_session()
            try:
                await asyncio.wait_for(
                    asyncio.gather(
                        *(
                            self._fetch_image(session, url, side)
                            for side, url in missing.items()
                        )
                    ),
                    timeout=LAN_BUDGET_S,
                )
            except asyncio.TimeoutError:
                pass
        if attempts:
            if missing:
                logger.warning(
                    "Daily poll: cameras %s still unreachable after %d retries; "
                    "using previous frame",
                    sorted(missing),
                    attempts,
                )
            else:
                logger.info("Daily poll: cameras recovered after %d retries", attempts)

    async def _get_observation_inner(self):
        # Cameras and power run in parallel under one LAN budget; CV runs after.
        # return_exceptions so a smart-plug timeout does not cancel camera fetches.
        self._fresh_sides = set()
        lan_ok = True
        lan_error: BaseException | None = None
        try:
            results = await asyncio.wait_for(
                asyncio.gather(
                    self.get_image(),
                    self.get_power(),
                    return_exceptions=True,
                ),
                timeout=LAN_BUDGET_S,
            )
            for result in results:
                if isinstance(result, BaseException):
                    lan_ok = False
                    lan_error = result
                    break
        except Exception as e:
            lan_ok = False
            lan_error = e
        if not lan_ok:
            now = self.get_time()
            if self._lan_tracker.record_failure(now):
                logger.warning(
                    "LAN observation (cameras + power) failed",
                    exc_info=lan_error,
                )
            else:
                logger.debug(
                    "Transient: LAN observation (cameras + power) failed",
                    exc_info=lan_error,
                )
        elif self._lan_tracker.record_success():
            logger.info(
                "LAN observation (cameras + power) connectivity restored after sustained outage"
            )
        if self.is_daily_poll():
            await self._retry_missing_cameras(DAILY_POLL_DEADLINE_S)
        if "left" in self.images and "right" in self.images:
            self.image = np.hstack(
                (np.array(self.images["left"]), np.array(self.images["right"]))
            )
        elif "left" in self.images:
            self.image = np.array(self.images["left"])
        elif "right" in self.images:
            self.image = np.array(self.images["right"])

        await self.get_plant_stats()

        if not self.df.empty:
            self.plant_areas = self.df["area"].to_numpy().flatten()  # type: ignore

            # self.df["clean_area"] is already computed in get_plant_stats now
            if "clean_area" in self.df.columns:
                clean_area = self.df["clean_area"].to_numpy()
                self.clean_areas.append(clean_area)

                # Update daily mean clean areas history
                current_local_date = self.get_local_time().replace(
                    second=0, microsecond=0
                )
                mean_area_this_step = (
                    np.mean(clean_area) if clean_area.size > 0 else 0.0
                )
                self.daily_mean_clean_areas[current_local_date] = float(
                    mean_area_this_step
                )

    def is_daylight(self):
        local_time = self.get_local_time()
        return 9 <= local_time.hour <= 20

    def _plant_stats_to_df(self, plant_stats) -> pd.DataFrame:
        """Convert CV plant_stats payload to a DataFrame (possibly empty)."""
        if plant_stats and not isinstance(plant_stats, list):
            # plant_stats is {pot_id: stats_dict, ...}
            stats_list = []
            for pot_id, stats in plant_stats.items():
                if stats and "error" not in stats:
                    stats["pot_id"] = pot_id
                    stats_list.append(stats)
            return pd.DataFrame(stats_list)
        if isinstance(plant_stats, list):
            return pd.DataFrame(plant_stats)
        return pd.DataFrame()

    def _reuse_last_df(self, reason: str) -> None:
        """Keep the last valid plant-stats df; never floor the policy on CV gaps."""
        if self.df.empty:
            logger.warning("%s; no prior df to reuse", reason)
        else:
            logger.warning("%s; reusing last valid df (n=%d)", reason, len(self.df))

    async def get_plant_stats(self):
        if not self.is_daylight():
            logger.debug("Not daylight, skipping plant stats.")
            return

        if not self.enable_cv_pipeline:
            logger.debug("CV pipeline disabled, skipping plant stats.")
            return

        assert self.image is not None, "Image must be fetched before processing."

        # Run on hourly clock boundaries or if the last run is overdue.
        now = self.get_time()
        on_boundary = now.minute == 0
        overdue = (
            self.last_cv_time is None or (now - self.last_cv_time) > self.cv_interval
        )
        if not (on_boundary or overdue):
            return

        session = await self._ensure_cv_session()
        response = None
        try:
            if self.cv_state is None:
                logger.debug("Running initial CV detect...")
                response = await self.cv_client.detect(session, self.image)
            else:
                logger.debug("Running CV propagate...")
                response = await self.cv_client.propagate(
                    session, self.image, self.cv_state
                )

            if not response:
                self._reuse_last_df("CV returned no response")
                return

            self.last_cv_time = now

            # Update state. A tracking state with zero pots is dead: propagate
            # only follows the pots it already has, so it would stay empty
            # forever (e.g. an initial detect on a stale pre-dawn frame). Drop
            # it so the next hourly run re-detects. Retrying on the hourly
            # schedule, not every minute, keeps a persistently empty zone to
            # one extra detect (two SAM3 sessions) per hour in the shared cache.
            if "pot_masks" in response and not response["pot_masks"]:
                logger.warning("CV found no pots; re-detecting on the next CV run")
                self.cv_state = None
            elif "state" in response:
                self.cv_state = response["state"]

            new_df = self._plant_stats_to_df(response.get("plant_stats", {}))
            if new_df.empty:
                self._reuse_last_df("CV returned empty plant_stats")
            else:
                self.df = new_df
                logger.debug(
                    "CV plant stats: n=%d, mean_clean_area=%.2f, iqm_log_clean_area=%.2f",
                    len(self.df),
                    mean_clean_area(self.df),
                    iqm_log_clean_area(self.df),
                )

            # Visualization
            if "visualization_data" in response and response["visualization_data"]:
                try:
                    vis_data = base64.b64decode(response["visualization_data"])
                    self.images["visualization"] = Image.open(io.BytesIO(vis_data))
                except Exception:
                    logger.warning(
                        "Failed to decode visualization image", exc_info=True
                    )

        except Exception:
            logger.exception("Error during CV processing")
            self._reuse_last_df("CV processing failed")

    async def get_power(self):
        if self.smart_plug_client is None or self.zone.smart_plug_host is None:
            return

        now = self.get_time()
        on_boundary = now.minute % 5 == 0
        overdue = (
            self.last_smart_plug_time is None
            or (now - self.last_smart_plug_time) > self.smart_plug_interval
        )
        if not (on_boundary or overdue):
            return

        try:
            reading = await self.smart_plug_client.read(self.zone.smart_plug_host)
        except Exception:
            self.power_record = dict.fromkeys(POWER_KEYS)
            raise

        self.last_smart_plug_time = now
        if reading is not None:
            self.power = reading
            self.power_record = reading
        else:
            self.power_record = dict.fromkeys(POWER_KEYS)

    def get_time(self):
        return datetime.now(tz=self.tz_utc)

    def get_local_time(self):
        return self.get_time().astimezone(self.tz)

    async def get_image(self):
        """Fetch images from cameras using aiohttp."""
        tasks = []
        session = await self._ensure_image_session()
        if self.zone.camera_left_url:
            tasks.append(self._fetch_image(session, self.zone.camera_left_url, "left"))
        if self.zone.camera_right_url:
            tasks.append(
                self._fetch_image(session, self.zone.camera_right_url, "right")
            )
        if tasks:
            await asyncio.gather(*tasks)

    async def _fetch_image(self, session, url, side):
        tracker = self._camera_trackers.setdefault(side, ConnectionIssueTracker())
        try:
            async with session.get(url) as response:
                image_data = await response.read()
                self.images[side] = Image.open(io.BytesIO(image_data))
                fresh = getattr(self, "_fresh_sides", None)
                if fresh is not None:
                    fresh.add(side)
                logger.debug(f"Successfully fetched image from {url}")
                if tracker.record_success():
                    logger.info(
                        f"Camera {side} ({url}) connectivity restored after sustained outage"
                    )
        except Exception:
            now = self.get_time()
            if tracker.record_failure(now):
                logger.warning(
                    f"Warning: {url} after retries, re-using previous image",
                    exc_info=True,
                )
            else:
                logger.debug(
                    f"Transient: {url} failed, re-using previous image", exc_info=True
                )

    async def put_action(self, action):
        """Send action to the lightbar using aiohttp."""
        last_calibrated_action = (
            self.zone.calibration.get_calibrated_action(action)
            if self.zone.calibration
            else action
        )

        last_calibrated_action = np.clip(last_calibrated_action, None, 1)
        action_to_send = np.tile(last_calibrated_action, (2, 1))

        try:
            session = await self._ensure_action_session()
            logger.debug(f"{self.zone.lightbar_url}: {action_to_send}")
            assert self.zone.lightbar_url is not None, "Lightbar URL must be set."
            await asyncio.wait_for(
                session.put(
                    self.zone.lightbar_url,
                    json={"array": action_to_send.tolist()},
                ),
                timeout=ACTION_BUDGET_S,
            )
            self.last_action = action
            self.last_calibrated_action = last_calibrated_action
            if self._lightbar_tracker.record_success():
                logger.info(
                    f"Lightbar ({self.zone.lightbar_url}) connectivity restored after sustained outage"
                )
        except Exception:
            now = self.get_time()
            should_alert = self._lightbar_tracker.record_failure(now)
            if not np.array_equal(action, self.last_action):
                if should_alert:
                    logger.exception(
                        f"Error: {self.zone.lightbar_url} after retries, re-using last action: {self.last_action}"
                    )
                else:
                    logger.debug(
                        f"Transient: {self.zone.lightbar_url} failed, re-using last action: {self.last_action}",
                        exc_info=True,
                    )
            else:
                if should_alert:
                    logger.warning(
                        f"Warning: {self.zone.lightbar_url} after retries, last action was identical",
                        exc_info=True,
                    )
                else:
                    logger.debug(
                        f"Transient: {self.zone.lightbar_url} failed, last action was identical",
                        exc_info=True,
                    )

    async def start(self):
        logger.debug(f"Local time: {self.get_local_time()}. Step 0")
        self.n_step = 0
        self.clean_areas = []
        self.plant_cleaning_states = []  # Reset cleaning states on start
        self.daily_mean_clean_areas = defaultdict(float)
        observation = await self.get_raw_observation()
        self.last_step_time = self.get_time()
        self.n_step = 1
        return observation, self.get_info()

    async def step(self, action: np.ndarray):
        logger.debug(
            f"Local time: {self.get_local_time()}. Step {self.n_step} with action {action}"
        )
        if np.array_equal(action, BALANCED_ACTION_105):
            self.dli += 1.0
        elif np.array_equal(action, DIM_ACTION):
            self.dli += 0.5
        if self.get_local_time().hour == 9 and self.get_local_time().minute == 0:
            self.dli = 0.0
        await self.put_action(action)

        terminal = self.get_terminal()

        # Sleep until the next minute
        await self.sleep_until_next_step(self.duration)
        observation = await self.get_raw_observation()
        reward = self.reward_function()
        current_time = self.get_time()
        if self.last_step_time:
            cycle_time = current_time - self.last_step_time
            warning_threshold = self.duration * 5
            if cycle_time > warning_threshold:
                logger.warning(
                    f"Cycle time ({cycle_time}) exceeded threshold ({warning_threshold})"
                )
            elif cycle_time > self.duration:
                logger.debug(
                    f"Cycle time ({cycle_time}) exceeded duration ({self.duration})"
                )
        self.last_step_time = current_time
        area = mean_clean_area(observation.df)
        iqm_area = iqm_log_clean_area(observation.df)
        logger.debug(
            f"Local time: {self.get_local_time()}. Step {self.n_step} completed. "
            f"Reward: {reward}, Terminal: {terminal}, "
            f"mean_clean_area: {area:.2f}, iqm_log_clean_area: {iqm_area:.2f}"
        )
        self.n_step += 1

        return reward, observation, terminal, self.get_info()

    def get_next_step_time(self, duration: timedelta):
        duration_s = duration.total_seconds()
        wake_time = datetime.fromtimestamp(
            (self.get_time().timestamp() // duration_s + 1) * duration_s, tz=self.tz_utc
        )
        return wake_time

    async def sleep_until(self, wake_time: datetime):
        time_left = wake_time - self.get_time()
        logger.debug(f"Sleeping until {wake_time.astimezone(self.tz)} (in {time_left})")
        await asyncio.sleep(time_left.total_seconds())

    async def sleep_until_next_step(self, duration: timedelta):
        next_step_time = self.get_next_step_time(duration)
        await self.sleep_until(next_step_time)

    def get_info(self):
        if self.df.empty:
            info = {
                "df": self.df,
                "env_time": self.time.timestamp(),
            }
        else:
            info = {
                "df": self.df,
                "mean_clean_area": np.mean(self.clean_areas[-1]),
                "iqm_log_clean_area": iqm_log_clean_area(self.df),
                "env_time": self.time.timestamp(),
            }
        info.update(self.power_record)
        return info

    def get_terminal(self) -> bool:
        return False

    def reward_function(self):
        today_morning_local_date = self.get_local_time().replace(
            hour=9, minute=0, second=0, microsecond=0
        )
        yesterday_morning_local_date = today_morning_local_date - timedelta(days=1)

        today_morning_mean_area = self.daily_mean_clean_areas.get(
            today_morning_local_date, 0.0
        )
        yesterday_morning_mean_area = self.daily_mean_clean_areas.get(
            yesterday_morning_local_date, 0.0
        )

        if yesterday_morning_mean_area == 0:
            logger.debug(
                "Yesterday's morning mean area is 0 (today=%.2f), returning 0 reward.",
                today_morning_mean_area,
            )
            return 0.0

        # if reward only @ 9:00 AM
        local_time = self.time.astimezone(self.tz)
        if self.sparse_reward and not (local_time.hour == 9 and local_time.minute == 0):
            logger.debug(f"Returning sparse reward of 0 at {local_time}")
            return 0.0

        reward = np.log(today_morning_mean_area + 1) - np.log(
            yesterday_morning_mean_area + 1
        )
        logger.debug(
            "Area reward: today_morning=%.2f, yesterday_morning=%.2f, reward=%.4f",
            today_morning_mean_area,
            yesterday_morning_mean_area,
            reward,
        )

        if np.isnan(reward):
            logger.debug(
                f"Reward is nan: {today_morning_mean_area}, {yesterday_morning_mean_area}"
            )
            reward = 0.0

        return reward

    async def close(self):
        """Close the environment and clean up resources."""
        for attr in ("action_session", "image_session", "cv_session"):
            session = getattr(self, attr, None)
            if session is None:
                continue
            try:
                await session.close()
                logger.debug(f"Closed aiohttp {attr} for zone {self.zone.identifier}")
            except Exception as e:
                logger.exception(
                    f"Error closing aiohttp {attr} for zone {self.zone.identifier}: {str(e)}"
                )
            setattr(self, attr, None)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("action_session", None)
        state.pop("image_session", None)
        state.pop("cv_session", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # No valid plant stats yet means the saved tracking state never found
        # anything usable; re-detect once instead of propagating it.
        df = self.__dict__.get("df")
        if df is None or df.empty:
            self.cv_state = None
        self.action_session = None
        self.image_session = None
        self.cv_session = None
