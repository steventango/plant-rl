import logging
import time

import numpy as np
import pandas as pd
import wandb.errors.errors
from wandb.sdk.wandb_alerts import AlertLevel
from wandb.sdk.wandb_run import Run

import wandb

logger = logging.getLogger(__name__)
plant_rl_logger = logging.getLogger("plant_rl")
# logger.setLevel(logging.DEBUG)


def expand(key, value, filter_indices=None):
    if isinstance(value, np.ndarray):
        result = {}
        for idx in np.ndindex(value.shape):
            idx_str = ".".join(map(str, idx))
            if filter_indices is not None and idx not in filter_indices:
                continue
            result[f"{key}.{idx_str}"] = value[idx]
        return result
    if isinstance(value, (list, tuple)):
        result = {}
        for i, v in enumerate(value):
            if filter_indices is not None and (i,) not in filter_indices:
                continue
            result[f"{key}.{i}"] = v
        return result
    else:
        return {key: value}


def log(
    env,
    glue,
    wandb_run,
    s,
    a,
    info,
    is_mock_env: bool = False,
    r=None,
    t=None,
    episodic_return=None,
    episode=None,
):
    if a is not None:
        plant_rl_logger.debug("agent_action: %s", np.asarray(a))

    start_time = time.time()
    expanded_info = {}
    state_indices_to_log = [(0,), (3,), (28,), (33,), (38,), (39,), (40,), (41,)]
    for key, value in info.items():
        if isinstance(value, pd.DataFrame):
            continue
        elif isinstance(value, np.ndarray):
            if key == "agent_state":
                expanded_info.update(
                    expand(key, value, filter_indices=state_indices_to_log)
                )
            else:
                expanded_info.update(expand(key, value))
        else:
            expanded_info.update(expand(key, value))
    data = {
        **expand("state", s, filter_indices=state_indices_to_log),
        **expand("agent_action", a),
        "steps": glue.num_steps,
        **expanded_info,
    }
    if hasattr(env, "last_action"):
        data.update(expand("action", env.last_action))
    if hasattr(env, "last_calibrated_action"):
        data.update(expand("calibrated_action", env.last_calibrated_action))
    if hasattr(env, "time"):
        data["time"] = env.time.timestamp()

    if not is_mock_env and env.time.minute % 10 == 0:
        if hasattr(env, "image"):
            data["raw_image"] = wandb.Image(env.image, file_type="jpg")

        if hasattr(env, "images") and "visualization" in env.images:
            data["visualization"] = wandb.Image(
                env.images["visualization"], file_type="jpg"
            )

    if r is not None:
        data["reward"] = r
    if t is not None:
        data["terminal"] = t
    if episodic_return is not None:
        data["return"] = episodic_return
    if episode is not None:
        data["episode"] = episode
    try:
        wandb_run.log(data)
    except wandb.errors.errors.AuthenticationError as e:
        try:
            logger.warning(f"Failed to log data to wandb: {e}")
        except Exception:
            pass

    end_time = time.time()
    log_time = end_time - start_time
    if not is_mock_env:
        logger.debug(f"Logging data to wandb took {log_time:.4f} seconds")


MAX_TITLE_LENGTH = 64
MAX_TEXT_LENGTH = 4048


class WandbAlertHandler(logging.Handler):
    def __init__(self, run: Run, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.run = run

    def emit(self, record: logging.LogRecord):
        try:
            msg = self.format(record)
            level = None
            if record.levelno >= logging.ERROR:
                level = AlertLevel.ERROR
            elif record.levelno >= logging.WARNING:
                level = AlertLevel.WARN
            elif record.levelno >= logging.INFO:
                level = AlertLevel.INFO
            else:
                return
            parts = str(msg).split("\n", 1)
            title = parts[0]
            text = parts[1] if len(parts) > 1 else ""
            if len(title) > MAX_TITLE_LENGTH:
                text = f"{title[MAX_TITLE_LENGTH:]}\n{text}"
                title = title[:MAX_TITLE_LENGTH]
            if record.exc_info:
                text = f"```{text}```"
            if len(text) > MAX_TEXT_LENGTH:
                half_length = (MAX_TEXT_LENGTH) // 2 - 3
                text = text[:half_length] + "..." + text[-half_length:]
            self.run.alert(
                title=title,
                text=text,
                level=level,
                wait_duration=1,
            )
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)
