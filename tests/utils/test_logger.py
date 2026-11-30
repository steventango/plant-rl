import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from utils.logger import DiscordAlertHandler, log


@pytest.fixture
def mock_wandb_run():
    run = MagicMock()
    return run


def _isolated_logger(name: str) -> logging.Logger:
    isolated = logging.getLogger(name)
    isolated.handlers.clear()
    isolated.propagate = False
    isolated.setLevel(logging.DEBUG)
    return isolated


def test_discord_alert_handler_includes_run_name():
    isolated = _isolated_logger("test.discord.run_name")
    with patch("utils.logger.send_discord_alert") as mock_send:
        isolated.addHandler(DiscordAlertHandler(run_name="amber-dawn-12"))
        isolated.warning("Test warning message")
        mock_send.assert_called_once_with(
            title="Test warning message",
            text="",
            level="warn",
            webhook_url=None,
            code_block=False,
            run_name="amber-dawn-12",
        )


def test_discord_alert_handler_debug():
    isolated = _isolated_logger("test.discord.debug")
    with patch("utils.logger.send_discord_alert") as mock_send:
        isolated.addHandler(DiscordAlertHandler())
        isolated.debug("Test debug message")
        mock_send.assert_not_called()


def test_discord_alert_handler_info():
    isolated = _isolated_logger("test.discord.info")
    with patch("utils.logger.send_discord_alert") as mock_send:
        isolated.addHandler(DiscordAlertHandler())
        isolated.info("Test info message")
        mock_send.assert_called_once_with(
            title="Test info message",
            text="",
            level="info",
            webhook_url=None,
            code_block=False,
            run_name=None,
        )


def test_discord_alert_handler_warning():
    isolated = _isolated_logger("test.discord.warning")
    with patch("utils.logger.send_discord_alert") as mock_send:
        isolated.addHandler(DiscordAlertHandler())
        isolated.warning("Test warning message")
        mock_send.assert_called_once_with(
            title="Test warning message",
            text="",
            level="warn",
            webhook_url=None,
            code_block=False,
            run_name=None,
        )


def test_discord_alert_handler_error():
    isolated = _isolated_logger("test.discord.error")
    with patch("utils.logger.send_discord_alert") as mock_send:
        isolated.addHandler(DiscordAlertHandler())
        isolated.error("Test error message")
        mock_send.assert_called_once_with(
            title="Test error message",
            text="",
            level="error",
            webhook_url=None,
            code_block=False,
            run_name=None,
        )


def test_discord_alert_handler_exception():
    isolated = _isolated_logger("test.discord.exception")
    with patch("utils.logger.send_discord_alert") as mock_send:
        isolated.addHandler(DiscordAlertHandler())
        try:
            raise ValueError("Test exception")
        except ValueError as e:
            isolated.exception(e)

    kwargs = mock_send.call_args.kwargs
    assert kwargs["title"] == "Test exception"
    assert kwargs["level"] == "error"
    assert kwargs["code_block"] is True
    assert "ValueError: Test exception" in kwargs["text"]
    assert "Traceback (most recent call last):" in kwargs["text"]
    assert 'raise ValueError("Test exception")' in kwargs["text"]


def test_log_function_with_mock_env(mock_wandb_run):
    env = MagicMock()
    glue = MagicMock()
    s = {"state_key": "state_value"}
    a = {"action_key": "action_value"}
    info = {"info_key": "info_value"}
    log(env, glue, mock_wandb_run, s, a, info, is_mock_env=True)
    mock_wandb_run.log.assert_called()


def test_log_function_with_real_env(mock_wandb_run):
    env = MagicMock()
    env.time.minute = 0
    env.image = np.zeros((10, 10, 3), dtype=np.uint8)
    env.images = {"warped": env.image}
    env.detections.xyxy = np.array([[0, 0, 1, 1]])
    env.detections.confidence = np.array([0.5])
    env.detections.class_id = np.array([0])
    env.detections.mask = np.zeros((1, 1), dtype=bool)
    glue = MagicMock()
    s = {"state_key": "state_value"}
    a = {"action_key": "action_value"}
    info = {"info_key": "info_value"}
    log(env, glue, mock_wandb_run, s, a, info, is_mock_env=False)
    mock_wandb_run.log.assert_called()


def test_log_function_with_dataframe(mock_wandb_run):
    env = MagicMock()
    glue = MagicMock()
    s = {"state_key": "state_value"}
    a = {"action_key": "action_value"}
    info = {"dataframe": pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})}
    log(env, glue, mock_wandb_run, s, a, info, is_mock_env=True)
    mock_wandb_run.log.assert_called()


def test_log_function_with_reward_terminal_return_episode(mock_wandb_run):
    env = MagicMock()
    glue = MagicMock()
    s = {"state_key": "state_value"}
    a = {"action_key": "action_value"}
    info = {"info_key": "info_value"}
    r = 1.0
    t = True
    episodic_return = 10.0
    episode = 1
    log(
        env,
        glue,
        mock_wandb_run,
        s,
        a,
        info,
        is_mock_env=True,
        r=r,
        t=t,
        episodic_return=episodic_return,
        episode=episode,
    )
    mock_wandb_run.log.assert_called()
