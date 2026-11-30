import logging
from unittest.mock import MagicMock, patch

import pytest

from utils import discord_alert
from utils.discord_alert import MAX_TEXT_LENGTH, MAX_TITLE_LENGTH, send_discord_alert


def test_send_discord_alert_posts_embed():
    response = MagicMock(status_code=204, text="")
    with (
        patch.dict("os.environ", {"DISCORD_WEBHOOK_URL": "https://example.test/hook"}),
        patch("utils.discord_alert.requests.post", return_value=response) as mock_post,
    ):
        send_discord_alert(
            "Disk filling up",
            "zone 4 is at 91%",
            level="warn",
            run_name="amber-dawn-12",
        )

    mock_post.assert_called_once()
    args, kwargs = mock_post.call_args
    assert args[0] == "https://example.test/hook"
    embed = kwargs["json"]["embeds"][0]
    assert embed["title"] == "Disk filling up"
    assert embed["description"] == "zone 4 is at 91%"
    assert embed["color"] == 0xE67E22
    assert embed["footer"]["text"] == "amber-dawn-12 · WARN"
    assert kwargs["json"]["allowed_mentions"] == {"parse": []}
    assert kwargs["timeout"] == 10


def test_send_discord_alert_overflow():
    response = MagicMock(status_code=204, text="")
    title = "T" * (MAX_TITLE_LENGTH + 44)
    text = "A" * 3000 + "B" * 3000
    with (
        patch.dict("os.environ", {"DISCORD_WEBHOOK_URL": "https://example.test/hook"}),
        patch("utils.discord_alert.requests.post", return_value=response) as mock_post,
    ):
        send_discord_alert(title, text)

    embed = mock_post.call_args.kwargs["json"]["embeds"][0]
    assert embed["title"] == "T" * MAX_TITLE_LENGTH
    assert len(embed["description"]) == MAX_TEXT_LENGTH
    assert embed["description"].startswith(("T" * 44) + "\nA")
    assert embed["description"].endswith("B")
    assert "..." in embed["description"]


def test_send_discord_alert_skips_when_unset(caplog):
    with (
        patch.dict("os.environ", {"DISCORD_WEBHOOK_URL": ""}),
        patch("utils.discord_alert.requests.post") as mock_post,
        caplog.at_level(logging.WARNING, logger="discord_webhook"),
    ):
        send_discord_alert("hello")
        send_discord_alert("hello again")
    mock_post.assert_not_called()
    assert [record.levelno for record in caplog.records] == [
        logging.WARNING,
        logging.WARNING,
    ]


def test_send_discord_alert_raises_on_http_error_without_url():
    response = MagicMock(status_code=401, text="unauthorized")
    with (
        patch.dict(
            "os.environ", {"DISCORD_WEBHOOK_URL": "https://example.test/secret"}
        ),
        patch("utils.discord_alert.requests.post", return_value=response),
        pytest.raises(RuntimeError, match="HTTP 401") as exc,
    ):
        send_discord_alert("nope")
    assert "example.test" not in str(exc.value)


def test_send_discord_alert_hides_webhook_on_network_error():
    with (
        patch.dict(
            "os.environ", {"DISCORD_WEBHOOK_URL": "https://example.test/secret"}
        ),
        patch(
            "utils.discord_alert.requests.post",
            side_effect=discord_alert.requests.ConnectionError(
                "failed calling https://example.test/secret"
            ),
        ),
        pytest.raises(RuntimeError, match="ConnectionError") as exc,
    ):
        send_discord_alert("nope")
    assert "example.test" not in str(exc.value)
    assert exc.value.__cause__ is None


def test_send_discord_alert_wraps_tracebacks():
    response = MagicMock(status_code=204, text="")
    with (
        patch.dict("os.environ", {"DISCORD_WEBHOOK_URL": "https://example.test/hook"}),
        patch("utils.discord_alert.requests.post", return_value=response) as mock_post,
    ):
        send_discord_alert("boom", "Traceback: line", level="error", code_block=True)
    description = mock_post.call_args.kwargs["json"]["embeds"][0]["description"]
    assert description.startswith("```\n")
    assert "Traceback: line" in description
    assert description.endswith("\n```")
