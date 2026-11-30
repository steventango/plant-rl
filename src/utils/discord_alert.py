from __future__ import annotations

import logging
import os

import requests

logger = logging.getLogger("discord_webhook")

MAX_TITLE_LENGTH = 256
MAX_TEXT_LENGTH = 4096

LEVEL_COLORS = {
    "info": 0x3498DB,
    "warn": 0xE67E22,
    "error": 0xE74C3C,
}


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = "..."
    half = (limit - len(marker)) // 2
    if half <= 0:
        return text[:limit]
    tail = limit - half - len(marker)
    return text[:half] + marker + text[-tail:]


def send_discord_alert(
    title: str,
    text: str = "",
    level: str = "info",
    webhook_url: str | None = None,
    code_block: bool = False,
    run_name: str | None = None,
) -> None:
    """Post an alert embed to the Discord webhook in DISCORD_WEBHOOK_URL."""
    url = webhook_url if webhook_url is not None else os.getenv("DISCORD_WEBHOOK_URL")
    if not url:
        logger.warning("DISCORD_WEBHOOK_URL is not set; skipping Discord alert")
        return

    title = title.replace("\r", " ").replace("\n", " ").strip() or "(no message)"
    text = text.strip("\n")
    if len(title) > MAX_TITLE_LENGTH:
        overflow = title[MAX_TITLE_LENGTH:]
        title = title[:MAX_TITLE_LENGTH]
        text = f"{overflow}\n{text}" if text else overflow

    if code_block and text:
        overhead = len("```\n\n```")
        text = _truncate(text, MAX_TEXT_LENGTH - overhead)
        text = f"```\n{text}\n```"
    elif text:
        text = _truncate(text, MAX_TEXT_LENGTH)

    footer = level.upper()
    if run_name:
        footer = f"{run_name} · {footer}"
    embed: dict[str, object] = {
        "title": title,
        "color": LEVEL_COLORS.get(level, LEVEL_COLORS["info"]),
        "footer": {"text": footer[:2048]},
    }
    if text:
        embed["description"] = text

    try:
        response = requests.post(
            url,
            json={
                "username": "plant-rl",
                "allowed_mentions": {"parse": []},
                "embeds": [embed],
            },
            timeout=10,
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Discord webhook request failed: {type(exc).__name__}"
        ) from None
    if response.status_code >= 400:
        body = response.text[:300]
        raise RuntimeError(
            f"Discord webhook failed with HTTP {response.status_code}: {body}"
        )
