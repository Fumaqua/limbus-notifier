"""Discord Webhook 分段推播模組。"""

from __future__ import annotations

import logging
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)

DISCORD_EMBED_SAFE_LIMIT = 3800
DISCORD_TITLE_LIMIT = 256
_SOURCE_META = {
    "steam": {"label": "Steam 官方公告", "color": 0x1B2838},
    "twitter": {"label": "X (Twitter) @LimbusCompany_B", "color": 0x1DA1F2},
}


def split_text_by_newlines(text: str, max_length: int = DISCORD_EMBED_SAFE_LIMIT) -> list[str]:
    """依換行符號切段長文，確保每段不超過安全字數上限。"""
    stripped = text.strip()
    if not stripped:
        return ["（無內容）"]
    if len(stripped) <= max_length:
        return [stripped]

    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0

    for line in stripped.split("\n"):
        # 若單行本身超過上限，先將目前累積內容送出，再將該行硬切
        if len(line) > max_length:
            if current_lines:
                chunks.append("\n".join(current_lines))
                current_lines = []
                current_len = 0
            for i in range(0, len(line), max_length):
                chunks.append(line[i : i + max_length])
            continue

        added_len = len(line) + (1 if current_lines else 0)
        if current_len + added_len > max_length:
            chunks.append("\n".join(current_lines))
            current_lines = [line]
            current_len = len(line)
        else:
            current_lines.append(line)
            current_len += added_len

    if current_lines:
        chunks.append("\n".join(current_lines))

    return chunks


def _truncate_title(title: str, suffix: str = "") -> str:
    """確保 Embed 標題不超過 Discord 256 字元限制。"""
    max_base = DISCORD_TITLE_LIMIT - len(suffix)
    if len(title) <= max_base:
        return f"{title}{suffix}"
    return f"{title[: max_base - 3]}...{suffix}"


class DiscordNotifier:
    """透過 Discord Webhook 發送 Embed 卡片並支援自動分段。"""

    def __init__(self, webhook_url: str, chunk_limit: int = DISCORD_EMBED_SAFE_LIMIT) -> None:
        self.webhook_url = webhook_url
        self.chunk_limit = chunk_limit

    def _post_embed(self, embed: dict[str, Any]) -> None:
        payload = {"embeds": [embed]}
        resp = requests.post(self.webhook_url, json=payload, timeout=20)
        if resp.status_code == 429:
            retry_after = float(resp.json().get("retry_after", 2.0))
            logger.warning("觸發 Discord Rate Limit，等待 %.2f 秒後重試...", retry_after)
            time.sleep(retry_after)
            resp = requests.post(self.webhook_url, json=payload, timeout=20)
        resp.raise_for_status()

    def send(self, item: dict[str, Any], translated_text: str) -> None:
        """將翻譯結果分段推播至 Discord Webhook。"""
        source = item.get("source", "steam").lower()
        meta = _SOURCE_META.get(source, {"label": source.upper(), "color": 0x99AAB5})
        title = (item.get("title") or "Limbus Company 官方情報").strip()
        url = (item.get("url") or "").strip()
        image_urls: list[str] = item.get("image_urls") or []
        published_at = (item.get("published_at") or "").strip()

        chunks = split_text_by_newlines(translated_text, max_length=self.chunk_limit)
        total = len(chunks)

        for idx, chunk in enumerate(chunks):
            is_first = idx == 0
            suffix = "" if total == 1 else f" ({idx + 1}/{total})"
            embed: dict[str, Any] = {
                "title": _truncate_title(title, suffix=suffix),
                "description": chunk,
                "color": meta["color"],
                "footer": {"text": f"來源：{meta['label']}"},
            }

            if url:
                embed["url"] = url
            if is_first and image_urls:
                embed["image"] = {"url": image_urls[0]}
            if is_first and published_at:
                embed["timestamp"] = published_at

            self._post_embed(embed)
            logger.info("已發送 Discord Embed (%d/%d): %s", idx + 1, total, title)

            if idx < total - 1:
                time.sleep(1)
