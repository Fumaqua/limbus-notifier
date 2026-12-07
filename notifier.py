"""Discord Webhook 分段推播模組。"""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)

DISCORD_EMBED_SAFE_LIMIT = 2000
DISCORD_TITLE_LIMIT = 256
_GALLERY_SIZE = 4  # Discord 單一相簿最多顯示 4 張
_MAX_IMAGES = 12
_FALLBACK_URL = "https://store.steampowered.com/news/app/1973530"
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


def _format_discord_timestamp(published_at: str) -> str:
    """將原文發佈時間轉換為 Discord 原生動態時間戳字串。"""
    raw = published_at.strip()
    if not raw:
        return ""
    dt: datetime | None = None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    ts = int(dt.timestamp())
    return f"🕒 原文時間：<t:{ts}:f>（<t:{ts}:R>）"


class DiscordNotifier:
    """透過 Discord Webhook 發送 Embed 卡片並支援自動分段。"""

    def __init__(
        self,
        webhook_urls: str | list[str],
        chunk_limit: int = DISCORD_EMBED_SAFE_LIMIT,
    ) -> None:
        if isinstance(webhook_urls, str):
            webhook_urls = [webhook_urls]
        self.webhook_urls = [u.strip() for u in webhook_urls if u and u.strip()]
        self.chunk_limit = chunk_limit

    @staticmethod
    def _post(webhook_url: str, embeds: list[dict[str, Any]]) -> None:
        payload = {"embeds": embeds}
        resp = requests.post(webhook_url, json=payload, timeout=20)
        if resp.status_code == 429:
            retry_after = float(resp.json().get("retry_after", 2.0))
            logger.warning("觸發 Discord Rate Limit，等待 %.2f 秒後重試...", retry_after)
            time.sleep(retry_after)
            resp = requests.post(webhook_url, json=payload, timeout=20)
        if not resp.ok:
            logger.error("Discord Webhook 回應異常 (%s): %s", resp.status_code, resp.text[:500])
        resp.raise_for_status()

    def build_messages(self, item: dict[str, Any], translated_text: str) -> list[list[dict[str, Any]]]:
        """組出要發送的訊息清單（每則訊息是一組 Embed）。

        - 文字依換行切段，每段一則訊息。
        - 原文圖片以 Discord 相簿形式附上：同一則訊息中 url 相同的 Embed 會合併成最多 4 張的圖片牆。
          前 4 張附在第一則訊息，其餘每 4 張一則，接在文字之後發送。
        """
        source = item.get("source", "steam").lower()
        meta = _SOURCE_META.get(source, {"label": source.upper(), "color": 0x99AAB5})
        title = (item.get("title") or "Limbus Company 官方情報").strip()
        url = (item.get("url") or "").strip() or _FALLBACK_URL
        image_urls: list[str] = (item.get("image_urls") or [])[:_MAX_IMAGES]
        published_at = (item.get("published_at") or "").strip()

        timestamp_header = _format_discord_timestamp(published_at)
        body = f"{timestamp_header}\n\n{translated_text.strip()}" if timestamp_header else translated_text

        chunks = split_text_by_newlines(body, max_length=self.chunk_limit)
        total = len(chunks)
        image_groups = [
            image_urls[i : i + _GALLERY_SIZE] for i in range(0, len(image_urls), _GALLERY_SIZE)
        ]

        attach_first_gallery = total == 1 and bool(image_groups)
        messages: list[list[dict[str, Any]]] = []
        for idx, chunk in enumerate(chunks):
            suffix = "" if total == 1 else f" ({idx + 1}/{total})"
            embed: dict[str, Any] = {
                "title": _truncate_title(title, suffix=suffix),
                "url": url,
                "description": chunk,
                "color": meta["color"],
                "footer": {"text": f"來源：{meta['label']}"},
            }
            embeds = [embed]
            if idx == 0:
                if published_at:
                    embed["timestamp"] = published_at
                if attach_first_gallery:
                    first_group = image_groups[0]
                    embed["image"] = {"url": first_group[0]}
                    embeds.extend({"url": url, "image": {"url": u}} for u in first_group[1:])
            messages.append(embeds)

        remaining_groups = image_groups[1:] if attach_first_gallery else image_groups
        start_idx = 2 if attach_first_gallery else 1
        for n, group in enumerate(remaining_groups, start=start_idx):
            embeds = [
                {
                    "title": _truncate_title(title, suffix=f"（附圖 {n}/{len(image_groups)}）"),
                    "url": url,
                    "color": meta["color"],
                    "image": {"url": group[0]},
                }
            ]
            embeds.extend({"url": url, "image": {"url": u}} for u in group[1:])
            messages.append(embeds)

        return messages

    def send(self, item: dict[str, Any], translated_text: str) -> None:
        """將翻譯結果（含原文圖片）推播至所有 Discord Webhook。

        只要有任一個 Webhook 成功就視為推播完成；全部失敗才拋出例外讓主程式下次重試。
        """
        title = (item.get("title") or "").strip()
        messages = self.build_messages(item, translated_text)
        success = 0

        for w_idx, webhook_url in enumerate(self.webhook_urls, start=1):
            try:
                for m_idx, embeds in enumerate(messages, start=1):
                    self._post(webhook_url, embeds)
                    logger.info(
                        "已發送至 Webhook #%d (%d/%d): %s", w_idx, m_idx, len(messages), title
                    )
                    if m_idx < len(messages):
                        time.sleep(1)
                success += 1
            except requests.RequestException:
                logger.exception("發送至 Webhook #%d 失敗：%s", w_idx, title)
            if w_idx < len(self.webhook_urls):
                time.sleep(1)

        if success == 0:
            raise RuntimeError("所有 Discord Webhook 皆發送失敗。")
