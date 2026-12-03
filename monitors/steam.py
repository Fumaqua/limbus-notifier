"""Steam News API 監控模組。"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from typing import Any

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

STEAM_NEWS_API_URL = "https://api.steampowered.com/ISteamNews/GetNewsForApp/v2/"
STEAM_CLAN_IMAGE_BASE = "https://clan.fastly.steamstatic.com/images"
# 新版 Steam BBCode：[img src="..."][/img]
_BBCODE_IMG_SRC_RE = re.compile(r"\[img\s+src=[\"']?([^\"'\]\s]+)[\"']?[^\]]*\](?:\[/img\])?", re.IGNORECASE)

_BBCODE_IMG_RE = re.compile(r"\[img\](.*?)\[/img\]", re.IGNORECASE | re.DOTALL)
_BBCODE_YT_RE = re.compile(r"\[previewyoutube=([A-Za-z0-9_-]+)[^\]]*\](?:\[/previewyoutube\])?", re.IGNORECASE)
_BBCODE_URL_RE = re.compile(r"\[url=(.*?)\](.*?)\[/url\]", re.IGNORECASE | re.DOTALL)
_BBCODE_SIMPLE_TAG_RE = re.compile(r"\[/?[a-zA-Z0-9*=_-]+\]")


def _clean_steam_content(raw_contents: str) -> tuple[str, list[str]]:
    """清理 Steam BBCode 與 HTML 標籤，並擷取圖片連結。"""
    if not raw_contents:
        return "", []

    content = raw_contents.replace("{STEAM_CLAN_IMAGE}", STEAM_CLAN_IMAGE_BASE)

    image_urls: list[str] = []
    seen_urls: set[str] = set()

    def _add_image(url: str) -> None:
        cleaned = url.strip()
        if cleaned and cleaned.startswith(("http://", "https://")) and cleaned not in seen_urls:
            seen_urls.add(cleaned)
            image_urls.append(cleaned)

    # 1. 擷取 BBCode [img]...[/img] 與 [img src="..."]
    for match in _BBCODE_IMG_RE.findall(content):
        _add_image(match)
    content = _BBCODE_IMG_RE.sub("", content)
    for match in _BBCODE_IMG_SRC_RE.findall(content):
        _add_image(match)
    content = _BBCODE_IMG_SRC_RE.sub("", content)

    # 1.5 解析 Steam 內嵌 YouTube 影片，轉為連結並附上封面縮圖
    def _replace_yt(m: re.Match[str]) -> str:
        vid = m.group(1)
        _add_image(f"https://img.youtube.com/vi/{vid}/hqdefault.jpg")
        return f"\nhttps://www.youtube.com/watch?v={vid}\n"

    content = _BBCODE_YT_RE.sub(_replace_yt, content)

    # 2. 解析 HTML 中的 <img> 並轉換為純文字
    soup = BeautifulSoup(content, "html.parser")
    for img in soup.find_all("img"):
        src = img.get("src")
        if isinstance(src, str):
            _add_image(src)
        img.decompose()

    for br in soup.find_all("br"):
        br.replace_with("\n")

    for block in soup.find_all(["p", "div", "li", "h1", "h2", "h3", "h4"]):
        block.insert_after("\n")

    text = soup.get_text()

    # 3. 轉換常見 BBCode
    text = _BBCODE_URL_RE.sub(r"\2 (\1)", text)
    text = re.sub(r"\[\*\]", "• ", text)
    text = re.sub(r"\[hr\]", "\n---\n", text, flags=re.IGNORECASE)
    text = re.sub(r"\[/?(?:h1|h2|h3|list|olist|quote|code)\]", "\n", text, flags=re.IGNORECASE)
    text = _BBCODE_SIMPLE_TAG_RE.sub("", text)

    # 4. 正規化換行與空白
    lines = [line.strip() for line in text.splitlines()]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()

    return normalized, image_urls


def fetch_steam_news(app_id: str = "1973530", count: int = 5) -> list[dict[str, Any]]:
    """抓取 Steam 官方公告並回傳標準化字典列表（依發佈時間由舊到新排序）。"""
    params = {
        "appid": app_id,
        "count": count,
        "maxlength": 0,
        "_t": int(time.time()),
    }
    headers = {
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
    }
    response = requests.get(
        STEAM_NEWS_API_URL,
        params=params,
        headers=headers,
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()

    news_items = payload.get("appnews", {}).get("newsitems", [])
    results: list[dict[str, Any]] = []

    for item in news_items:
        feed_type = item.get("feed_type")
        feed_name = item.get("feedname", "")
        if feed_type != 1 and feed_name != "steam_community_announcements":
            continue

        gid = str(item.get("gid", "")).strip()
        if not gid:
            continue

        text, image_urls = _clean_steam_content(item.get("contents", ""))
        timestamp = item.get("date")
        published_at = (
            datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat()
            if timestamp is not None
            else ""
        )

        results.append(
            {
                "id": gid,
                "source": "steam",
                "title": (item.get("title") or "Steam 官方公告").strip(),
                "url": (item.get("url") or "").strip(),
                "text": text,
                "image_urls": image_urls,
                "published_at": published_at,
                "_sort_ts": int(timestamp or 0),
            }
        )

    results.sort(key=lambda x: x["_sort_ts"])
    for item in results:
        item.pop("_sort_ts", None)

    logger.info("Steam 取得 %d 筆官方公告。", len(results))
    return results
