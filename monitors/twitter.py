"""X (Twitter) RSS 監控與短網址還原模組。"""

from __future__ import annotations

import logging
import re
import time
from calendar import timegm
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import feedparser
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

_TCO_URL_RE = re.compile(r"https?://t\.co/[A-Za-z0-9]+")
_ANY_URL_RE = re.compile(r"https?://[^\s<>\"']+")
_USER_AGENT = "LimbusNotifier/1.0 (+https://github.com/limbus-notifier)"


def resolve_short_url(url: str, timeout: int = 10) -> str:
    """透過 HEAD/GET 請求（允許 Redirect）還原短網址。"""
    try:
        resp = requests.head(
            url,
            allow_redirects=True,
            timeout=timeout,
            headers={"User-Agent": _USER_AGENT},
        )
        if resp.status_code in (403, 405) or resp.url == url:
            resp = requests.get(
                url,
                allow_redirects=True,
                timeout=timeout,
                stream=True,
                headers={"User-Agent": _USER_AGENT},
            )
            resp.close()
        return resp.url or url
    except requests.RequestException as exc:
        logger.debug("還原短網址失敗 (%s): %s", url, exc)
        return url


def _is_steam_announcement_url(url: str) -> bool:
    """判斷網址是否指向 Steam 公告頁面。"""
    parsed = urlparse(url.lower())
    host = parsed.netloc
    path = parsed.path
    if "steampowered.com" in host and "/news" in path:
        return True
    if "steamcommunity.com" in host and ("/announcements" in path or "/games/" in path):
        return True
    return False


def _expand_tco_links(text: str) -> tuple[str, bool]:
    """還原內文中的所有 t.co 短網址，並檢查內文（含原本已展開網址）是否包含 Steam 公告連結。"""
    tco_links = list(dict.fromkeys(_TCO_URL_RE.findall(text)))
    updated_text = text

    for short_url in tco_links:
        resolved = resolve_short_url(short_url)
        updated_text = updated_text.replace(short_url, resolved)

    all_urls = _ANY_URL_RE.findall(updated_text)
    has_steam_link = any(_is_steam_announcement_url(u) for u in all_urls)
    return updated_text, has_steam_link


def fetch_twitter_news(rss_url: str, count: int = 5) -> list[dict[str, Any]]:
    """讀取 X (Twitter) RSS 並回傳標準化字典列表（依發佈時間由舊到新排序）。"""
    if not rss_url:
        return []

    response = requests.get(
        rss_url,
        params={"_t": int(time.time())},
        timeout=20,
        headers={
            "User-Agent": _USER_AGENT,
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
        },
    )
    response.raise_for_status()

    feed = feedparser.parse(response.text)
    entries = feed.entries[:count]
    results: list[dict[str, Any]] = []

    for entry in entries:
        item_id = str(entry.get("id") or entry.get("link") or "").strip()
        if not item_id:
            continue

        raw_html = ""
        if entry.get("content"):
            raw_html = entry["content"][0].get("value", "")
        elif entry.get("summary"):
            raw_html = entry.get("summary", "")
        elif entry.get("description"):
            raw_html = entry.get("description", "")

        soup = BeautifulSoup(raw_html, "html.parser")
        image_urls: list[str] = []
        seen_urls: set[str] = set()

        def _add_image(img_url: str) -> None:
            cleaned = img_url.strip()
            if cleaned and cleaned.startswith(("http://", "https://")) and cleaned not in seen_urls:
                seen_urls.add(cleaned)
                image_urls.append(cleaned)

        for img in soup.find_all("img"):
            src = img.get("src")
            if isinstance(src, str):
                _add_image(src)
            img.decompose()

        for media in entry.get("media_content", []) or []:
            if isinstance(media, dict) and media.get("url"):
                _add_image(str(media["url"]))

        for thumb in entry.get("media_thumbnail", []) or []:
            if isinstance(thumb, dict) and thumb.get("url"):
                _add_image(str(thumb["url"]))

        for enclosure in entry.get("enclosures", []) or []:
            if isinstance(enclosure, dict):
                enc_type = str(enclosure.get("type", ""))
                href = enclosure.get("href") or enclosure.get("url")
                if href and (not enc_type or enc_type.startswith("image/")):
                    _add_image(str(href))

        for br in soup.find_all("br"):
            br.replace_with("\n")
        plain_text = soup.get_text("\n")
        plain_text = re.sub(r"\n{3,}", "\n\n", plain_text).strip()

        expanded_text, has_steam_link = _expand_tco_links(plain_text)

        published_parsed = entry.get("published_parsed") or entry.get("updated_parsed")
        if published_parsed:
            ts = int(timegm(published_parsed))
            published_at = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        else:
            ts = 0
            published_at = str(entry.get("published") or entry.get("updated") or "")

        title = str(entry.get("title") or "@LimbusCompany_B 推文").strip()
        link = str(entry.get("link") or "").strip()

        results.append(
            {
                "id": item_id,
                "source": "twitter",
                "title": title,
                "url": link,
                "text": expanded_text,
                "image_urls": image_urls,
                "published_at": published_at,
                "is_steam_announcement": has_steam_link,
                "_sort_ts": ts,
            }
        )

    results.sort(key=lambda x: x["_sort_ts"])
    for item in results:
        item.pop("_sort_ts", None)

    logger.info("X (Twitter) 取得 %d 筆推文。", len(results))
    return results
