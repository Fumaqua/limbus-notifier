"""從都市零協會 (LocalizeLimbusCompany/LLC_Release) 同步官方英中對照詞庫。"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

LLC_RAW_BASE = "https://raw.githubusercontent.com/LocalizeLimbusCompany/LLC_Release/main"

# (檔名, 取值欄位, 分類名稱)
_SYNC_TARGETS: list[tuple[str, str, str]] = [
    ("Characters.json", "name", "core"),
    ("UnitKeyword.json", "content", "core"),
    ("BattleKeywords.json", "name", "dynamic"),
    ("Egos.json", "name", "dynamic"),
    ("Personalities.json", "title", "dynamic"),
    ("Items.json", "name", "dynamic"),
]


def _normalize_text(text: str) -> str:
    """正規化空白、換行與彎引號，方便進行字串比對。"""
    cleaned = text.replace("\r", " ").replace("\n", " ")
    cleaned = cleaned.replace("\u2019", "'").replace("\u2018", "'")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _fetch_json_list(lang: str, filename: str) -> list[dict[str, Any]]:
    url = f"{LLC_RAW_BASE}/{lang}/{filename}"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    items = data.get("dataList")
    return items if isinstance(items, list) else []


def sync_llc_glossary(output_path: Path) -> dict[str, Any]:
    """從 LLC_Release 抓取 EN/CN 對照檔並輸出為本機快取 JSON。"""
    core: dict[str, str] = {}
    dynamic: dict[str, str] = {}

    for filename, field, bucket in _SYNC_TARGETS:
        try:
            en_list = _fetch_json_list("EN", filename)
            cn_list = _fetch_json_list("CN", filename)
        except Exception as exc:
            logger.warning("同步零協會檔案失敗 (%s): %s", filename, exc)
            continue

        en_map = {
            str(entry["id"]): _normalize_text(str(entry.get(field) or ""))
            for entry in en_list
            if isinstance(entry, dict) and "id" in entry
        }
        cn_map = {
            str(entry["id"]): _normalize_text(str(entry.get(field) or ""))
            for entry in cn_list
            if isinstance(entry, dict) and "id" in entry
        }

        target_dict = core if bucket == "core" else dynamic
        for item_id, en_val in en_map.items():
            cn_val = cn_map.get(item_id, "")
            if not en_val or not cn_val or en_val == cn_val:
                continue
            # 過濾過短或純數字鍵值，避免比對誤判
            if len(en_val) < 2 or en_val.isdigit():
                continue
            target_dict.setdefault(en_val, cn_val)

    payload = {
        "source": "LocalizeLimbusCompany/LLC_Release",
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "core": core,
        "dynamic": dynamic,
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "已同步零協會詞庫：核心詞條 %d 筆、動態詞條 %d 筆。",
        len(core),
        len(dynamic),
    )
    return payload


def load_llc_glossary(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """讀取本機已同步的零協會詞庫，回傳 (core, dynamic)。"""
    if not path.exists():
        return {}, {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        core = {str(k): str(v) for k, v in (data.get("core") or {}).items()}
        dynamic = {str(k): str(v) for k, v in (data.get("dynamic") or {}).items()}
        return core, dynamic
    except Exception as exc:
        logger.warning("讀取零協會詞庫失敗 (%s): %s", path, exc)
        return {}, {}


def match_dynamic_terms(
    text: str,
    dynamic_glossary: dict[str, str],
    limit: int = 80,
) -> dict[str, str]:
    """從公告文字中動態比對命中的零協會專有名詞（長詞優先）。"""
    if not text or not dynamic_glossary:
        return {}

    haystack = _normalize_text(text).lower()
    matched: dict[str, str] = {}

    for en_term in sorted(dynamic_glossary.keys(), key=len, reverse=True):
        needle = en_term.lower()
        # 英文單字使用邊界比對，避免短詞誤中其他單字內部
        if re.fullmatch(r"[a-z0-9 '&.\-]+", needle) and len(needle) <= 5:
            pattern = rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])"
            found = re.search(pattern, haystack) is not None
        else:
            found = needle in haystack

        if found:
            matched[en_term] = dynamic_glossary[en_term]
            if len(matched) >= limit:
                break

    return matched


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    sync_llc_glossary(Path(__file__).resolve().parent / "llc_glossary.json")
