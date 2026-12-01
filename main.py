"""Limbus Company 情報即時監控與翻譯推播系統主程式。"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Any

from config import Config
from db import SentItemsDB
from monitors.steam import fetch_steam_news
from monitors.twitter import fetch_twitter_news
from notifier import DiscordNotifier
from translator import LimbusTranslator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("limbus_notifier")


def _collect_items(config: Config, count: int = 5) -> list[dict[str, Any]]:
    """從各啟用的監控來源抓取最新情報。"""
    items: list[dict[str, Any]] = []

    try:
        items.extend(fetch_steam_news(app_id=config.steam_app_id, count=count))
    except Exception:
        logger.exception("抓取 Steam 公告時發生錯誤。")

    if config.twitter_rss_url:
        try:
            items.extend(fetch_twitter_news(rss_url=config.twitter_rss_url, count=count))
        except Exception:
            logger.exception("抓取 X (Twitter) RSS 時發生錯誤。")
    else:
        logger.debug("未設定 TWITTER_RSS_URL，略過 X 監控。")

    return items


def run_init(config: Config) -> None:
    """初始化模式：抓取最新 5 筆資料並直接標記為已發送，不推播。"""
    db = SentItemsDB(config.db_path)
    items = _collect_items(config, count=5)

    marked_count = 0
    for item in items:
        source = item["source"]
        item_id = item["id"]
        if not db.is_sent(source, item_id):
            db.mark_as_sent(source, item_id)
            marked_count += 1

    logger.info(
        "初始化完成：共檢查 %d 筆資料，新標記 %d 筆為已發送（未推播）。",
        len(items),
        marked_count,
    )


def run_once(
    config: Config,
    db: SentItemsDB,
    translator: LimbusTranslator,
    notifier: DiscordNotifier,
) -> None:
    """單次檢查、翻譯與推播流程。"""
    items = _collect_items(config, count=5)

    for item in items:
        source = item["source"]
        item_id = item["id"]
        title = item.get("title", item_id)

        if db.is_sent(source, item_id):
            continue

        try:
            logger.info("發現新情報 [%s] %s (%s)，開始翻譯...", source.upper(), title, item_id)
            translated = translator.translate(item)
            notifier.send(item, translated)
            db.mark_as_sent(source, item_id)
            logger.info("完成推播並記錄：%s (%s)", title, item_id)
        except Exception:
            logger.exception("處理情報失敗 [%s] %s (%s)，將於下次輪詢重試。", source, title, item_id)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Limbus Company 情報即時監控與翻譯推播系統"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--init",
        action="store_true",
        help="初始化模式：抓取最新資料並寫入資料庫標記為已發送，不推播。",
    )
    mode_group.add_argument(
        "--once",
        action="store_true",
        help="單次執行模式：執行一次檢查與推播後結束。",
    )
    args = parser.parse_args()

    config = Config.from_env()

    if args.init:
        run_init(config)
        return 0

    try:
        config.validate_for_run()
    except ValueError as exc:
        logger.error("%s", exc)
        return 1

    db = SentItemsDB(config.db_path)
    translator = LimbusTranslator(
        glossary_path=config.glossary_path,
        provider=config.llm_provider,
        llm_api_key=config.llm_api_key,
        llm_base_url=config.llm_base_url,
        llm_model=config.llm_model,
        llm_support_vision=config.llm_support_vision,
        gemini_api_key=config.gemini_api_key,
        gemini_model=config.gemini_model,
    )
    notifier = DiscordNotifier(webhook_url=config.discord_webhook_url)

    if args.once:
        run_once(config, db, translator, notifier)
        return 0

    logger.info("啟動常駐監控模式，輪詢間隔：%d 秒。", config.poll_interval_seconds)
    while True:
        try:
            run_once(config, db, translator, notifier)
        except Exception:
            logger.exception("輪詢週期發生未預期錯誤。")

        try:
            time.sleep(config.poll_interval_seconds)
        except KeyboardInterrupt:
            logger.info("收到中斷訊號，結束監控服務。")
            return 0


if __name__ == "__main__":
    sys.exit(main())
