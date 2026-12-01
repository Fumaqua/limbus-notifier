"""Limbus Company 情報即時監控與翻譯推播系統主程式。"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from typing import Any, Callable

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
    on_sent: Callable[[], None] | None = None,
) -> None:
    """單次檢查、翻譯與推播流程。on_sent 會在每則推播成功並記錄後呼叫。"""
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
            if on_sent is not None:
                on_sent()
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
    parser.add_argument(
        "--duration-minutes",
        type=float,
        default=0,
        help="常駐模式的執行時間上限（分鐘），時間到自動結束；0 表示不限。",
    )
    parser.add_argument(
        "--git-sync",
        action="store_true",
        help="每推播一則就把 sent_items.db commit 並 push 回遠端（GitHub Actions 用）。",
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
        llc_glossary_path=config.llc_glossary_path,
        provider=config.llm_provider,
        llm_api_key=config.llm_api_key,
        llm_base_url=config.llm_base_url,
        llm_model=config.llm_model,
        llm_support_vision=config.llm_support_vision,
        gemini_api_key=config.gemini_api_key,
        gemini_model=config.gemini_model,
    )
    notifier = DiscordNotifier(webhook_urls=config.discord_webhook_urls)
    logger.info("已載入 %d 個 Discord Webhook。", len(notifier.webhook_urls))

    if args.once:
        run_once(config, db, translator, notifier)
        return 0

    on_sent = git_sync_sent_records if args.git_sync else None
    deadline = (
        time.monotonic() + args.duration_minutes * 60
        if args.duration_minutes and args.duration_minutes > 0
        else None
    )

    logger.info(
        "啟動常駐監控模式，輪詢間隔：%d 秒%s。",
        config.poll_interval_seconds,
        f"，持續 {args.duration_minutes} 分鐘" if deadline else "",
    )
    while True:
        try:
            run_once(config, db, translator, notifier, on_sent=on_sent)
        except Exception:
            logger.exception("輪詢週期發生未預期錯誤。")

        if deadline is not None and time.monotonic() + config.poll_interval_seconds > deadline:
            logger.info("已達設定的執行時間，結束本輪監控。")
            return 0

        try:
            time.sleep(config.poll_interval_seconds)
        except KeyboardInterrupt:
            logger.info("收到中斷訊號，結束監控服務。")
            return 0


def git_sync_sent_records() -> None:
    """將 sent_items.db 立即 commit 並推回 Git 遠端（供 GitHub Actions 長時間執行使用）。"""
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain", "sent_items.db"],
            capture_output=True, text=True, check=True,
        )
        if not status.stdout.strip():
            return
        subprocess.run(["git", "add", "sent_items.db"], check=True)
        subprocess.run(
            ["git", "commit", "-q", "-m", "chore: update sent records [skip ci]"],
            check=True,
        )
        subprocess.run(["git", "pull", "-q", "--rebase", "origin", "HEAD"], check=True)
        subprocess.run(["git", "push", "-q", "origin", "HEAD"], check=True)
        logger.info("已將推播紀錄同步回 Git 遠端。")
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.exception("同步推播紀錄至 Git 失敗，將於下次推播時再試。")


if __name__ == "__main__":
    sys.exit(main())
