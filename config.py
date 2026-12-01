"""環境變數與全域設定載入模組。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _parse_bool(raw: str, default: bool = False) -> bool:
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    return default


@dataclass(frozen=True)
class Config:
    """應用程式全域設定。"""

    llm_provider: str
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    llm_support_vision: bool
    gemini_api_key: str
    discord_webhook_url: str
    steam_app_id: str
    twitter_rss_url: str
    poll_interval_seconds: int
    db_path: Path
    glossary_path: Path
    llc_glossary_path: Path
    gemini_model: str = "gemini-2.5-flash"

    @property
    def discord_webhook_urls(self) -> list[str]:
        """DISCORD_WEBHOOK_URL 可填多個網址，以逗號或換行分隔。"""
        raw = self.discord_webhook_url.replace("\n", ",")
        return [u.strip() for u in raw.split(",") if u.strip()]

    @classmethod
    def from_env(cls) -> "Config":
        """從環境變數建立設定物件。"""
        raw_interval = os.getenv("POLL_INTERVAL_SECONDS", "180").strip()
        try:
            poll_interval = max(10, int(raw_interval))
        except ValueError:
            poll_interval = 180

        provider = os.getenv("LLM_PROVIDER", "deepseek").strip().lower() or "deepseek"
        llm_api_key = (
            os.getenv("LLM_API_KEY", "").strip()
            or os.getenv("DEEPSEEK_API_KEY", "").strip()
        )

        return cls(
            llm_provider=provider,
            llm_api_key=llm_api_key,
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip().rstrip("/"),
            llm_model=os.getenv("LLM_MODEL", "deepseek-flash").strip() or "deepseek-flash",
            llm_support_vision=_parse_bool(os.getenv("LLM_SUPPORT_VISION", "true")),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            discord_webhook_url=os.getenv("DISCORD_WEBHOOK_URL", "").strip(),
            steam_app_id=os.getenv("STEAM_APP_ID", "1973530").strip() or "1973530",
            twitter_rss_url=os.getenv("TWITTER_RSS_URL", "").strip(),
            poll_interval_seconds=poll_interval,
            db_path=BASE_DIR / "sent_items.db",
            glossary_path=BASE_DIR / "glossary.json",
            llc_glossary_path=BASE_DIR / "llc_glossary.json",
        )

    def validate_for_run(self) -> None:
        """驗證執行推播與翻譯所需的必要環境變數。"""
        missing: list[str] = []

        if self.llm_provider in {"deepseek", "openai_compatible"}:
            if not self.llm_api_key:
                missing.append("LLM_API_KEY (或 DEEPSEEK_API_KEY)")
        elif self.llm_provider == "gemini":
            if not self.gemini_api_key:
                missing.append("GEMINI_API_KEY")
        elif self.llm_provider == "hybrid":
            if not self.llm_api_key:
                missing.append("LLM_API_KEY")
            if not self.gemini_api_key:
                missing.append("GEMINI_API_KEY")
        else:
            raise ValueError(
                f"不支援的 LLM_PROVIDER：{self.llm_provider}。"
                "請設為 deepseek、gemini、openai_compatible 或 hybrid。"
            )

        if not self.discord_webhook_url:
            missing.append("DISCORD_WEBHOOK_URL")

        if missing:
            raise ValueError(
                f"缺少必要環境變數：{', '.join(missing)}。請檢查 .env 檔案。"
            )
