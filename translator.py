"""AI 翻譯與圖片辨識模組（支援 DeepSeek / OpenAI 相容 API / Gemini 與標準化推播分類）。"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import logging
import mimetypes
from pathlib import Path
import re
from typing import Any

import requests
from google import genai
from google.genai import types

from llc_glossary import load_llc_glossary, match_dynamic_terms

logger = logging.getLogger(__name__)

_MAX_IMAGES = 12
_IMAGE_TIMEOUT = 15

_URL_RE = re.compile(r"https?://\S+")
_HASHTAG_RE = re.compile(r"#\S+")
_STEAM_URL_RE = re.compile(
    r"https?://(?:store\.steampowered\.com/news|steamcommunity\.com/(?:games|announcements|ogg))",
    re.IGNORECASE,
)
_YT_THUMB_RE = re.compile(r"^https?://img\.youtube\.com/vi/", re.IGNORECASE)
_COPYRIGHT_LINE_RE = re.compile(
    r"^\s*(?:©|\(c\)|copyright)?\s*\d{0,4}\.?\s*project\s*moon\.?\s*all\s*rights\s*reserved\.?\s*$",
    re.IGNORECASE,
)
_POSITION_LABEL_RE = re.compile(
    r"^\s*[（(]\s*(?:畫面|圖片|圖中)?(?:左|右|正)?(?:上|下|中|側)?(?:角|方|側|底|頂|邊)(?:浮水印|小字|文字)?\s*[）)]\s*$"
)


def _clean_output(text: str) -> str:
    """移除模型偶爾輸出的版權浮水印與畫面位置標註。"""
    kept: list[str] = []
    for line in text.splitlines():
        if _COPYRIGHT_LINE_RE.match(line) or _POSITION_LABEL_RE.match(line):
            continue
        kept.append(line)
    cleaned = "\n".join(kept)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


@dataclass(frozen=True)
class PostPolicy:
    """標準化推播分類策略。"""

    post_type: str
    include_summary: bool
    scan_images: bool


def classify_post(item: dict[str, Any]) -> PostPolicy:
    """依來源、是否附 Steam 連結、字數與附圖型態決定翻譯與掃圖策略。

    - twitter_steam_bridge: X 附帶 Steam 公告連結（如禮拜一人格技能圖公告）→ 只翻推特文字、不掃圖、無懶人包。
    - twitter_teaser: X 黑幕圖／短預告（如禮拜二賽季黑幕圖）→ 掃圖辨識台詞／文字、無懶人包。
    - steam_short_media: Steam 純影片／極短通知（無長文且僅影片封面）→ 不掃圖、無懶人包。
    - long_announcement: Steam 長文／圖片長文公告，或 X 長文公告 → 掃圖並附 3 點以內懶人包。
    """
    source = str(item.get("source") or "steam").lower()
    text = str(item.get("text") or "")
    image_urls: list[str] = item.get("image_urls") or []

    meaningful_text = _HASHTAG_RE.sub("", _URL_RE.sub("", text)).strip()
    has_steam_link = bool(item.get("is_steam_announcement")) or bool(
        _STEAM_URL_RE.search(text)
    )

    if source == "twitter":
        if has_steam_link:
            return PostPolicy(
                post_type="twitter_steam_bridge",
                include_summary=False,
                scan_images=False,
            )
        if len(meaningful_text) < 120:
            return PostPolicy(
                post_type="twitter_teaser",
                include_summary=False,
                scan_images=bool(image_urls),
            )
        return PostPolicy(
            post_type="long_announcement",
            include_summary=True,
            scan_images=bool(image_urls),
        )

    # Steam 或其他來源
    only_yt_thumbs = bool(image_urls) and all(
        _YT_THUMB_RE.match(u) for u in image_urls
    )
    if len(meaningful_text) < 120 and (not image_urls or only_yt_thumbs):
        return PostPolicy(
            post_type="steam_short_media",
            include_summary=False,
            scan_images=False,
        )

    return PostPolicy(
        post_type="long_announcement",
        include_summary=True,
        scan_images=bool(image_urls),
    )


def _load_glossary(glossary_path: Path) -> dict[str, str]:
    """讀取專有名詞對照表。"""
    if not glossary_path.exists():
        logger.warning("找不到詞彙表檔案：%s，將不使用詞彙表。", glossary_path)
        return {}
    with glossary_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items()}


def _guess_mime_type(url: str, content_type: str | None) -> str:
    """從 Content-Type 或網址推斷圖片 MIME 類型。"""
    if content_type:
        mime = content_type.split(";")[0].strip().lower()
        if mime.startswith("image/"):
            return mime
    guessed, _ = mimetypes.guess_type(url.split("?")[0])
    if guessed and guessed.startswith("image/"):
        return guessed
    return "image/png"


def _download_image(url: str) -> tuple[bytes, str] | None:
    """下載圖片並回傳 (bytes, mime_type)，失敗時回傳 None。"""
    try:
        resp = requests.get(
            url,
            timeout=_IMAGE_TIMEOUT,
            headers={"User-Agent": "LimbusNotifier/1.0"},
        )
        resp.raise_for_status()
        mime_type = _guess_mime_type(url, resp.headers.get("Content-Type"))
        return resp.content, mime_type
    except requests.RequestException as exc:
        logger.warning("下載圖片失敗 (%s): %s", url, exc)
        return None


class LimbusTranslator:
    """使用 DeepSeek / OpenAI 相容 API 或 Gemini API 進行《Limbus Company》翻譯。"""

    def __init__(
        self,
        glossary_path: Path,
        llc_glossary_path: Path | None = None,
        provider: str = "deepseek",
        llm_api_key: str = "",
        llm_base_url: str = "https://api.deepseek.com",
        llm_model: str = "deepseek-flash",
        llm_support_vision: bool = True,
        gemini_api_key: str = "",
        gemini_model: str = "gemini-2.5-flash",
    ) -> None:
        self.provider = provider.lower()
        self.llm_api_key = llm_api_key
        self.llm_base_url = llm_base_url.rstrip("/")
        self.llm_model = llm_model
        self.llm_support_vision = llm_support_vision
        self.gemini_model = gemini_model
        self.gemini_client = (
            genai.Client(api_key=gemini_api_key) if gemini_api_key else None
        )
        base_glossary = _load_glossary(glossary_path)
        llc_core, self.llc_dynamic = (
            load_llc_glossary(llc_glossary_path) if llc_glossary_path else ({}, {})
        )
        # 合併零協會核心詞條（12罪人、勢力/協會）與 glossary.json（後者優先覆寫）
        self.glossary = {**llc_core, **base_glossary}
        self._glossary_block = "\n".join(
            f"- {eng} → {zh}" for eng, zh in self.glossary.items()
        )
        # 保留預設屬性相容性
        self.system_prompt = self._build_system_prompt(
            PostPolicy("long_announcement", include_summary=True, scan_images=True)
        )

    def _build_system_prompt(self, policy: PostPolicy) -> str:
        base_header = (
            "你是《Limbus Company》（邊獄公司）的專業繁體中文（台灣用語）在地化翻譯員。\n"
            "請將收到的官方情報精準翻譯為流暢自然的繁體中文。\n\n"
            "【都市零協會（LLC）翻譯規範】\n"
            "- **原文語言優先順序（最高原則）**：只要貼文或圖片中出現**韓文（KR）**，**嚴禁以英文或日文作為翻譯底本，必須完全以韓文原文作為唯一翻譯依據**（直接忽略同時並列顯示的英文／日文版本，由韓文直譯為繁體中文，忠實保留韓文語氣、人稱與文風）；僅在原文完全沒有韓文（例如純英文 Steam 公告）時，才翻譯現有語種。\n"
            "- 遊戲內專有名詞、12 罪人、勢力／協會、人格、E.G.O 與戰鬥關鍵詞請嚴格對照「都市零協會（LocalizeLimbusCompany）」的譯名。\n"
            "- 參考詞條中若為簡體字（來自零協會原始檔），輸出時請務必統一轉換為**繁體中文**（例如「剑契组」→「劍契組」、「强壮」→「強壯」、「镜像地下城」→「鏡像地下城」）。\n"
            "- 技能與狀態效果用語請依零協會習慣：正面效果層數使用「獲得」，負面效果層數使用「施加」，強度使用「增加 X 級強度」。\n\n"
            "【核心專有名詞對照表（零協會 + 專案詞彙表）】\n"
            f"{self._glossary_block}\n\n"
        )

        strict_ban = (
            "【嚴格禁止項目】\n"
            "- **嚴禁**輸出任何「備註」、「補充說明」、「註：」、「溫馨提示」、免責聲明、寒暄、自我介紹或「若你需要我可以幫你…」等與原文無關的字句。\n"
            "- **嚴禁**輸出圖片版面位置標註（例如「（畫面右下角）」、「（左上角）」、「（圖片底部）」等）。\n"
            "- **嚴禁**輸出圖片中的版權聲明與浮水印（例如「© 2026. Project Moon. All rights reserved.」、「All rights reserved.」等）。\n"
            "- 不要重複輸出「來源：」「標題：」「原文連結：」等系統欄位前綴。\n"
        )

        if policy.post_type == "long_announcement":
            format_rules = (
                "【輸出格式要求（長文／圖片長文公告）】\n"
                "1. 開頭必須先提供 3 點以內的「📌 更新懶人包」（條列式重點摘要）。\n"
                "2. 空一行後，提供排版清晰、保留段落與項目符號的繁體中文完整翻譯。\n"
                "3. 若有附圖（例如技能組預覽圖、維護公告圖、活動說明圖），請完整辨識圖中文字並整理翻譯於內文中。\n\n"
            )
        elif policy.post_type == "twitter_steam_bridge":
            format_rules = (
                "【輸出格式要求（X 附帶 Steam 連結之導引推文）】\n"
                "1. **不要**輸出「📌 更新懶人包」。\n"
                "2. 僅將推文文字內容精準翻譯為繁體中文（保留稀有度標記如 `[000]`、日期與原文 Steam 連結）。\n"
                "3. 不要猜測或補充未提供的圖片內容。\n\n"
            )
        elif policy.post_type == "twitter_teaser":
            format_rules = (
                "【輸出格式要求（X 預告／賽季黑幕圖）】\n"
                "1. **不要**輸出「📌 更新懶人包」。\n"
                "2. 直接將推文文字及圖片中出現的台詞、標題、日期或角色資訊精準翻譯為繁體中文。\n"
                "3. 若推文僅有 Hashtag 且圖片中完全沒有文字，僅輸出一句極簡情報句（例如：`官方發布最新預告圖。`），切勿解釋圖片是否有字。\n\n"
            )
        else:
            format_rules = (
                "【輸出格式要求（簡短影音／預告通知）】\n"
                "1. **不要**輸出「📌 更新懶人包」。\n"
                "2. 直接簡潔翻譯公告標題與重點文字，並保留附帶的影片連結。\n\n"
            )

        return base_header + format_rules + strict_ban

    def _build_user_text(self, item: dict[str, Any]) -> str:
        title = item.get("title", "").strip()
        text = item.get("text", "").strip()
        source = item.get("source", "unknown").upper()
        url = item.get("url", "").strip()

        matched_terms = match_dynamic_terms(f"{title}\n{text}", self.llc_dynamic)
        matched_block = ""
        if matched_terms:
            lines = "\n".join(f"- {eng} → {zh}" for eng, zh in matched_terms.items())
            matched_block = (
                "\n\n【本次公告命中的零協會對照詞條（請轉為繁體中文使用）】\n"
                f"{lines}"
            )
            logger.info("本次公告動態命中 %d 筆零協會詞條。", len(matched_terms))

        return (
            f"來源：{source}\n"
            f"標題：{title}\n"
            f"原文連結：{url}\n\n"
            f"公告內容：\n{text or '（無純文字內容）'}"
            f"{matched_block}"
        )

    def _translate_with_gemini(self, item: dict[str, Any], policy: PostPolicy) -> str:
        if self.gemini_client is None:
            raise RuntimeError("未設定 GEMINI_API_KEY，無法呼叫 Gemini API。")

        prompt_parts: list[Any] = [self._build_user_text(item)]
        image_urls: list[str] = item.get("image_urls") or []

        if policy.scan_images and image_urls:
            attached_images = 0
            for img_url in image_urls[:_MAX_IMAGES]:
                downloaded = _download_image(img_url)
                if downloaded is None:
                    continue
                img_bytes, mime_type = downloaded
                prompt_parts.append(
                    types.Part.from_bytes(data=img_bytes, mime_type=mime_type)
                )
                attached_images += 1

            if attached_images > 0:
                logger.info("已附加 %d 張圖片至 Gemini 多模態請求。", attached_images)

        response = self.gemini_client.models.generate_content(
            model=self.gemini_model,
            contents=prompt_parts,
            config=types.GenerateContentConfig(
                system_instruction=self._build_system_prompt(policy),
                temperature=0.3,
            ),
        )
        translated_text = _clean_output((response.text or "").strip())
        if not translated_text:
            raise RuntimeError("Gemini API 回傳空白翻譯內容。")
        return translated_text

    def _translate_with_openai_compatible(
        self, item: dict[str, Any], policy: PostPolicy
    ) -> str:
        user_text = self._build_user_text(item)
        image_urls: list[str] = item.get("image_urls") or []

        if policy.scan_images and self.llm_support_vision and image_urls:
            content_blocks: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
            attached_images = 0
            for img_url in image_urls[:_MAX_IMAGES]:
                downloaded = _download_image(img_url)
                if downloaded is None:
                    continue
                img_bytes, mime_type = downloaded
                b64 = base64.b64encode(img_bytes).decode("ascii")
                content_blocks.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                    }
                )
                attached_images += 1
            if attached_images > 0:
                logger.info(
                    "已附加 %d 張圖片至 %s 視覺請求。", attached_images, self.llm_model
                )
            user_content: str | list[dict[str, Any]] = content_blocks
        else:
            if image_urls and not policy.scan_images:
                logger.info(
                    "分類為 %s，依規範略過圖片掃圖（僅翻譯文字，原圖由 Discord Embed 顯示）。",
                    policy.post_type,
                )
            elif image_urls:
                logger.info(
                    "目前模型 (%s) 未啟用視覺掃圖 (LLM_SUPPORT_VISION=false)，將僅翻譯文字內容。",
                    self.llm_model,
                )
            user_content = user_text

        endpoint = f"{self.llm_base_url}/chat/completions"
        payload = {
            "model": self.llm_model,
            "messages": [
                {"role": "system", "content": self._build_system_prompt(policy)},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.3,
        }
        headers = {
            "Authorization": f"Bearer {self.llm_api_key}",
            "Content-Type": "application/json",
        }

        resp = requests.post(endpoint, json=payload, headers=headers, timeout=300)
        resp.raise_for_status()
        data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"API 未回傳 choices：{data}")

        translated_text = _clean_output(
            (choices[0].get("message", {}).get("content") or "").strip()
        )
        if not translated_text:
            raise RuntimeError("LLM API 回傳空白翻譯內容。")
        return translated_text

    def translate(self, item: dict[str, Any]) -> str:
        """依標準化分類策略與設定供應商翻譯公告項目。"""
        policy = classify_post(item)
        logger.info(
            "推播分類結果：%s (懶人包=%s, 掃圖=%s)",
            policy.post_type,
            policy.include_summary,
            policy.scan_images,
        )

        if self.provider == "gemini":
            return self._translate_with_gemini(item, policy)

        if self.provider == "hybrid":
            image_urls: list[str] = item.get("image_urls") or []
            if policy.scan_images and image_urls and self.gemini_client is not None:
                logger.info(
                    "偵測到 %d 張附圖，hybrid 模式自動切換 Gemini 進行掃圖翻譯。",
                    len(image_urls),
                )
                return self._translate_with_gemini(item, policy)
            return self._translate_with_openai_compatible(item, policy)

        if self.provider in {"deepseek", "openai_compatible"}:
            return self._translate_with_openai_compatible(item, policy)

        raise ValueError(f"不支援的翻譯供應商：{self.provider}")
