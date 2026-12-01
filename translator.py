"""AI 翻譯與圖片辨識模組（支援 DeepSeek / OpenAI 相容 API / Gemini）。"""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
from pathlib import Path
from typing import Any

import requests
from google import genai
from google.genai import types

from llc_glossary import load_llc_glossary, match_dynamic_terms

logger = logging.getLogger(__name__)

_MAX_IMAGES = 12
_IMAGE_TIMEOUT = 15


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
        self.system_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        glossary_lines = "\n".join(
            f"- {eng} → {zh}" for eng, zh in self.glossary.items()
        )
        return (
            "你是《Limbus Company》（邊獄公司）的專業繁體中文（台灣用語）在地化翻譯員。\n"
            "請將收到的官方公告或推文（若模型支援圖片輸入，亦包含附圖中的韓文、日文或英文文字）精準翻譯為流暢自然的繁體中文。\n\n"
            "【都市零協會（LLC）翻譯規範】\n"
            "- 遊戲內專有名詞、12 罪人、勢力／協會、人格、E.G.O 與戰鬥關鍵詞請嚴格對照「都市零協會（LocalizeLimbusCompany）」的譯名。\n"
            "- 參考詞條中若為簡體字（來自零協會原始檔），輸出時請務必統一轉換為**繁體中文**（例如「剑契组」→「劍契組」、「强壮」→「強壯」、「镜像地下城」→「鏡像地下城」）。\n"
            "- 技能與狀態效果用語請依零協會習慣：正面效果層數使用「獲得」，負面效果層數使用「施加」，強度使用「增加 X 級強度」。\n\n"
            "【核心專有名詞對照表（零協會 + 專案詞彙表）】\n"
            f"{glossary_lines}\n\n"
            "【輸出格式要求】\n"
            "1. 開頭必須先提供 3 點以內的「📌 更新懶人包」（條列式重點摘要）。\n"
            "2. 接著空一行後，提供排版清晰、保留段落與項目符號的繁體中文完整翻譯。\n"
            "3. 若有附圖且可辨識圖中文字（例如技能組預覽圖、維護公告圖、活動說明圖），請一併辨識並整理翻譯於內文中。\n"
            "4. 請勿輸出多餘的寒暄、自我介紹或「若你需要我可以幫你…」等客服式結尾，直接輸出翻譯結果。"
        )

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

    def _translate_with_gemini(self, item: dict[str, Any]) -> str:
        if self.gemini_client is None:
            raise RuntimeError("未設定 GEMINI_API_KEY，無法呼叫 Gemini API。")

        prompt_parts: list[Any] = [self._build_user_text(item)]
        image_urls: list[str] = item.get("image_urls") or []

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
                system_instruction=self.system_prompt,
                temperature=0.3,
            ),
        )
        translated_text = (response.text or "").strip()
        if not translated_text:
            raise RuntimeError("Gemini API 回傳空白翻譯內容。")
        return translated_text

    def _translate_with_openai_compatible(self, item: dict[str, Any]) -> str:
        user_text = self._build_user_text(item)
        image_urls: list[str] = item.get("image_urls") or []

        if self.llm_support_vision and image_urls:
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
                logger.info("已附加 %d 張圖片至 %s 視覺請求。", attached_images, self.llm_model)
            user_content: str | list[dict[str, Any]] = content_blocks
        else:
            if image_urls:
                logger.info(
                    "目前模型 (%s) 未啟用視覺掃圖 (LLM_SUPPORT_VISION=false)，將僅翻譯文字內容，附圖由 Discord Embed 顯示。",
                    self.llm_model,
                )
            user_content = user_text

        endpoint = f"{self.llm_base_url}/chat/completions"
        payload = {
            "model": self.llm_model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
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

        translated_text = (choices[0].get("message", {}).get("content") or "").strip()
        if not translated_text:
            raise RuntimeError("LLM API 回傳空白翻譯內容。")
        return translated_text

    def translate(self, item: dict[str, Any]) -> str:
        """依設定的供應商翻譯公告項目。"""
        image_urls: list[str] = item.get("image_urls") or []

        if self.provider == "gemini":
            return self._translate_with_gemini(item)

        if self.provider == "hybrid":
            if image_urls and self.gemini_client is not None:
                logger.info("偵測到 %d 張附圖，hybrid 模式自動切換 Gemini 進行掃圖翻譯。", len(image_urls))
                return self._translate_with_gemini(item)
            return self._translate_with_openai_compatible(item)

        if self.provider in {"deepseek", "openai_compatible"}:
            return self._translate_with_openai_compatible(item)

        raise ValueError(f"不支援的翻譯供應商：{self.provider}")
