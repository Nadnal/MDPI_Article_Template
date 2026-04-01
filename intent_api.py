"""Intent parsing helper with OpenAI API and rule-based fallback.

This module turns user text like "我想要矿泉水" into a structured target object.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, Optional

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional dependency
    OpenAI = None


OBJECT_ALIASES = {
    "矿泉水": "bottle",
    "矿泉水瓶": "bottle",
    "瓶装水": "bottle",
    "一瓶水": "bottle",
    "瓶子": "bottle",
    "杯子": "cup",
    "水杯": "cup",
    "手机": "phone",
    "蓝牙耳机": "earbuds",
    "耳机": "earbuds",
    "无线耳机": "earbuds",
    "充电宝": "powerbank",
    "移动电源": "powerbank",
    "键盘": "keyboard",
    "鼠标": "mouse",
    "书": "book",
    "苹果": "apple",
    "剪刀": "scissors",
    "叉子": "fork",
    "勺子": "spoon",
}


class IntentParser:
    """Extract target object from Chinese/English user request text."""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self.github_base_url = "https://models.inference.ai.azure.com"

    def parse_target(self, user_text: str, use_openai: bool = False) -> Dict[str, Optional[str]]:
        """Parse request text into target object.

        Returns:
            Dict with keys: ok, target, source, raw
        """
        if use_openai and (os.getenv("OPENAI_API_KEY") or os.getenv("GITHUB_TOKEN")):
            parsed = self._parse_with_openai(user_text)
            if parsed.get("ok"):
                return parsed

        return self._parse_with_rules(user_text)

    def _parse_with_rules(self, user_text: str) -> Dict[str, Optional[str]]:
        text = self._normalize_request_text(user_text)

        # Disambiguate cup first so generic "水" fallback does not hijack "水杯".
        if "水杯" in text or "杯子" in text:
            return {"ok": True, "target": "cup", "source": "rules", "raw": "cup_alias"}

        for alias, canonical in OBJECT_ALIASES.items():
            if alias in text:
                return {"ok": True, "target": canonical, "source": "rules", "raw": alias}

        # Permissive fallback for water requests (without cup keyword).
        if "水" in text and "杯" not in text:
            return {"ok": True, "target": "bottle", "source": "rules", "raw": "水"}

        # Simple English fallback for demo convenience.
        english_words = re.findall(r"[a-zA-Z]+", text.lower())
        for word in english_words:
            if word in {"bottle", "cup", "phone", "earbuds", "powerbank", "keyboard", "mouse", "book", "apple", "scissors", "fork", "spoon"}:
                return {"ok": True, "target": word, "source": "rules", "raw": word}

        return {"ok": False, "target": None, "source": "rules", "raw": None}

    def _parse_with_openai(self, user_text: str) -> Dict[str, Optional[str]]:
        if OpenAI is None:
            return {"ok": False, "target": None, "source": "openai", "raw": None}

        try:
            openai_key = os.getenv("OPENAI_API_KEY")
            github_token = os.getenv("GITHUB_TOKEN")

            if github_token and not openai_key:
                client = OpenAI(api_key=github_token, base_url=self.github_base_url)
                source = "github_models"
            else:
                client = OpenAI(api_key=openai_key)
                source = "openai"

            response = client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "你是一个意图提取器。请从用户句子提取目标物品，"
                            "并返回JSON: {\"target\": \"bottle|cup|phone|earbuds|powerbank|keyboard|mouse|book|apple|scissors|fork|spoon|null\"}."
                        ),
                    },
                    {"role": "user", "content": user_text},
                ],
            )
            content = response.choices[0].message.content or "{}"
            data = json.loads(content)
            target = data.get("target")
            if target in {"bottle", "cup", "phone", "earbuds", "powerbank", "keyboard", "mouse", "book", "apple", "scissors", "fork", "spoon"}:
                return {"ok": True, "target": target, "source": source, "raw": content}
        except Exception:
            pass

        return {"ok": False, "target": None, "source": "openai", "raw": None}

    def _normalize_request_text(self, user_text: str) -> str:
        text = (user_text or "").strip()
        text = re.sub(r"[\s\u3000]+", "", text)
        text = re.sub(r"[，。！？、,.!?;；:'\"“”‘’]", "", text)

        # Remove polite/request prefixes to improve matching hit-rate.
        prefixes = ["请帮我", "帮我", "麻烦", "我想要", "我想拿", "我要", "给我", "想要", "拿"]
        changed = True
        while changed:
            changed = False
            for p in prefixes:
                if text.startswith(p):
                    text = text[len(p):]
                    changed = True

        return text


