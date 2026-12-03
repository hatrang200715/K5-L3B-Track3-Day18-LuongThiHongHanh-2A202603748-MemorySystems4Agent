from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens
from model_provider import build_chat_model, message_text
from vi_text import normalize_text

# Từ.function rộng, bỏ đi khi so khớp nội dung câu hỏi với lịch sử thread.
_STOPWORDS = {
    "mình", "tôi", "bạn", "là", "gì", "nhắc", "lại", "giúp", "với", "và", "có",
    "không", "đâu", "nào", "của", "hiện", "tại", "đang", "đã", "đó", "cho", "một",
    "các", "những", "muốn", "thử", "xem", "hỏi", "theo", "trong", "khi", "nếu",
}
# Câu chứa dấu hiệu này (hoặc '?') được coi là câu hỏi cần tra lịch sử thread.
_QUESTION_CUES = ("gì", "nào", "nhắc", "kể lại", "tóm tắt", "nhớ", "biết", "bao nhiêu")


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"\w+", normalize_text(text).casefold())
    return {word for word in words if len(word) >= 2 and word not in _STOPWORDS}


def _is_question(message: str) -> bool:
    folded = normalize_text(message).casefold()
    return "?" in folded or any(cue in folded for cue in _QUESTION_CUES)


def _best_history_match(message: str, history: list[dict[str, str]]) -> str | None:
    """Tìm message cũ trong thread có nội dung giao nhau nhiều nhất với câu hỏi."""

    question_tokens = _content_tokens(message)
    best, best_score = None, 0
    for item in history:
        score = len(question_tokens & _content_tokens(item["content"]))
        if score > best_score:
            best, best_score = item["content"], score
    return best if best_score > 0 else None


class BaselineAgent:
    """Agent đối chứng: chỉ nhớ trong một thread, không có persistent memory.

    Lịch sử được lưu theo `thread_id`, nên cùng user đổi sang thread mới là mất
    toàn bộ fact. Không ghi đọc bất kỳ file hồ sơ nào.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # Bonus B3 — live mode: chỉ dựng chat model thật khi `.env` bật live_mode
        # và không bị ép offline; khi đó reply() route sang _reply_live.
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        history = list(session.messages)

        # Prompt của lượt này = lịch sử thread được nạp lại + message hiện tại.
        prompt_this_turn = sum(estimate_tokens(item["content"]) for item in history)
        prompt_this_turn += estimate_tokens(message)

        response_text = self._offline_response(history, message)

        session.messages.append({"role": "user", "content": message})
        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        session.prompt_tokens_processed += prompt_this_turn

        return {"response": response_text, "mode": "offline", "prompt_tokens": prompt_this_turn}

    def _offline_response(self, history: list[dict[str, str]], message: str) -> str:
        """Trả lời chỉ dựa trên lịch sử của thread hiện tại."""

        if not _is_question(message):
            return "Đã ghi nhận tin nhắn của bạn trong hội thoại này."

        match = _best_history_match(message, history)
        if match is None:
            return "Mình chưa có thông tin nào về điều đó trong hội thoại này."
        return f'Trong hội thoại này bạn đã nói: "{match}".'

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """(Bonus B3) Trả lời bằng LLM thật; baseline vẫn chỉ nhớ trong thread.

        Bộ đếm token dùng cùng estimator với offline để so sánh công bằng giữa
        hai chế độ; usage thật do provider báo về được ghi riêng vào
        `provider_usage` trong kết quả. Import langchain_core nằm trong hàm để
        chế độ offline không cần cài SDK.
        """

        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        session = self.sessions.setdefault(thread_id, SessionState())
        history = list(session.messages)

        prompt_this_turn = sum(estimate_tokens(item["content"]) for item in history)
        prompt_this_turn += estimate_tokens(message)

        chat_messages = [
            SystemMessage(content="Bạn là trợ lý trò chuyện, trả lời ngắn gọn bằng tiếng Việt."),
            *(
                HumanMessage(content=item["content"])
                if item["role"] == "user"
                else AIMessage(content=item["content"])
                for item in history
            ),
            HumanMessage(content=message),
        ]
        response = self.langchain_agent.invoke(chat_messages)
        response_text = message_text(response)

        session.messages.append({"role": "user", "content": message})
        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        session.prompt_tokens_processed += prompt_this_turn

        return {
            "response": response_text,
            "mode": "live",
            "prompt_tokens": prompt_this_turn,
            "provider_usage": getattr(response, "usage_metadata", None),
        }

    def _maybe_build_langchain_agent(self):
        """(Bonus B3) Dựng chat model LangChain cho provider đã chọn trong `.env`.

        Dùng `build_chat_model(self.config.model)` (model_provider.py) nên hoạt
        động với cả 6 provider (openai, custom, gemini, anthropic, ollama,
        openrouter) mà không cần đổi code. Baseline không có memory layer nên
        chỉ cần chat model thô, không cần create_agent/tools.
        """

        return build_chat_model(self.config.model)
