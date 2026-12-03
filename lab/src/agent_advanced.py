from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates_with_confidence,
)
from model_provider import build_chat_model, message_text
from vi_text import normalize_text

# Nhãn field trong User.md đọc ngược về tên field khi parse hồ sơ.
_LABEL_TO_FIELD = {label: name for name, label in PROFILE_FIELDS.items()}
_PROFILE_LINE_RE = re.compile(r"^- (.+): (.+)$")

# Từ khoá trong câu hỏi dùng để chọn fact cần nhắc lại. Khớp không phân biệt hoa/thường.
_FIELD_TRIGGERS: dict[str, tuple[str, ...]] = {
    "name": ("tên", "là ai"),
    "location": ("ở đâu", "nơi ở", "sống", "ở"),
    "profession": ("nghề", "công việc", "làm gì"),
    "response_style": ("style", "trả lời", "trình bày", "bullet"),
    "interests": ("quan tâm", "thích", "sở thích"),
    "favorite_drink": ("đồ uống", "nước uống", "uống"),
    "favorite_food": ("món ăn", "món ruột", "món"),
    "pet": ("nuôi", "thú cưng", "con gì"),
}


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent nhớ lâu: trong thread (compact), qua phiên (User.md) và tách riêng từng user."""

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        decay_factor: float = 0.85,
        decay_floor: float = 0.25,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        # Đếm token theo (user_id, thread_id) để hai user dùng trùng tên thread không cộng vào nhau.
        self.thread_tokens: dict[tuple[str, str], int] = {}
        self.thread_prompt_tokens: dict[tuple[str, str], int] = {}
        # Bonus B2 — memory decay có kiểm soát: đồng hồ là số lần hồ sơ thay đổi (epoch),
        # fact không được nhắc lại yếu dần theo decay_factor^age nhưng KHÔNG bao giờ bị xóa,
        # chỉ chuyển xuống vùng "fact mờ" khi strength < decay_floor (vẫn recall được).
        self.decay_factor = decay_factor
        self.decay_floor = decay_floor

        # Bonus B3 — live mode: chỉ dựng chat model thật khi `.env` bật live_mode
        # và không bị ép offline; khi đó reply() route sang _reply_live.
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    # ------------------------------------------------------------------ public

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return sum(value for (_, tid), value in self.thread_tokens.items() if tid == thread_id)

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(value for (_, tid), value in self.thread_prompt_tokens.items() if tid == thread_id)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        suffix = f"::{thread_id}"
        return sum(
            self.compact_memory.compaction_count(key)
            for key in self.compact_memory.state
            if key.endswith(suffix)
        )

    # ----------------------------------------------------------------- offline

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # 1. Trích fact và cập nhật hồ sơ bền vững trước khi trả lời,
        #    để fact vừa nói trong lượt này cũng dùng được ngay.
        #    Câu hỏi truy xuất đã bị loại ở tầng extract; fact có tin cậy dưới
        #    ngưỡng config (bonus B1) không được ghi vào User.md.
        self._merge_profile(user_id, self._confident_updates(message))

        # 2. Append user message vào compact memory (có thể kích hoạt compact).
        compact_key = f"{user_id}::{thread_id}"
        self.compact_memory.append(compact_key, "user", message)

        # 3. Prompt của lượt này = profile + summary + recent (message hiện tại
        #    đã nằm trong recent nên chỉ được đếm đúng một lần).
        prompt_this_turn = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 4. Sinh response từ hồ sơ + ngữ cảnh thread.
        context = self.compact_memory.context(compact_key)
        response_text = self._offline_response(user_id, message, context)

        # 5. Append assistant reply và cập nhật bộ đếm.
        self.compact_memory.append(compact_key, "assistant", response_text)
        key = (user_id, thread_id)
        self.thread_tokens[key] = self.thread_tokens.get(key, 0) + estimate_tokens(message)
        self.thread_tokens[key] += estimate_tokens(response_text)
        self.thread_prompt_tokens[key] = self.thread_prompt_tokens.get(key, 0) + prompt_this_turn

        return {"response": response_text, "mode": "offline", "prompt_tokens": prompt_this_turn}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(f"{user_id}::{thread_id}")
        total = estimate_tokens(self.profile_store.read_text(user_id))
        total += estimate_tokens(str(context["summary"]))
        total += sum(estimate_tokens(item["content"]) for item in context["messages"])
        return total

    # ---------------------------------------------------------------- profile

    def _confident_updates(self, message: str) -> dict[str, str]:
        """Lọc fact theo ngưỡng tin cậy (bonus B1).

        Mỗi fact được extractor chấm điểm [0, 1]; chỉ fact có điểm >=
        `config.confidence_threshold` mới đủ điều kiện ghi vào User.md.
        """

        threshold = self.config.confidence_threshold
        return {
            field_name: value
            for field_name, (value, confidence) in extract_profile_updates_with_confidence(message).items()
            if confidence >= threshold
        }

    def _parse_profile(self, profile_text: str) -> dict[str, str]:
        facts: dict[str, str] = {}
        for line in profile_text.splitlines():
            match = _PROFILE_LINE_RE.match(line.strip())
            if not match:
                continue
            field_name = _LABEL_TO_FIELD.get(match.group(1).strip())
            if field_name:
                facts[field_name] = match.group(2).strip()
        return facts

    def _merge_profile(self, user_id: str, updates: dict[str, str]) -> None:
        """Gộp fact mới vào User.md, kèm memory decay có kiểm soát (bonus B2).

        - Fact ghi sau đè fact ghi trước (xử lý đính chính); riêng style trả lời giữ
          lần nói đầu vì các lần sau chỉ là nhắc lại preference, không phải correction.
        - Đồng hồ decay (`epoch`) tăng mỗi lần nội dung hồ sơ thay đổi; fact được nhắc
          lại (kể cả cùng giá trị) được "củng cố" — mốc thời gian quay về hiện tại.
        - Fact để lâu không nhắc có strength = decay_factor^age; dưới `decay_floor` thì
          chuyển xuống mục "fact mờ" trong User.md nhưng vẫn được parse/recall bình thường.
        """

        if not updates:
            return
        decay = self._load_decay(user_id)
        facts = self._parse_profile(self.profile_store.read_text(user_id))

        applied: dict[str, str] = {}
        changed = False
        for field_name, value in updates.items():
            if field_name == "response_style" and facts.get(field_name):
                continue
            applied[field_name] = value
            if facts.get(field_name) != value:
                facts[field_name] = value
                changed = True

        if changed:
            decay["epoch"] = int(decay.get("epoch", 0)) + 1
        epoch = int(decay.get("epoch", 0))
        for field_name, value in applied.items():
            decay.setdefault("facts", {})[field_name] = {"value": value, "last_reinforced": epoch}

        if not changed and self.profile_store.file_size(user_id) > 0:
            self._save_decay(user_id, decay)
            return

        main_lines: list[str] = []
        faded_lines: list[str] = []
        for field_name, label in PROFILE_FIELDS.items():
            if field_name not in facts:
                continue
            line = f"- {label}: {facts[field_name]}"
            if self._fact_strength(decay, field_name, epoch) < self.decay_floor:
                faded_lines.append(line)
            else:
                main_lines.append(line)
        lines = ["# User.md", ""]
        lines.extend(main_lines)
        if faded_lines:
            lines.extend(["", "## Fact mờ theo thời gian (memory decay)", ""])
            lines.extend(faded_lines)
        self.profile_store.write_text(user_id, "\n".join(lines) + "\n")
        self._save_decay(user_id, decay)

    def _decay_path(self, user_id: str) -> Path:
        return self.profile_store.path_for(user_id).parent / "decay.json"

    def _load_decay(self, user_id: str) -> dict[str, Any]:
        path = self._decay_path(user_id)
        if path.exists():
            return dict(json.loads(path.read_text(encoding="utf-8")))
        return {"epoch": 0, "facts": {}}

    def _save_decay(self, user_id: str, decay: dict[str, Any]) -> None:
        path = self._decay_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(decay, ensure_ascii=False, indent=2), encoding="utf-8")

    def _fact_strength(self, decay: dict[str, Any], field_name: str, epoch: int) -> float:
        """Độ mạnh của fact: 1.0 khi mới/củng cố, suy yếu theo decay_factor^age."""

        info = decay.get("facts", {}).get(field_name)
        if not info:
            return 1.0
        age = max(0, epoch - int(info.get("last_reinforced", epoch)))
        return self.decay_factor**age

    # --------------------------------------------------------------- response

    def _offline_response(
        self, user_id: str, message: str, context: dict[str, object]
    ) -> str:
        """Trả lời xác định: ưu tiên fact trong hồ sơ, sau đó đến lịch sử thread."""

        facts = self._parse_profile(self.profile_store.read_text(user_id))
        folded = normalize_text(message).casefold()

        matched: list[tuple[str, str]] = []
        for field_name, label in PROFILE_FIELDS.items():
            if field_name not in facts:
                continue
            if any(trigger in folded for trigger in _FIELD_TRIGGERS[field_name]):
                matched.append((label, facts[field_name]))
        if matched:
            return "; ".join(f"{label}: {value}" for label, value in matched)

        if facts:
            listed = "; ".join(f"{label}: {facts[name]}" for name, label in PROFILE_FIELDS.items() if name in facts)
            return f"Những gì mình đã nhớ về bạn: {listed}."

        # Chưa có hồ sơ: tra lịch sử gần của thread (giống hành vi trong-thread).
        recent = [str(item["content"]) for item in context["messages"]]  # type: ignore[index]
        summary = str(context["summary"])  # type: ignore[arg-type]
        candidates = [text for text in ([summary] + recent) if text.strip()]
        match = self._best_history_match(message, candidates)
        if match is not None:
            return f'Trong hội thoại này bạn đã nói: "{match}".'
        return "Đã ghi nhận tin nhắn của bạn trong hội thoại này."

    @staticmethod
    def _best_history_match(message: str, candidates: list[str]) -> str | None:
        stopwords = {
            "mình", "tôi", "bạn", "là", "gì", "nhắc", "lại", "giúp", "với", "và",
            "có", "không", "đâu", "nào", "của", "hiện", "tại", "đang", "đã", "đó",
        }

        def tokens(text: str) -> set[str]:
            words = re.findall(r"\w+", normalize_text(text).casefold())
            return {word for word in words if len(word) >= 2 and word not in stopwords}

        question_tokens = tokens(message)
        best, best_score = None, 0
        for candidate in candidates:
            score = len(question_tokens & tokens(candidate))
            if score > best_score:
                best, best_score = candidate, score
        return best if best_score > 0 else None

    # ------------------------------------------------------------- live bonus

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """(Bonus B3) Giữ nguyên 3 lớp memory, chỉ thay bước sinh response bằng LLM thật.

        Trích fact → User.md, compact memory, prompt context (profile + summary
        + recent) và bộ đếm token đều chạy đúng như offline; mọi lời gọi model
        đi qua chat model dựng từ provider config. Import langchain_core nằm
        trong hàm để chế độ offline không cần cài SDK.
        """

        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        # 1. Trích fact và cập nhật hồ sơ bền vững (giống hệt offline).
        self._merge_profile(user_id, self._confident_updates(message))

        # 2. Append user message vào compact memory (có thể kích hoạt compact).
        compact_key = f"{user_id}::{thread_id}"
        self.compact_memory.append(compact_key, "user", message)

        # 3. Prompt context đếm đúng một lần, cùng thước đo estimator với offline.
        prompt_this_turn = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 4. Prompt LLM gồm đúng 3 nguồn memory: profile + summary + recent.
        context = self.compact_memory.context(compact_key)
        system_prompt = "\n".join(
            [
                "Bạn là trợ lý có memory lâu dài của người dùng. Trả lời ngắn gọn bằng tiếng Việt.",
                "## Hồ sơ người dùng",
                self.profile_store.read_text(user_id) or "(chưa có)",
                "## Tóm tắt hội thoại cũ",
                str(context["summary"]) or "(chưa có)",
            ]
        )
        chat_messages = [SystemMessage(content=system_prompt)]
        chat_messages.extend(
            HumanMessage(content=str(item["content"]))
            if item["role"] == "user"
            else AIMessage(content=str(item["content"]))
            for item in context["messages"]
        )
        response = self.langchain_agent.invoke(chat_messages)
        response_text = message_text(response)

        # 5. Append assistant reply và cập nhật bộ đếm (giống hệt offline).
        self.compact_memory.append(compact_key, "assistant", response_text)
        key = (user_id, thread_id)
        self.thread_tokens[key] = self.thread_tokens.get(key, 0) + estimate_tokens(message)
        self.thread_tokens[key] += estimate_tokens(response_text)
        self.thread_prompt_tokens[key] = self.thread_prompt_tokens.get(key, 0) + prompt_this_turn

        return {
            "response": response_text,
            "mode": "live",
            "prompt_tokens": prompt_this_turn,
            "provider_usage": getattr(response, "usage_metadata", None),
        }

    def _maybe_build_langchain_agent(self):
        """(Bonus B3) Dựng chat model LangChain cho provider đã chọn trong `.env`.

        Dùng `build_chat_model(self.config.model)` (model_provider.py) nên hoạt
        động với cả 6 provider mà không cần đổi code. Không dùng `create_agent`
        + `InMemorySaver` hay middleware: toàn bộ memory layer (profile, compact,
        decay) đã nằm trong agent này, nên live mode chỉ cần chat model thô và
        tự ghép prompt như ở `_reply_live` — dùng create_agent sẽ trùng lặp và
        mất quyền kiểm soát việc ghi hồ sơ.
        """

        return build_chat_model(self.config.model)
