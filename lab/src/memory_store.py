from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Ước lượng ~4 ký tự / token: đủ ổn định để so sánh tương đối giữa hai agent,
# không nhằm thay thế token counting của một LLM thật.
_CHARS_PER_TOKEN = 4

# User id chỉ được gồm chữ/số và . _ - (không bắt đầu bằng dấu chấm) để đường dẫn
# profile không thể thoát ra ngoài `root_dir`.
_SAFE_USER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Từ nghi vấn / từ phủ định dùng để loại nhiễu khi trích fact.
_QUESTION_WORDS = {"gì", "gi", "ai", "ở đâu", "thế nào", "như thế nào", "bao nhiêu", "bao giờ", "khi nào"}
_CLAUSE_SKIP_PREFIXES = ("nếu", "đừng", "lúc đầu", "trước đây", "trước đó", "giả sử")
_NOISE_CUES = ("câu đùa", "đùa", "chỉ là", "nơi đi họp", "bay ra họp", "không phải nơi ở", "ví dụ cũ")
# Câu yêu cầu agent truy xuất memory ("nhắc lại giúp mình tên...") là câu hỏi ở thể
# khẳng định: bắt buộc bỏ để không ghi fact sai vào hồ sơ.
_RECALL_REQUEST_CUES = ("nhắc lại", "hỏi lại", "nhớ lại", "nhắc giúp", "hỏi giúp", "nhắc xem")
_NEGATION_CUES = ("không còn", "không sống", "không làm", "không phải", "không thích", "chưa", "nữa nhé", "nhắc")
# Mệnh đề suy đoán/tạm thời: fact vẫn được trích nhưng tin cậy giảm mạnh, để ngưỡng
# confidence của config quyết định có ghi vào User.md hay không (bonus B1).
_HEDGE_CUES = ("hình như", "có lẽ", "có khi", "chắc là", "tạm thời", "cân nhắc", "đang tính", "maybe")
_HEDGE_PENALTY = 0.4
# Dấu hiệu đính chính tường minh: fact trong mệnh đề này được tin ở mức cao nhất.
_CORRECTION_CUES = ("thực ra", "chuyển sang", "đổi sang", "giờ")
# Ngưỡng mặc định của API cũ `extract_profile_updates`: chỉ giữ fact khá chắc.
_DEFAULT_CONFIDENCE = 0.5
# Token đứng đầu giá trị trích được nhưng thuộc về câu dẫn dắt, không thuộc fact.
_CUE_TOKENS = {
    "làm", "là", "mình", "tôi", "đang", "chuyển", "sang", "đổi", "giờ", "vẫn", "còn",
    "nghề", "nghiệp", "hiện", "tại", "của", "cũ", "mới", "rằng", "hay", "có", "lúc",
    "đầu", "đó", "không", "nữa", "và", "với", "thì", "còn",
}
# Từ khoá kỹ thuật: chỉ ghi nhận "thích / quan tâm ..." khi giá trị mang nội dung kỹ thuật.
_TECH_KEYWORDS = re.compile(
    r"\b(python|ai|rag|mlops|agent|benchmark|memory|evaluation|pipeline|llm|data|"
    r"machine learning|deep learning|docker|kubernetes)\b",
    re.IGNORECASE,
)
_NAME_PATTERNS = (
    re.compile(r"mình tên(?: là)?\s+([^.!?]+)", re.IGNORECASE),
    re.compile(r"tên (?:mình|tôi)(?: là)?\s+([^.!?]+)", re.IGNORECASE),
)
_DRINK_RE = re.compile(r"(?:đồ uống|nước uống)\s*(?:yêu thích)?\s*(?:của mình)?\s*là\s+(.+)", re.IGNORECASE)
_FOOD_RE = re.compile(r"món ăn\s*(?:yêu thích)?\s*(?:của mình)?\s*là\s+(.+)", re.IGNORECASE)
_PET_RE = re.compile(r"\bnuôi\s+(?:một\s+)?(?:bé|con)\s+([^.!?]+)", re.IGNORECASE)
# Yêu cầu chủ ngữ "mình/tôi" đứng trước để không bắt nhầm "giải thích" thành "thích".
_INTEREST_RE = re.compile(
    r"(?:mình|tôi)[^.,!?]{0,12}?(?:quan tâm (?:nhiều )?(?:đến|tới)|thích)\s+([^.!?]+)",
    re.IGNORECASE,
)
_STYLE_RE = re.compile(r"(?:style trả lời|câu trả lời|trả lời)\s+(.+)", re.IGNORECASE)
# Chỉ nhận style khi giá trị mô tả thật sự cách trình bày, bỏ các câu nguyện vọng chung.
_STYLE_HINTS = ("ngắn", "bullet", "cấu trúc", "ví dụ")
_STYLE_CUES = ("mình muốn", "mình vẫn", "hãy", "muốn bạn")
_PROFESSION_TITLE = r"engineer|developer|scientist|analyst|manager|designer|architect|marketer"
_WORD = r"[A-Za-z0-9][\w+.-]*"
_PROFESSION_RE = re.compile(r"((?:" + _WORD + r"\s+){0,2}(?:" + _PROFESSION_TITLE + r"))\b", re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    """Ước lượng số token: ~4 ký tự một token, rỗng/toàn khoảng trắng trả 0."""

    if not text or not text.strip():
        return 0
    return max(1, round(len(text) / _CHARS_PER_TOKEN))


def _clean_value(text: str) -> str:
    """Chuẩn hoá giá trị fact: bỏ dấu câu rìa và các từ dẫn dắt đứng đầu."""

    value = normalize_text(text).strip(" .,;:!?-–…")
    tokens = value.split()
    while tokens and tokens[0].casefold() in _CUE_TOKENS:
        tokens.pop(0)
    return " ".join(tokens).strip(" .,;:!?-–…")


def _looks_like_question_value(value: str) -> bool:
    return value.casefold() in _QUESTION_WORDS


def _split_clauses(sentence: str) -> list[str]:
    return [normalize_text(part) for part in re.split(r"[,;:]", sentence) if normalize_text(part)]


def _skip_clause(clause: str) -> bool:
    folded = clause.casefold()
    if folded.startswith(_CLAUSE_SKIP_PREFIXES):
        return True
    return any(cue in folded for cue in _NOISE_CUES)


def _hedge_multiplier(clause: str) -> float:
    return _HEDGE_PENALTY if any(cue in clause for cue in _HEDGE_CUES) else 1.0


def _extract_name(clause: str) -> tuple[str, float] | None:
    for pattern in _NAME_PATTERNS:
        match = pattern.search(clause)
        if match:
            value = _clean_value(match.group(1))
            if value and not _looks_like_question_value(value):
                return value, 1.0
    return None


def _location_confidence(clause: str) -> float:
    folded = clause.casefold()
    if any(cue in folded for cue in _CORRECTION_CUES) or "sống" in folded:
        return 1.0
    if re.search(r"(đang|vẫn|hiện)\s+ở", folded) or "mình ở" in folded:
        return 0.9
    # Địa danh được nhắc trong mệnh đề fact nhưng không rõ vai trò nơi ở.
    return 0.6


def _extract_location(clause: str) -> tuple[str, float] | None:
    picks: list[tuple[str, float]] = []
    for name, start in find_known_locations(clause):
        lookback = clause[max(0, start - 24):start].casefold()
        if any(cue in lookback for cue in _NEGATION_CUES):
            continue
        picks.append((name, _location_confidence(clause)))
    return picks[-1] if picks else None


def _profession_confidence(clause: str) -> float:
    folded = clause.casefold()
    if any(cue in folded for cue in _CORRECTION_CUES) or "nghề" in folded:
        return 1.0
    if "làm" in folded:
        return 0.9
    return 0.7


def _extract_profession(clause: str) -> tuple[str, float] | None:
    picks: list[tuple[str, float]] = []
    for match in _PROFESSION_RE.finditer(clause):
        lookback = clause[max(0, match.start() - 24):match.start()].casefold()
        if any(cue in lookback for cue in _NEGATION_CUES):
            continue
        value = _clean_value(match.group(1))
        if value:
            picks.append((value, _profession_confidence(clause)))
    return picks[-1] if picks else None


def _extract_style(clause: str) -> tuple[str, float] | None:
    folded = clause.casefold()
    if not any(cue in folded for cue in _STYLE_CUES):
        return None
    match = _STYLE_RE.search(clause)
    if not match:
        return None
    lookback = clause[max(0, match.start() - 24):match.start()].casefold()
    if any(cue in lookback for cue in _NEGATION_CUES):
        return None
    value = _clean_value(match.group(1))
    if not value or not any(hint in value.casefold() for hint in _STYLE_HINTS):
        return None
    return value, 0.9


def _extract_interests(sentence: str) -> tuple[str, float] | None:
    match = _INTEREST_RE.search(sentence)
    if not match:
        return None
    value = _clean_value(match.group(1))
    if not value or not _TECH_KEYWORDS.search(value):
        return None
    return value, 0.8


def _extract_simple(clause: str, pattern: re.Pattern[str], confidence: float) -> tuple[str, float] | None:
    match = pattern.search(clause)
    if not match:
        return None
    value = _clean_value(match.group(1))
    if not value or _looks_like_question_value(value):
        return None
    return value, confidence


def _extract_clause_facts(clause: str) -> list[tuple[str, tuple[str, float]]]:
    facts: list[tuple[str, tuple[str, float]]] = []
    for field_name, extracted in (
        ("name", _extract_name(clause)),
        ("location", _extract_location(clause)),
        ("profession", _extract_profession(clause)),
        ("response_style", _extract_style(clause)),
        ("favorite_drink", _extract_simple(clause, _DRINK_RE, 1.0)),
        ("favorite_food", _extract_simple(clause, _FOOD_RE, 1.0)),
        ("pet", _extract_simple(clause, _PET_RE, 0.9)),
    ):
        if extracted:
            facts.append((field_name, extracted))
    return facts


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Trích fact kèm độ tin cậy trong [0, 1] (bonus B1).

    - Tin cậy cơ bản theo độ tường minh của mẫu: tên / "yêu thích là" = 1.0,
      "đang/vẫn/mình ở X" = 0.9, địa danh nhắc không rõ vai trò = 0.6.
    - Mệnh đề đính chính ("thực ra", "giờ", "chuyển sang") được tin ở mức 1.0.
    - Mệnh đề suy đoán ("hình như", "có lẽ", "cân nhắc"...) bị nhân 0.4: dưới ngưỡng
      mặc định 0.7 của config nên không vào hồ sơ, nhưng vẫn truy cập được khi hạ ngưỡng.
    - Câu hỏi / câu yêu cầu truy xuất, mệnh đề nhiễu và phủ định vẫn bị loại hẳn.
    - Fact ghi sau đè fact ghi trước trong cùng một lời nhắn (xử lý đính chính).
    """

    updates: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        folded = sentence.casefold()
        if "?" in folded or any(cue in folded for cue in _RECALL_REQUEST_CUES):
            continue
        interests = _extract_interests(sentence)
        if interests:
            updates["interests"] = (interests[0], interests[1] * _hedge_multiplier(folded))
        for clause in _split_clauses(sentence):
            if _skip_clause(clause):
                continue
            hedge = _hedge_multiplier(clause.casefold())
            for field_name, (value, confidence) in _extract_clause_facts(clause):
                # Style giữ lần nói đầu trong một lời nhắn: các lần sau chỉ là nhắc lại.
                if field_name == "response_style" and field_name in updates:
                    continue
                confidence *= hedge
                existing = updates.get(field_name)
                if existing and existing[0] == value:
                    # Cùng một fact được nhắc lại: lấy bằng chứng chắc nhất làm tin cậy.
                    updates[field_name] = (value, max(existing[1], confidence))
                else:
                    updates[field_name] = (value, confidence)
    return updates


def extract_profile_updates(message: str) -> dict[str, str]:
    """Trích fact ổn định từ lời nhắn của user thành dict field -> giá trị.

    Chỉ giữ fact có độ tin cậy >= 0.5 (các mệnh đề suy đoán kiểu "hình như" bị loại);
    đây là API tương thích ngược — agent dùng phiên bản có confidence để áp ngưỡng config.
    """

    return {
        field_name: value
        for field_name, (value, confidence) in extract_profile_updates_with_confidence(message).items()
        if confidence >= _DEFAULT_CONFIDENCE
    }


def summarize_messages(
    messages: list[dict[str, str]],
    max_items: int = 6,
    previous_summary: str = "",
) -> str:
    """Tóm tắt heuristic: gộp summary trước đó với các message cũ thành bullet ngắn.

    Các dòng của summary cũ được giữ ở đầu để fact đã nén từ những lần compact trước
    không bị mất; mỗi message mới chỉ góp một dòng đã cắt ngắn, nên tổng dung lượng
    summary nhỏ hơn phần lịch sử mà nó thay thế.
    """

    lines: list[str] = []
    for line in previous_summary.splitlines():
        cleaned = line.strip(" -•\t")
        if cleaned and cleaned not in lines:
            lines.append(cleaned)
    for item in messages:
        content = item.get("content", "") if isinstance(item, dict) else str(item)
        cleaned = normalize_text(content)[:120]
        if cleaned and cleaned not in lines:
            lines.append(cleaned)
    return "\n".join(f"- {line}" for line in lines[:max(1, max_items)])


@dataclass
class UserProfileStore:
    """Lưu trữ bền vững: mỗi user một file `User.md` riêng dưới `root_dir`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        clean = str(user_id).strip()
        if not clean or ".." in clean or not _SAFE_USER_ID.match(clean):
            raise ValueError(f"User id không an toàn: {user_id!r}")
        return Path(self.root_dir) / clean / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0


@dataclass
class CompactMemoryManager:
    """Compact memory theo thread: giữ message gần nguyên văn, nén phần cũ vào summary.

    - `threshold_tokens` là ngưỡng kích hoạt (không phải trần tuyệt đối): khi tổng
      token của summary + messages vượt ngưỡng và còn message cũ để nén thì compact.
    - Mỗi thread có state riêng (messages, summary, compactions), không dùng chung.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread_state(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(
            thread_id, {"messages": [], "summary": "", "compactions": 0}
        )

    def _thread_tokens(self, thread_state: dict[str, object]) -> int:
        messages = thread_state["messages"]
        summary = thread_state["summary"]
        return estimate_tokens(summary) + sum(
            estimate_tokens(message["content"]) for message in messages
        )

    def _compact_if_needed(self, thread_state: dict[str, object]) -> None:
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        if len(messages) <= self.keep_messages:
            return
        if self._thread_tokens(thread_state) <= self.threshold_tokens:
            return
        old_messages = messages[:-self.keep_messages]
        thread_state["summary"] = summarize_messages(
            old_messages, max_items=6, previous_summary=str(thread_state["summary"])
        )
        thread_state["messages"] = messages[-self.keep_messages:]
        thread_state["compactions"] = int(thread_state["compactions"]) + 1

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._thread_state(thread_id)
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        self._compact_if_needed(thread_state)

    def context(self, thread_id: str) -> dict[str, object]:
        thread_state = self._thread_state(thread_id)
        return {
            "messages": [dict(message) for message in thread_state["messages"]],
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        return int(self._thread_state(thread_id)["compactions"])
