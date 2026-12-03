from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config

# Ngưỡng coi một câu trả lời là "gọn" trong heuristic chất lượng.
_CONCISE_ANSWER_CHARS = 200


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    return list(json.loads(Path(path).read_text(encoding="utf-8")))


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    """Điểm recall: đủ tất cả chuỗi kỳ vọng = 1, một phần = 0.5, không có = 0.

    Chuỗi so khớp được chuẩn hoá Unicode NFC và casefold trước khi kiểm tra;
    danh sách `expected` rỗng thì câu hỏi không chấm được và trả 0.
    """

    if not expected:
        return 0.0
    normalized_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in normalized_answer)
    if hits == 0:
        return 0.0
    return 1.0 if hits == len(expected) else 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic chất lượng trong [0, 5] cho chế độ offline (không phải LLM judge).

    Công thức: 1 điểm nếu câu trả lời không rỗng; +3 nếu recall đạt trọn vẹn,
    +1 nếu chỉ khớp một phần; +1 nếu câu trả lời gọn (<= 200 ký tự).
    Giới hạn: chỉ đo hình thức và khớp chuỗi, không đánh giá ngữ nghĩa như model thật.
    """

    if not answer.strip():
        return 0.0
    score = 1.0
    points = recall_points(answer, expected)
    if points == 1.0:
        score += 3.0
    elif points > 0:
        score += 1.0
    if len(answer) <= _CONCISE_ANSWER_CHARS:
        score += 1.0
    return score


def _reply_text(result: Any) -> str:
    if isinstance(result, dict):
        response = result.get("response", "")
        return response if isinstance(response, str) else str(response)
    return str(result)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent qua toàn bộ suite theo giao thức thống nhất.

    Mỗi conversation: nạp các turn vào một training thread riêng, sau đó hỏi ngay
    từng câu recall — mỗi câu một thread mới chưa có message nào. Token/prompt/compact
    được cộng từ TẤT CẢ thread đã dùng (training lẫn recall) một lần duy nhất ở cuối
    (giá trị tích luỹ theo thread), nên lịch sử lặp lại không bị đếm chồng.
    """

    users = sorted({str(conv["user_id"]) for conv in conversations})
    size_before = {user: agent.memory_file_size(user) for user in users}

    used_threads: set[str] = set()
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conversation in conversations:
        user_id = str(conversation["user_id"])
        training_thread = str(conversation["id"])
        used_threads.add(training_thread)

        for turn in conversation.get("turns", []):
            agent.reply(user_id, training_thread, str(turn))

        for index, question in enumerate(conversation.get("recall_questions", [])):
            recall_thread = f"{training_thread}::recall::{index}"
            used_threads.add(recall_thread)
            result = agent.reply(user_id, recall_thread, str(question["question"]))
            answer = _reply_text(result)
            expected = list(question.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens = sum(agent.token_usage(thread) for thread in used_threads)
    prompt_tokens = sum(agent.prompt_token_usage(thread) for thread in used_threads)
    compactions = sum(agent.compaction_count(thread) for thread in used_threads)
    memory_growth = sum(agent.memory_file_size(user) for user in users) - sum(size_before.values())

    mean_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    mean_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens,
        prompt_tokens_processed=prompt_tokens,
        recall_score=round(mean_recall, 3),
        response_quality=round(mean_quality, 3),
        memory_growth_bytes=memory_growth,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ sáu chỉ số theo hợp đồng."""

    header = (
        "| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall"
        " | Response quality | Memory growth (bytes) | Compactions |"
    )
    separator = "|---|---|---|---|---|---|---|"
    lines = [header, separator]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed}"
            f" | {row.recall_score} | {row.response_quality} | {row.memory_growth_bytes}"
            f" | {row.compactions} |"
        )
    return "\n".join(lines)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    suites = [
        ("Standard benchmark", root / "lab/raw-data/conversations.json"),
        ("Long-context stress benchmark", root / "lab/raw-data/advanced_long_context.json"),
    ]

    for title, dataset_path in suites:
        conversations = load_conversations(dataset_path)
        turns = sum(len(conv.get("turns", [])) for conv in conversations)
        recall_questions = sum(len(conv.get("recall_questions", [])) for conv in conversations)
        print(
            f"## {title} — {len(conversations)} conversation, {turns} lượt, {recall_questions} câu recall"
        )

        rows: list[BenchmarkRow] = []
        with tempfile.TemporaryDirectory() as tmp:
            for agent_name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
                # State tạm riêng cho từng agent: lần chạy sau bắt đầu sạch,
                # không mang hồ sơ nào từ suite hoặc lần chạy trước.
                agent_config = replace(config, state_dir=Path(tmp) / agent_name.lower())
                agent = agent_cls(agent_config, force_offline=True)  # type: ignore[call-arg]
                rows.append(run_agent_benchmark(agent_name, agent, conversations, agent_config))
        print(format_rows(rows))
        print()


if __name__ == "__main__":
    main()
