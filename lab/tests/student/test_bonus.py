"""Bonus B1 — Confidence threshold: fact yếu không được ghi vào User.md.

Chạy: python lab/tools/test_lab.py lab/tests/student/test_bonus.py -v
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import extract_profile_updates, extract_profile_updates_with_confidence


def make_config(tmp_path: Path, threshold: float | None = None):
    config = load_config(tmp_path)
    if threshold is not None:
        config.confidence_threshold = threshold
    return config


def test_confidence_scores_hedged_vs_direct_statements() -> None:
    """Câu khẳng định trực tiếp có tin cậy cao, câu suy đoán bị giảm mạnh."""

    confident = extract_profile_updates_with_confidence("Mình đang sống ở Huế.")
    assert confident["location"][0] == "Huế"
    assert confident["location"][1] >= 0.7

    hedged = extract_profile_updates_with_confidence("Hình như mình đang ở Nha Trang.")
    assert hedged["location"][0] == "Nha Trang"
    assert hedged["location"][1] < 0.7

    # API cũ chỉ giữ fact tự tin: câu suy đoán không được coi là fact ổn định.
    assert "location" not in extract_profile_updates("Hình như mình đang ở Nha Trang.")
    assert "huế" in extract_profile_updates("Mình đang sống ở Huế.")["location"].casefold()


def test_confidence_threshold_gates_profile_writes(tmp_path: Path) -> None:
    """Ở ngưỡng mặc định 0.7: fact yếu bị chặn, fact mạnh được ghi và không bị yếu đè."""

    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)

    # Trước: fact suy đoán KHÔNG tạo hồ sơ.
    agent.reply("hanh", "learn", "Hình như mình đang ở Nha Trang.")
    assert agent.memory_file_size("hanh") == 0
    assert "nha trang" not in agent.profile_store.read_text("hanh").casefold()

    # Fact khẳng định trực tiếp được ghi.
    agent.reply("hanh", "learn", "Mình đang sống ở Huế và làm MLOps engineer.")
    profile_text = agent.profile_store.read_text("hanh")
    assert "Huế" in profile_text and "MLOps engineer" in profile_text

    # Sau: fact yếu đến sau KHÔNG ghi đè fact mạnh.
    agent.reply("hanh", "learn", "Hình như mình đang ở Nha Trang.")
    profile_text = agent.profile_store.read_text("hanh")
    assert "Huế" in profile_text
    assert "nha trang" not in profile_text.casefold()

    # Recall ở thread mới chỉ trả giá trị đã được xác nhận.
    answer = agent.reply("hanh", "fresh", "Hiện tại mình đang ở đâu?")["response"].casefold()
    assert "huế" in answer and "nha trang" not in answer


def test_lower_threshold_admits_weak_facts(tmp_path: Path) -> None:
    """So trước/sau cùng một câu suy đoán khi hạ ngưỡng 0.7 -> 0.3."""

    weak_message = "Hình như mình đang ở Nha Trang."

    # Ngưỡng 0.7 (mặc định): bị chặn.
    strict = AdvancedAgent(
        replace(make_config(tmp_path), state_dir=tmp_path / "state-strict"), force_offline=True
    )
    strict.reply("hanh", "learn", weak_message)
    assert "nha trang" not in strict.profile_store.read_text("hanh").casefold()

    # Ngưỡng 0.3: cùng câu đó được ghi vào hồ sơ.
    lenient = AdvancedAgent(
        replace(make_config(tmp_path), state_dir=tmp_path / "state-lenient", confidence_threshold=0.3),
        force_offline=True,
    )
    lenient.reply("hanh", "learn", weak_message)
    assert "Nha Trang" in lenient.profile_store.read_text("hanh")


def test_explicit_correction_stays_above_threshold(tmp_path: Path) -> None:
    """Đính chính tường minh ("thực ra", "chuyển sang") luôn vượt ngưỡng mặc định."""

    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("hanh", "learn", "Mình đang sống ở Huế.")
    agent.reply("hanh", "learn", "Thực ra từ tuần này mình chuyển sang sống ở Đà Nẵng.")
    assert "Đà Nẵng" in agent.profile_store.read_text("hanh")

    answer = agent.reply("hanh", "fresh", "Hiện tại mình đang ở đâu?")["response"].casefold()
    assert "đà nẵng" in answer and "huế" not in answer


def test_memory_decay_fades_unreinforced_fact_but_keeps_recall(tmp_path: Path) -> None:
    """Bonus B2 — decay xác định: fact không nhắc lại yếu dần, rơi vào vùng mờ,
    nhưng vẫn được parse và recall bình thường (không quên fact còn đúng)."""
    import json

    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("hanh", "learn", "Mình tên là Hồng Hạnh. Mình nuôi một bé corgi tên Bơ.")

    # Nhiều epoch trôi qua (hồ sơ biến động) mà pet/name không được nhắc lại.
    for index in range(12):
        agent.reply("hanh", "learn", f"Mình thích Python và AI ({index}).")

    decay = json.loads((agent.profile_store.path_for("hanh").parent / "decay.json").read_text())
    pet_age = decay["epoch"] - decay["facts"]["pet"]["last_reinforced"]
    assert pet_age >= 9  # đồng hồ epoch xác định, không phụ thuộc thời gian thực
    assert 0.85**pet_age < 0.25  # fact yếu hơn ngưỡng floor

    # Fact cũ chuyển xuống vùng "fact mờ" trong User.md...
    profile_text = agent.profile_store.read_text("hanh")
    assert "Fact mờ" in profile_text
    faded_section = profile_text.split("Fact mờ", 1)[1]
    assert "corgi" in faded_section.casefold()

    # ...nhưng vẫn recall được ở thread mới (thiết kế không xóa).
    answer = agent.reply("hanh", "fresh", "Mình nuôi con gì?")["response"].casefold()
    assert "corgi" in answer


def test_memory_decay_reinforcement_keeps_fresh_fact(tmp_path: Path) -> None:
    """Bonus B2 — tần suất củng cố: fact được nhắc lại định kỳ không bao giờ mờ."""
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("hanh", "learn", "Mình nuôi một bé corgi tên Bơ.")
    for index in range(12):
        agent.reply("hanh", "learn", f"Mình thích Python và AI ({index}).")
        if index % 3 == 0:
            # Nhắc lại đúng giá trị cũ -> refresh mốc thời gian (reinforcement).
            agent.reply("hanh", "learn", "Mình vẫn nuôi một bé corgi tên Bơ.")

    profile_text = agent.profile_store.read_text("hanh")
    assert "Fact mờ" not in profile_text  # luôn ở vùng fact chính
    assert "corgi" in profile_text.casefold()
    assert "corgi" in agent.reply("hanh", "fresh", "Mình nuôi con gì?")["response"].casefold()


def test_memory_decay_aggressive_floor_shows_forgotten_true_fact_risk(tmp_path: Path) -> None:
    """Bonus B2 — nguy cơ: floor hào phóng khiến fact CÒN ĐÚNG bị chuyển vào vùng mờ
    chỉ vì lâu không nhắc; thiết kế archive-not-delete vẫn giữ recall được nó."""
    from dataclasses import replace

    agent = AdvancedAgent(
        replace(make_config(tmp_path), state_dir=tmp_path / "risk"),
        force_offline=True,
        decay_floor=0.95,
    )
    agent.reply("hanh", "learn", "Mình nuôi một bé corgi tên Bơ.")
    agent.reply("hanh", "learn", "Mình thích Python và AI.")  # 1 epoch -> pet strength 0.85 < 0.95

    profile_text = agent.profile_store.read_text("hanh")
    assert "Fact mờ" in profile_text and "corgi" in profile_text.casefold()
    # Nếu chính sách là XÓA fact mờ thì recall này sẽ mất — đây là nguy cơ đã né.
    assert "corgi" in agent.reply("hanh", "fresh", "Mình nuôi con gì?")["response"].casefold()


# --------------------------------------------------------------------------
# Bonus B3 — Live mode: chat model thật qua provider config, test bằng model giả
# (không cần mạng/API key; `_reply_live` import langchain_core lazily nên dùng
# pytest.importorskip để suite vẫn chạy được khi SDK chưa cài).
# --------------------------------------------------------------------------


class _StubMessage:
    def __init__(self, text: str) -> None:
        self.content = text


class _StubChatModel:
    """Chat model giả thay LLM thật: trả lời theo kịch bản, ghi lại prompt nhận được."""

    def __init__(self, script: list[str]) -> None:
        self.script = list(script)
        self.calls: list[list] = []

    def invoke(self, messages: list) -> _StubMessage:
        self.calls.append(list(messages))
        return _StubMessage(self.script.pop(0))


def test_live_mode_stays_dormant_offline(tmp_path: Path) -> None:
    """Bonus B3 — core luôn offline: mặc định và khi bị ép offline, live KHÔNG bật
    (người chấm không cần API key vẫn chạy được mọi phần bắt buộc)."""

    from agent_baseline import BaselineAgent

    assert load_config(tmp_path).live_mode is False

    forced = BaselineAgent(replace(load_config(tmp_path), live_mode=True), force_offline=True)
    assert forced.langchain_agent is None
    assert forced.reply("hanh", "t1", "Chào bạn.")["mode"] == "offline"

    advanced = AdvancedAgent(replace(load_config(tmp_path), live_mode=True), force_offline=True)
    assert advanced.langchain_agent is None
    assert advanced.reply("hanh", "t1", "Chào bạn.")["mode"] == "offline"


def test_live_mode_baseline_routes_to_chat_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bonus B3 — baseline live: reply() route sang _reply_live, lịch sử thread
    được nạp vào prompt và bộ đếm token vẫn chạy cùng thước đo với offline.

    `build_chat_model` được thay bằng model giả để test không cần API key và
    không kéo SDK provider vào `sys.modules` (giữ nguyên ràng buộc import lazy).
    """

    pytest.importorskip("langchain_core")
    import agent_baseline

    stub = _StubChatModel(["Chào Hồng Hạnh!", "Bạn vừa nói mình tên là Hồng Hạnh."])
    monkeypatch.setattr(agent_baseline, "build_chat_model", lambda config: stub)
    agent = agent_baseline.BaselineAgent(replace(load_config(tmp_path), live_mode=True), force_offline=False)
    assert agent.langchain_agent is stub

    result = agent.reply("hanh", "t1", "Mình tên là Hồng Hạnh.")
    assert result["mode"] == "live"
    assert result["response"] == "Chào Hồng Hạnh!"
    assert result["prompt_tokens"] > 0 and agent.token_usage("t1") > 0

    # Lượt sau: system + lịch sử thread (user/ai) + message mới đều vào prompt.
    agent.reply("hanh", "t1", "Mình vừa nói gì?")
    assert len(agent.langchain_agent.calls[1]) == 4
    assert "Hồng Hạnh" in agent.langchain_agent.calls[1][-2].content


def test_live_mode_advanced_keeps_memory_layers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bonus B3 — advanced live: 3 lớp memory (extract→User.md, compact, prompt
    context) chạy đúng như offline, chỉ bước sinh response là qua model thật."""

    pytest.importorskip("langchain_core")
    import agent_advanced

    stub = _StubChatModel(["Chào bạn!", "Bạn là Hồng Hạnh."])
    monkeypatch.setattr(agent_advanced, "build_chat_model", lambda config: stub)
    agent = AdvancedAgent(replace(load_config(tmp_path), live_mode=True), force_offline=False)
    assert agent.langchain_agent is stub

    result = agent.reply("hanh", "learn", "Mình tên là Hồng Hạnh, đang sống ở Huế.")
    assert result["mode"] == "live"

    # Lớp hồ sơ bền vững vẫn được ghi khi live.
    assert "Huế" in agent.profile_store.read_text("hanh")
    # Lớp compact memory có cả tin nhắn user lẫn assistant reply của model.
    context = agent.compact_memory.context("hanh::learn")
    assert {item["role"] for item in context["messages"]} == {"user", "assistant"}

    # Lượt sau: prompt của model gồm đúng 3 nguồn memory (profile + summary + recent).
    agent.reply("hanh", "learn", "Mình tên gì?")
    second_prompt = agent.langchain_agent.calls[1]
    system_text = second_prompt[0].content
    assert "Hồ sơ người dùng" in system_text and "Huế" in system_text
    assert any("Hồng Hạnh" in getattr(message, "content", "") for message in second_prompt[1:])

    # Bộ đếm token tích lũy như offline.
    assert agent.token_usage("learn") > 0
    assert agent.prompt_token_usage("learn") > 0
