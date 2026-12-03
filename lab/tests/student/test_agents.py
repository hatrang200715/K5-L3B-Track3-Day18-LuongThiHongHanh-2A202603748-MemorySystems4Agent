from __future__ import annotations

from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def make_config(tmp_path: Path):
    """Config cô lập cho test: state nằm trong tmp_path, ngưỡng compact thấp."""

    config = load_config(tmp_path)
    config.compact_threshold_tokens = 80
    config.compact_keep_messages = 2
    return config


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md đọc/ghi/sửa được, tách riêng user và chặn đường dẫn thoát ra ngoài."""

    store = UserProfileStore(tmp_path / "profiles")

    # Chưa có file -> đọc trả chuỗi rỗng, không lỗi.
    assert store.read_text("hanh") == ""

    # Ghi rồi đọc lại đúng nội dung, path_for trỏ đúng file.
    path = store.write_text("hanh", "- Tên: Hồng Hạnh\n- Nơi ở hiện tại: Huế\n")
    assert Path(path) == store.path_for("hanh")
    assert store.read_text("hanh") == "- Tên: Hồng Hạnh\n- Nơi ở hiện tại: Huế\n"

    # edit_text thay đúng MỘT lần xuất hiện đầu tiên.
    assert store.edit_text("hanh", "Huế", "Đà Nẵng") is True
    assert store.read_text("hanh") == "- Tên: Hồng Hạnh\n- Nơi ở hiện tại: Đà Nẵng\n"

    # Chuỗi không tồn tại -> False và nội dung không đổi.
    assert store.edit_text("hanh", "Nha Trang", "x") is False
    assert store.read_text("hanh") == "- Tên: Hồng Hạnh\n- Nơi ở hiện tại: Đà Nẵng\n"

    # Hai user không dùng chung file.
    store.write_text("minh", "- Tên: Minh\n")
    assert "Hồng Hạnh" not in store.read_text("minh")
    assert "Minh" not in store.read_text("hanh")

    # file_size tính theo byte UTF-8.
    content = "- Tên: Hồng Hạnh\n- Nơi ở hiện tại: Đà Nẵng\n"
    assert store.file_size("hanh") == len(content.encode("utf-8"))
    assert store.file_size("chua-ton-tai") == 0

    # User id nguy hiểm phải bị từ chối bằng ValueError.
    for unsafe in ("../../outside", "..\\outside", "C:/outside", "", ".."):
        with pytest.raises(ValueError):
            store.path_for(unsafe)


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài kích hoạt compact: giữ recent, summary kế thừa fact cũ, tách thread."""

    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("thread-a", "user", "Mình tên là Hồng Hạnh, đang ở Huế.")
    for index in range(15):
        manager.append("thread-a", "user", f"Bối cảnh dài không quan trọng số {index} " * 10)

    context = manager.context("thread-a")
    # Compact đã xảy ra nhiều lần.
    assert manager.compaction_count("thread-a") >= 2
    assert context["compactions"] == manager.compaction_count("thread-a")

    # Recent messages được giữ nguyên văn, đúng thứ tự.
    assert context["messages"][-1]["content"].startswith("Bối cảnh dài không quan trọng số 14")
    assert len(context["messages"]) == 2

    # Summary phải kế thừa fact từ lần compact đầu, không chỉ tóm tắt lượt gần nhất.
    summary = context["summary"]
    assert summary.strip()
    assert "hồng hạnh" in summary.casefold()

    # Thread khác độc lập hoàn toàn.
    manager.append("thread-b", "user", "Tin nhắn riêng của thread B.")
    assert manager.compaction_count("thread-b") == 0
    assert manager.context("thread-b")["messages"] == [
        {"role": "user", "content": "Tin nhắn riêng của thread B."}
    ]
    assert manager.context("thread-b")["summary"] == ""


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance mới ở thread mới; Baseline thì không."""

    config = make_config(tmp_path)

    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("hanh", "learn", "Mình tên là Hồng Hạnh. Mình đang sống ở Huế và làm MLOps engineer.")
    assert advanced.memory_file_size("hanh") > 0

    # Instance mới, thread mới: vẫn nhớ.
    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("hanh", "fresh", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"]
    lowered = answer.casefold()
    assert "hồng hạnh" in lowered
    assert "huế" in lowered
    assert "mlops engineer" in lowered

    # Correction thay fact cũ trong file hồ sơ, không giữ giá trị cũ.
    advanced.reply("hanh", "learn", "Mình không còn ở Huế nữa, giờ mình chuyển sang sống ở Đà Nẵng.")
    profile_text = advanced.profile_store.read_text("hanh")
    assert "Đà Nẵng" in profile_text
    correction_answer = advanced.reply("hanh", "fresh-2", "Hiện tại mình đang ở đâu?")["response"]
    assert "đà nẵng" in correction_answer.casefold()
    assert "huế" not in correction_answer.casefold()

    # Baseline: nhớ trong cùng thread, quên ở thread mới, không có file hồ sơ.
    # Cho Baseline state riêng để check "không tạo User.md" không dính hồ sơ của Advanced.
    from dataclasses import replace as dataclass_replace

    baseline_state = tmp_path / "baseline-state"
    baseline = BaselineAgent(
        dataclass_replace(config, state_dir=baseline_state), force_offline=True
    )
    baseline.reply("hanh", "thread-1", "Mình tên là Hồng Hạnh.")
    assert "hồng hạnh" in baseline.reply("hanh", "thread-1", "Mình tên gì?")["response"].casefold()
    assert "hồng hạnh" not in baseline.reply("hanh", "thread-2", "Mình tên gì?")["response"].casefold()
    assert baseline.memory_file_size("hanh") == 0
    assert not list(baseline_state.rglob("User.md"))


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Ở thread dài, Advanced xử lý ít prompt hơn Baseline nhờ compact."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    for index in range(30):
        text = ("Nội dung dài mô phỏng hội thoại thật để đẩy token lên nhanh. " * 10) + str(index)
        baseline.reply("hanh", "long", text)
        advanced.reply("hanh", "long", text)

    # Compact thực sự chạy ở phía Advanced.
    assert advanced.compaction_count("long") > 0
    context = advanced.compact_memory.context(f"hanh::long")
    assert len(context["messages"]) <= config.compact_keep_messages

    # Cả hai đều có xử lý prompt, nhưng Advanced phải thấp hơn rõ rệt.
    baseline_prompt = baseline.prompt_token_usage("long")
    advanced_prompt = advanced.prompt_token_usage("long")
    assert 0 < advanced_prompt < baseline_prompt

    # Agent tokens vẫn tăng theo từng lượt ở cả hai phía (không bỏ lượt).
    assert baseline.token_usage("long") > 0
    assert advanced.token_usage("long") > estimate_tokens("Nội dung dài mô phỏng hội thoại thật để đẩy token lên nhanh. " * 10)
