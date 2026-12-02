"""B2: memory decay có kiểm soát — đồng hồ logic theo số lượt, kết quả xác định."""

from __future__ import annotations

import unicodedata
from pathlib import Path

from agent_advanced import AdvancedAgent
from test_agents import make_config

FILLER = "Hôm nay mình đọc thêm tài liệu về dự án."  # không chứa fact nào


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _agent(tmp_path: Path, decay_turns: int) -> AdvancedAgent:
    agent = AdvancedAgent(make_config(tmp_path / f"decay_{decay_turns}"), force_offline=True)
    agent.decay_turns = decay_turns
    return agent


def _filler(agent: AdvancedAgent, user: str, n: int) -> None:
    for _ in range(n):
        agent.reply(user, "chat", FILLER)


def test_ttl_boundary(tmp_path: Path) -> None:
    """decay_turns=5: còn ở lượt thứ 5 sau lần nhắc cuối, mất ở lượt thứ 6."""

    agent = _agent(tmp_path, 5)
    agent.reply("u", "chat", "Mình nuôi một bé mèo mướp.")  # turn 1
    _filler(agent, "u", 5)                                    # turn 2..6 -> age = 5
    assert agent.profile_store.facts("u").get("pet") == "mèo mướp"
    _filler(agent, "u", 1)                                    # turn 7 -> age = 6
    assert "pet" not in agent.profile_store.facts("u")
    assert agent.decayed_fact_count == 1


def test_frequency_extends_lifetime(tmp_path: Path) -> None:
    """Hai fact cùng tuổi: fact nhắc 3 lần còn (ttl 15), fact nhắc 1 lần mất (ttl 5)."""

    agent = _agent(tmp_path, 5)
    agent.reply("u", "chat", "Món ăn yêu thích của mình là bún bò.")
    agent.reply("u", "chat", "Món ăn yêu thích của mình là bún bò.")
    agent.reply("u", "chat", "Món ăn yêu thích của mình là bún bò. Mình nuôi một bé thỏ.")
    meta = agent.profile_store.read_meta("u")
    assert meta["facts"]["favorite_food"]["hits"] == 3
    assert meta["facts"]["pet"]["hits"] == 1
    assert meta["facts"]["favorite_food"]["last_seen"] == meta["facts"]["pet"]["last_seen"]

    _filler(agent, "u", 8)  # cùng tuổi 8: > 5 nhưng <= 15
    facts = agent.profile_store.facts("u")
    assert facts.get("favorite_food") == "bún bò"
    assert "pet" not in facts


def test_reinforcement_refreshes_last_seen(tmp_path: Path) -> None:
    agent = _agent(tmp_path, 5)
    agent.reply("u", "chat", "Đồ uống yêu thích của mình là trà gừng.")  # turn 1
    _filler(agent, "u", 4)                                                # turn 5
    agent.reply("u", "chat", "Đồ uống yêu thích của mình là trà gừng.")  # turn 6: củng cố
    _filler(agent, "u", 6)                                                # turn 12: age 6 <= ttl 10
    assert agent.profile_store.facts("u").get("favorite_drink") == "trà gừng"


def test_correction_resets_hits(tmp_path: Path) -> None:
    agent = _agent(tmp_path, 5)
    for _ in range(3):
        agent.reply("u", "chat", "Đồ uống yêu thích của mình là trà gừng.")
    agent.reply("u", "chat", "Đồ uống yêu thích của mình là cà phê muối.")  # giá trị mới
    assert agent.profile_store.read_meta("u")["facts"]["favorite_drink"]["hits"] == 1


def test_protected_name_never_decays(tmp_path: Path) -> None:
    agent = _agent(tmp_path, 2)
    agent.reply("u", "chat", "Mình tên là Thanh Tùng. Mình nuôi một bé vẹt.")
    _filler(agent, "u", 30)
    facts = agent.profile_store.facts("u")
    assert facts.get("name") == "Thanh Tùng"
    assert "pet" not in facts
    # instance mới vẫn trả lời được tên (meta + User.md đều trên đĩa)
    fresh = AdvancedAgent(agent.config, force_offline=True)
    assert "thanh tùng" in _norm(fresh.reply("u", "t2", "Mình tên gì?")["response"])


def test_decay_off_matches_old_behavior(tmp_path: Path) -> None:
    script = ["Mình tên là Thanh Tùng.", "Mình nuôi một bé vẹt."] + [FILLER] * 30 + ["Mình nuôi con gì?"]
    off = _agent(tmp_path, 0)
    plain = AdvancedAgent(make_config(tmp_path / "plain"), force_offline=True)  # mặc định
    out_off = [off.reply("u", "chat", m) for m in script]
    out_plain = [plain.reply("u", "chat", m) for m in script]
    assert out_off == out_plain
    assert off.profile_store.read_text("u") == plain.profile_store.read_text("u")
    assert off.prompt_token_usage("chat") == plain.prompt_token_usage("chat")
    assert not off.profile_store.meta_path_for("u").exists()  # tắt decay thì không ghi meta
    assert "vẹt" in _norm(out_off[-1]["response"])


def test_risk_forgets_fact_that_is_still_true(tmp_path: Path) -> None:
    """GHI LẠI RỦI RO: user chưa bao giờ nói đã hết nuôi corgi, nhưng ít nhắc nên fact bị quên."""

    agent = _agent(tmp_path, 10)
    agent.reply("u", "chat", "Mình nuôi một bé corgi.")
    _filler(agent, "u", 15)
    ans = _norm(agent.reply("u", "t2", "Mình nuôi con gì?")["response"])
    assert "corgi" not in ans
    assert "chưa có thông tin" in ans
