import json

from rumi import Mind, ScriptedBackend
from rumi.backends import extract_json
from rumi.drives import Drives
from rumi.memory import EpisodicMemory, SemanticMemory
from rumi.monitor import Monitor
from rumi.workspace import Proposal, Workspace
from rumi.world_model import WorldModel


def make_backend(intuition_conf=0.9, critic=None, revised_conf=0.9, question=None, beliefs=None, prediction="ok"):
    def handler(role, prompt, system):
        if role == "intuition":
            return json.dumps({"answer": "fast answer", "confidence": intuition_conf})
        if role == "critic":
            if critic:
                return json.dumps({"flaw": critic[0], "severity": critic[1]})
            return json.dumps({"flaw": None, "severity": 0})
        if role == "reviser":
            return json.dumps({"answer": "careful answer", "confidence": revised_conf})
        if role == "curiosity":
            if question:
                return json.dumps({"question": question[0], "value": question[1]})
            return json.dumps({"question": None, "value": 0})
        if role == "predict":
            return prediction
        if role == "consolidate":
            return json.dumps(beliefs or [])
        raise AssertionError(f"unexpected role {role}")

    return ScriptedBackend(handler)


def roles(backend):
    return [r for r, _ in backend.calls]


def test_confident_fast_path_skips_deliberation():
    b = make_backend(intuition_conf=0.95)
    r = Mind(b).step("what is 2 + 2?")
    assert r.text == "fast answer"
    assert r.cycles == 0
    assert r.stop_reason == "confident"
    assert roles(b).count("critic") == 1  # one quick check of the gut answer
    assert "reviser" not in roles(b) and "curiosity" not in roles(b)


def test_fast_check_can_be_turned_off():
    b = make_backend(intuition_conf=0.95)
    m = Mind(b)
    m.monitor.check_fast = False
    m.step("what is 2 + 2?")
    assert roles(b) == ["intuition", "predict"]


def test_low_confidence_triggers_deliberation():
    b = make_backend(intuition_conf=0.3, revised_conf=0.9)
    r = Mind(b).step("a hard question")
    assert r.text == "careful answer"
    assert r.cycles >= 1
    assert "reviser" in roles(b)


def test_serious_critique_forces_thinking_even_when_confident():
    b = make_backend(intuition_conf=0.95, critic=("misread the question", 0.9), revised_conf=0.95)
    m = Mind(b)
    m.monitor.max_cycles = 2
    r = m.step("tricky")
    assert "reviser" in roles(b)
    assert r.stop_reason == "out of thinking budget"
    assert any(e.kind == "thought" and "misread" in e.text for e in m.episodic.episodes)


def test_asks_question_when_unsure_and_info_missing():
    b = make_backend(intuition_conf=0.2, revised_conf=0.3, question=("Which city do you mean?", 0.9))
    r = Mind(b).step("what's the weather there")
    assert r.kind == "question"
    assert "city" in r.text


def test_workspace_capacity_and_decay():
    ws = Workspace(capacity=2)
    ws.compete([Proposal("a", "recall", "x", 0.9), Proposal("b", "recall", "y", 0.5), Proposal("c", "recall", "z", 0.4)])
    assert [p.content for p in ws.contents] == ["x", "y"]
    ws.compete([Proposal("d", "recall", "w", 0.8)])
    # x decayed to 0.72, so the fresh proposal now leads
    assert [p.content for p in ws.contents] == ["w", "x"]
    # each broadcast is a snapshot, so decay later does not rewrite history
    assert ws.broadcasts[0][0].salience == 0.9


def test_episodic_recall_prefers_similar_and_salient():
    mem = EpisodicMemory()
    mem.add("user", "my dog is called Bori", salience=0.9)
    mem.add("user", "the weather is cold today", salience=0.2)
    hits = mem.recall("what is my dog's name")
    assert hits and "Bori" in hits[0][0].text


def test_sleep_consolidates_into_beliefs_and_merges():
    beliefs = [{"belief": "JP's dog is called Bori", "confidence": 0.8, "sources": [1]}]
    b = make_backend(beliefs=beliefs)
    m = Mind(b, sleep_every=0)
    m.step("my dog is called Bori")
    report = m.sleep()
    assert report.replayed >= 2
    assert m.semantic.beliefs[0].text == "JP's dog is called Bori"
    assert not m.episodic.unconsolidated()
    m.step("Bori again")
    m.sleep()
    assert len(m.semantic.beliefs) == 1
    assert m.semantic.beliefs[0].support == 2
    assert m.semantic.beliefs[0].confidence > 0.8


def test_beliefs_are_recalled_into_workspace():
    b = make_backend(intuition_conf=0.95)
    m = Mind(b)
    m.semantic.upsert("JP's dog is called Bori", 0.9)
    r = m.step("what is my dog called?")
    first = r.trace[0]
    assert any(p["kind"] == "recall" and "Bori" in p["content"] for p in first)


def test_calibration_learns_overconfidence():
    mon = Monitor()
    for _ in range(20):
        mon.calibrate(0.9, 0.0)
    assert mon.bias > 0.5
    assert mon.adjust(0.9) < 0.4


def test_feedback_updates_monitor_and_salience():
    b = make_backend(intuition_conf=0.9)
    m = Mind(b)
    m.step("hello")
    rpe = m.feedback(0.0)
    assert rpe < 0
    assert m.monitor.history
    assert any(e.kind == "thought" and "wrong" in e.text for e in m.episodic.episodes)


def test_surprise_and_curiosity():
    w = WorldModel(prediction="they will ask about the weather tomorrow")
    assert w.observe("will the weather be nice tomorrow") < w_obs("tell me about quantum chromodynamics")
    d = Drives()
    for s in [0.9, 0.7, 0.5, 0.3, 0.1]:
        d.observe_surprise(s)
    assert d.curiosity > 0.5  # errors are falling, so there is learning progress


def w_obs(text):
    return WorldModel(prediction="they will ask about the weather tomorrow").observe(text)


def test_save_and_load_roundtrip(tmp_path):
    b = make_backend()
    m = Mind(b)
    m.step("remember this")
    m.semantic.upsert("a belief", 0.7)
    path = tmp_path / "s.json"
    m.save(path)
    m2 = Mind.load(path, b)
    assert len(m2.episodic.episodes) == len(m.episodic.episodes)
    assert m2.semantic.beliefs[0].text == "a belief"
    assert m2.turns == 1


def test_extract_json_handles_fences_and_prose():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('here: [{"b": "x}"}] done') == [{"b": "x}"}]
    assert extract_json("nothing") is None


def test_semantic_weaken_drops_dead_beliefs():
    s = SemanticMemory()
    b = s.upsert("the sky is green", 0.3)
    s.weaken(b.id, 0.3)
    assert not s.beliefs
