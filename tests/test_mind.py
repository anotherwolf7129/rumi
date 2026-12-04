import json

from rumi import Mind, ScriptedBackend
from rumi.backends import extract_json
from rumi.brain.basal_ganglia import BasalGanglia
from rumi.brain.chemistry import Chemistry
from rumi.brain.cingulate import Monitor
from rumi.brain.hippocampus import EpisodicMemory
from rumi.brain.prefrontal import Workspace
from rumi.brain.temporal import ConceptGraph, SemanticMemory
from rumi.brain.vta import VTA
from rumi.brain.cerebellum import Cerebellum
from rumi.core import Proposal
from rumi.stream import Stream
from rumi.unconscious.habits import Habits
from rumi.unconscious.spreading import Activation


def make_backend(intuition_conf=0.9, critic=None, revised_conf=0.9, question=None, beliefs=None,
                 prediction="ok", insight=None):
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
        if role == "incubate":
            if insight:
                return json.dumps({"insight": insight, "confidence": 0.95})
            return json.dumps({"insight": None, "confidence": 0})
        if role == "daydream":
            return "a red kite over the river"
        raise AssertionError(f"unexpected role {role}")

    return ScriptedBackend(handler)


def roles(backend):
    return [r for r, _ in backend.calls]


def kinds(r, layer=None):
    return [t.kind for t in r.thoughts if layer is None or t.layer == layer]


# ---- the thinking cycle -------------------------------------------------

def test_confident_fast_path_gets_one_check_and_no_deliberation():
    b = make_backend(intuition_conf=0.95)
    r = Mind(b).step("what is 2 + 2?")
    assert r.answer == "fast answer"
    assert r.cycles == 0 and r.stop_reason == "confident"
    assert roles(b) == ["intuition", "critic", "predict"]


def test_low_confidence_triggers_deliberation():
    b = make_backend(intuition_conf=0.3, revised_conf=0.9)
    r = Mind(b).step("a hard question")
    assert r.answer == "careful answer"
    assert r.cycles >= 1 and "reviser" in roles(b)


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
    assert r.kind == "question" and "city" in r.answer


# ---- the thought stream -------------------------------------------------

def test_stream_records_every_region_and_raw_model_output():
    b = make_backend(intuition_conf=0.95)
    r = Mind(b).step("I love my dog Bori!")
    regions = {t.region for t in r.thoughts}
    for region in ["thalamus", "amygdala", "cerebellum", "locus coeruleus", "VTA", "hippocampus",
                   "spreading activation", "parietal cortex", "basal ganglia", "global workspace",
                   "anterior cingulate", "prefrontal cortex", "hypothalamus", "bloodstream"]:
        assert region in regions, region
    raw = [t for t in r.thoughts if t.kind == "raw intuition output"]
    assert raw and "fast answer" in raw[0].content and raw[0].data["prompt"]
    assert r.thoughts[-1].phase == "after"
    # the answer is kept apart from the stream
    assert r.answer == "fast answer"


def test_stream_has_both_layers_and_suppressed_thoughts():
    b = make_backend(intuition_conf=0.95)
    m = Mind(b)
    for t in ["my dog Bori likes the river", "the river was cold", "we walked by the river again"]:
        m.step(t)
    r = m.step("what should I cook tonight?")
    assert "conscious" in {t.layer for t in r.thoughts} and "unconscious" in {t.layer for t in r.thoughts}
    assert any(k.startswith("suppress") for k in kinds(r, "unconscious"))
    assert any(t.region == "default mode network" for t in r.thoughts)


def test_render_marks_layers_and_phases():
    b = make_backend(intuition_conf=0.95)
    r = Mind(b).step("hello there")
    text = r.thought_stream(view="full")
    assert "=== perception ===" in text and "◆" in text and "·" in text


def test_default_view_shows_only_thoughts():
    b = make_backend(intuition_conf=0.95)
    m = Mind(b)
    m.step("my dog Bori loves the river")
    r = m.step("HELP this is an emergency!!")
    text = r.thought_stream()
    for hidden in ["bloodstream", "pituitary", "cortisol", "raw intuition output", "attention", "store traces", "amygdala"]:
        assert hidden not in text, hidden
    for shown in ["◆ Intuition", '"fast answer"', "sure: 95%", "Self-check", "Decision", "first thoughts"]:
        assert shown in text, shown
    assert "· Daydream" in text and "(pushed aside)" in text  # unconscious thoughts stay visible
    body = r.thought_stream(view="body")
    assert "release cortisol" in body and "amygdala" in body and "admit answer" not in body
    full = r.thought_stream(view="full")
    assert "raw intuition output" in full and "bloodstream" in full and "admit answer" in full
    cats = {t.category for t in r.thoughts}
    assert cats == {"thought", "body", "mechanics"}
    assert "reached awareness" in r.summary() and "body and mechanics events hidden" in r.summary()


def test_literal_backslash_n_from_models_becomes_line_breaks():
    def handler(role, prompt, system):
        if role == "intuition":
            return json.dumps({"answer": "first point.\\n\\nsecond point.", "confidence": 0.95})
        if role == "critic":
            return json.dumps({"flaw": None, "severity": 0})
        return "ok"
    r = Mind(ScriptedBackend(handler)).step("tell me two things")
    assert r.answer == "first point.\n\nsecond point."


# ---- brain regions ------------------------------------------------------

def test_threat_triggers_hpa_axis_and_noradrenaline():
    b = make_backend(intuition_conf=0.95)
    m = Mind(b)
    na, cort = m.chem["noradrenaline"], m.chem["cortisol"]
    r = m.step("HELP this is an emergency, danger!!")
    assert m.chem["cortisol"] > cort and m.chem["noradrenaline"] > na
    assert any(t.region == "pituitary" for t in r.thoughts)


def test_high_cortisol_narrows_working_memory_and_budget():
    b = make_backend(intuition_conf=0.3, revised_conf=0.4)
    m = Mind(b)
    m.chem.levels["cortisol"] = 1.0
    m.chem.recovery = 0.0
    r = m.step("a hard question")
    assert m.workspace.capacity == 3
    assert any(t.kind == "thinking budget" for t in r.thoughts)
    assert r.cycles <= m.monitor.max_cycles - 1


def test_gate_capacity_suppression_and_snapshots():
    ws = Workspace(capacity=2)
    s = Stream()
    bg = BasalGanglia(threshold=0.2)
    bg.gate(ws, [Proposal("a", "x", "recall", "x", 0.9), Proposal("b", "x", "recall", "y", 0.5),
                 Proposal("c", "x", "recall", "z", 0.4), Proposal("d", "x", "recall", "q", 0.1)], s)
    assert [p.content for p in ws.contents] == ["x", "y"]
    texts = [t.content for t in s.events]
    assert any("workspace full" in t for t in texts) and any("below threshold" in t for t in texts)
    bg.gate(ws, [Proposal("e", "x", "recall", "w", 0.8)], s)
    assert [p.content for p in ws.contents] == ["w", "x"]
    assert ws.broadcasts[0][0].salience == 0.9
    assert any("dropped out of awareness" in t.content for t in s.events)


def test_episodic_recall_prefers_similar_and_salient():
    mem = EpisodicMemory()
    mem.encode("user", "my dog is called Bori", salience=0.9)
    mem.encode("user", "the weather is cold today", salience=0.2)
    hits = mem.recall("what is my dog's name")
    assert hits and "Bori" in hits[0][0].text


def test_surprise_and_curiosity():
    s = Stream()
    c = Cerebellum(prediction="they will ask about the weather tomorrow")
    low = c.observe("will the weather be nice tomorrow", s)
    c.prediction = "they will ask about the weather tomorrow"
    high = c.observe("tell me about quantum chromodynamics", s)
    assert low < high
    v, chem = VTA(), Chemistry()
    for x in [0.9, 0.7, 0.5, 0.3, 0.1]:
        v.observe_surprise(x, chem, s)
    assert v.curiosity > 0.5


def test_calibration_learns_overconfidence():
    mon = Monitor()
    for _ in range(20):
        mon.calibrate(0.9, 0.0)
    assert mon.bias > 0.5 and mon.adjust(0.9) < 0.4


# ---- unconscious --------------------------------------------------------

def test_spreading_activation_primes_unmentioned_concepts():
    g = ConceptGraph()
    g.add_text("dog bone park")
    g.add_text("dog leash walk")
    a = Activation()
    s = Stream()
    a.stimulate("dog", 1.0, s, "test")
    a.spread(g, s)
    active = dict(a.top(10))
    assert "bone" in active and "leash" in active
    assert any(t.kind == "primed" for t in s.events)


def test_incubation_produces_insight_on_a_later_turn():
    b = make_backend(intuition_conf=0.3, revised_conf=0.4, insight="It is 42")
    m = Mind(b)
    m.monitor.max_cycles = 1
    m.step("what is the answer to everything?")
    assert m.incubator.problems
    r = m.step("something else entirely")
    assert r.insights and r.insights[0]["insight"] == "It is 42"
    assert any(t.kind == "insight found" for t in r.thoughts)


def test_habit_forms_from_feedback_and_skips_deliberation():
    b = make_backend(intuition_conf=0.95)
    m = Mind(b)
    for _ in range(5):
        m.step("how are you")
        m.feedback(1.0)
    b.calls.clear()
    r = m.step("how are you")
    assert r.kind == "habit"
    assert "intuition" not in roles(b)


def test_habits_weaken_on_bad_feedback():
    h, s = Habits(), Stream()
    for _ in range(4):
        h.reinforce("hi", "hello!", 1.0, s)
    strong = h.habits[0].strength
    h.reinforce("hi", "hello!", 0.0, s)
    assert h.habits[0].strength < strong


def test_daydream_is_optional():
    b = make_backend(intuition_conf=0.95)
    r = Mind(b, daydream=True).step("hello")
    assert "daydream" in roles(b)
    assert any("red kite" in t.content for t in r.thoughts)


# ---- memory, sleep, persistence -----------------------------------------

def test_sleep_consolidates_into_beliefs_and_merges():
    beliefs = [{"belief": "JP's dog is called Bori", "confidence": 0.8, "sources": [1]}]
    b = make_backend(beliefs=beliefs)
    m = Mind(b)
    m.step("my dog is called Bori")
    r, s = m.sleep()
    assert r.replayed >= 2 and m.semantic.beliefs[0].text == "JP's dog is called Bori"
    assert any(t.kind == "replay episode" for t in s.events)
    m.step("Bori again")
    m.sleep()
    assert len(m.semantic.beliefs) == 1 and m.semantic.beliefs[0].support == 2


def test_sleep_pressure_triggers_sleep_automatically():
    b = make_backend(intuition_conf=0.95)
    m = Mind(b)
    m.step("my dog is called Bori")
    m.hypothalamus.sleep_pressure = 1.2
    r = m.step("hello")
    assert "consolidate" in roles(b)
    assert any(t.kind == "sleep summary" for t in r.thoughts)


def test_beliefs_are_recalled_into_workspace():
    b = make_backend(intuition_conf=0.95)
    m = Mind(b)
    m.semantic.upsert("JP's dog is called Bori", 0.9)
    r = m.step("what is my dog called?")
    assert any(t.kind == "admit recall" and "Bori" in t.content for t in r.thoughts)


def test_feedback_updates_monitor_salience_and_stress():
    b = make_backend(intuition_conf=0.9)
    m = Mind(b)
    m.step("hello")
    stress = m.hypothalamus.stress
    rpe, s = m.feedback(0.0)
    assert rpe < 0 and m.monitor.history and m.hypothalamus.stress > stress
    assert any(e.kind == "thought" and "wrong" in e.text for e in m.episodic.episodes)


def test_save_and_load_roundtrip(tmp_path):
    b = make_backend()
    m = Mind(b)
    m.step("remember this")
    m.semantic.upsert("a belief", 0.7)
    m.habits.reinforce("hi", "hello", 1.0, Stream())
    path = tmp_path / "s.json"
    m.save(path)
    m2 = Mind.load(path, b)
    assert len(m2.episodic.episodes) == len(m.episodic.episodes)
    assert m2.semantic.beliefs[0].text == "a belief"
    assert m2.habits.habits and m2.graph.edges and m2.turns == 1
    assert m2.chem.levels == m.chem.levels


def test_extract_json_handles_fences_and_prose():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('here: [{"b": "x}"}] done') == [{"b": "x}"}]
    assert extract_json("nothing") is None


def test_semantic_weaken_drops_dead_beliefs():
    sm = SemanticMemory()
    bl = sm.upsert("the sky is green", 0.3)
    sm.weaken(bl.id, 0.3)
    assert not sm.beliefs


# ---- fixes from the first real run --------------------------------------

def test_answers_are_not_penalized_for_sharing_no_words_with_the_question():
    def handler(role, prompt, system):
        if role == "intuition":
            return json.dumps({"answer": "Seoul", "confidence": 1.0})
        if role == "critic":
            return json.dumps({"flaw": None, "severity": 0})
        return "ok"

    r = Mind(ScriptedBackend(handler)).step("what's the capital of Korea")
    att = next(t for t in r.thoughts if t.kind == "attention" and "Seoul" in t.content)
    assert att.data["after"] >= att.data["before"] - 0.01
    assert "response to input" in att.content


def test_contractions_do_not_leave_stray_letters():
    from rumi.vectors import embed
    assert "s" not in embed("what's the capital of Korea")
    assert set(embed("what's the capital of Korea")) == {"capital", "korea"}


# ---- thought traces -----------------------------------------------------

def test_every_thought_of_a_turn_is_stored_as_a_trace():
    b = make_backend(intuition_conf=0.95)
    m = Mind(b)
    r = m.step("my dog Bori loves the river")
    assert m.traces.counts()["total"] == len(r.thoughts)
    layers = {t.layer for t in m.traces.traces}
    assert layers == {"conscious", "unconscious"}
    assert any(t.kind == "raw intuition output" for t in m.traces.traces)
    assert r.thoughts[-1].kind == "store traces"


def test_sleep_prunes_unconscious_traces_faster_than_conscious():
    b = make_backend(intuition_conf=0.95)
    m = Mind(b)
    for t in ["my dog Bori loves the river", "the weather is cold", "what should I cook?"]:
        m.step(t)
    before = m.traces.counts()
    _, s = m.sleep()
    after_one = m.traces.counts()
    assert after_one["unconscious"] < before["unconscious"]
    assert any(t.kind == "prune traces" for t in s.events)
    # weakest unconscious traces (0.08) are gone after one night; conscious (0.4) survive
    day_turns = {1, 2, 3}
    left = [t for t in m.traces.traces if t.turn in day_turns]
    assert all(t.layer == "conscious" or t.strength >= 0.05 for t in left)
    assert any(t.layer == "conscious" for t in left)
    for _ in range(20):
        m.sleep()
    day = [t for t in m.traces.traces if t.turn in day_turns and t.phase != "sleep"]
    assert not day  # even protected daytime traces fade eventually (last night's sleep log stays until the next)


def test_feedback_protects_a_turns_traces():
    b = make_backend(intuition_conf=0.95)
    m = Mind(b)
    m.step("first turn")
    m.step("second turn")
    m.feedback(0.0)  # strong surprise on turn 2
    for _ in range(3):
        m.sleep()
    c1 = sum(1 for t in m.traces.traces if t.turn == 1 and t.layer == "conscious")
    c2 = sum(1 for t in m.traces.traces if t.turn == 2 and t.layer == "conscious")
    assert c2 >= c1


def test_traces_survive_save_and_load(tmp_path):
    b = make_backend()
    m = Mind(b)
    m.step("remember this")
    path = tmp_path / "s.json"
    m.save(path)
    assert Mind.load(path, b).traces.counts() == m.traces.counts()


def test_old_traces_can_resurface_in_mind_wandering():
    b = make_backend(intuition_conf=0.95)
    m = Mind(b)
    m.step("my dog Bori loves the river")
    r = m.step("hello again")
    assert any("(an old thought" in t.content and t.region == "default mode network" for t in r.thoughts)


def test_only_real_thoughts_resurface_and_questions_are_not_repeated():
    b = make_backend(intuition_conf=0.3, revised_conf=0.4, question=("Which one?", 0.4))
    m = Mind(b)
    m.monitor.max_cycles = 3
    m.step("my dog Bori loves the river")
    r = m.step("tell me something")
    old = [t for t in r.thoughts if "(an old thought" in t.content]
    assert old, "something from turn 1 should be able to resurface"
    assert all("{" not in t.content and "never reached awareness (" not in t.data.get("text", "") and "(drifting" not in t.data.get("text", "") for t in old)
    admitted_q = [t for t in r.thoughts if t.kind == "admit question"]
    assert len(admitted_q) <= 1
