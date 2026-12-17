from voiceagent.llm.conversation import Conversation


def test_prompt_has_system_history_and_new_message():
    c = Conversation("be brief")
    c.commit("What is the capital of France?", "Paris.")
    assert c.messages_for("How many people live there?") == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "Paris."},
        {"role": "user", "content": "How many people live there?"},
    ]


def test_messages_for_does_not_store_anything():
    c = Conversation("s")
    c.messages_for("hello")
    assert c.turns == []


def test_only_recent_turns_are_kept():
    c = Conversation("s", max_turns=3)
    for i in range(5):
        c.commit(f"q{i}", f"a{i}")
    assert c.turns == [("q2", "a2"), ("q3", "a3"), ("q4", "a4")]
    roles = [m["role"] for m in c.messages_for("next")]
    assert roles == ["system"] + ["user", "assistant"] * 3 + ["user"]


def test_clear():
    c = Conversation("s")
    c.commit("q", "a")
    c.clear()
    assert c.turns == []


def test_old_turns_are_dropped_in_groups_so_the_prompt_start_stays_stable():
    c = Conversation("s", max_turns=12)
    starts = []
    for i in range(20):
        c.commit(f"q{i}", f"a{i}")
        starts.append(c.turns[0][0])
        assert len(c.turns) <= 12
    assert starts[:12] == ["q0"] * 12
    assert starts[12:16] == ["q4"] * 4
    assert starts[16:] == ["q8"] * 4


def test_tool_messages_are_dropped_together_with_their_turn():
    conversation = Conversation("system", max_turns=2)
    for number in range(3):
        steps = [{"role": "tool", "content": f"r{number}"}, {"role": "assistant", "content": "a"}]
        conversation.commit(f"q{number}", "a", steps)
    contents = [m["content"] for m in conversation.messages_for("new")]
    assert contents == ["system", "q1", "r1", "a", "q2", "r2", "a", "new"]
    conversation.clear()
    assert len(conversation.messages_for("new")) == 2
