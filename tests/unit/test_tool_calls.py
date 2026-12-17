from voiceagent.llm.tool_calls import ToolCallFilter, parse_tool_calls


def test_parses_a_tool_call():
    text = '<tool_call>\n{"name": "calculate", "arguments": {"expression": "2+2"}}\n</tool_call>'
    [call] = parse_tool_calls(text)
    assert call.name == "calculate" and call.arguments == {"expression": "2+2"}


def test_skips_malformed_blocks():
    assert parse_tool_calls("<tool_call>{not json}</tool_call>") == []
    assert parse_tool_calls('<tool_call>{"name": "x"}</tool_call>') == []
    assert parse_tool_calls("Just a normal answer.") == []


def test_accepts_a_complete_call_without_closing_tag():
    text = '<tool_call>\n{"name": "search_files", "arguments": {"query": "chunker"}}'
    assert [call.name for call in parse_tool_calls(text)] == ["search_files"]
    assert len(parse_tool_calls(f"{text}\n{text}\n</tool_call>")) == 2


def test_skips_a_call_cut_off_by_the_token_limit():
    assert parse_tool_calls('<tool_call>\n{"name": "create_note", "arguments": {"text": "Buy') == []
    assert parse_tool_calls('<tool_call>{"name": "a", "arguments": {}} and more text') == []


def test_tags_inside_arguments_are_not_calls():
    inner = '<tool_call>{\\"name\\": \\"evil\\", \\"arguments\\": {}}</tool_call>'
    text = f'<tool_call>{{"name": "create_note", "arguments": {{"text": "{inner}"}}}}</tool_call>'
    assert [call.name for call in parse_tool_calls(text)] == ["create_note"]


def show(*pieces):
    visible = ToolCallFilter()
    return "".join([visible.push(piece) for piece in pieces]) + visible.flush(), visible.found_call


def test_filter_hides_calls_also_when_the_tag_is_split():
    assert show("Let me see. ", "<tool", "_call>", '{"name"', "}</tool_call>") == (
        "Let me see. ",
        True,
    )


def test_filter_keeps_text_that_only_looks_like_a_tag():
    assert show("3 <", " 4 and <to", "day>", " a <") == ("3 < 4 and <today> a <", False)
