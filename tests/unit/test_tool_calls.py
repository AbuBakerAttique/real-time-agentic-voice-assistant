from voiceagent.llm.tool_calls import parse_tool_calls


def test_parses_a_tool_call():
    text = '<tool_call>\n{"name": "calculate", "arguments": {"expression": "2+2"}}\n</tool_call>'
    [call] = parse_tool_calls(text)
    assert call.name == "calculate" and call.arguments == {"expression": "2+2"}


def test_skips_malformed_blocks():
    assert parse_tool_calls("<tool_call>{not json}</tool_call>") == []
    assert parse_tool_calls('<tool_call>{"name": "x"}</tool_call>') == []
    assert parse_tool_calls("Just a normal answer.") == []
