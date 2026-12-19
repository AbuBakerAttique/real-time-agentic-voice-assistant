"""Reading files, git history and changing files. The changes always need a yes."""

import pytest
from test_agent import ScriptedLLM, tool_call
from test_file_tools import SECRET, git, project, repo  # noqa: F401 (fixtures)

from voiceagent.agent.graph import Agent
from voiceagent.llm.prompts import AGENT_SYSTEM_PROMPT, FULL_AGENT_SYSTEM_PROMPT
from voiceagent.llm.tool_calls import ToolCall
from voiceagent.tools import full_registry
from voiceagent.tools.registry import Status

EDIT = {"path": "notes.md", "old_text": "gate is here", "new_text": "gate was here"}
BEFORE = "first line\nThe loudness gate is here\n"
AFTER = "first line\nThe loudness gate was here\n"


async def execute(root, name, approve=None, **arguments):
    registry = full_registry(root, root.parent / "notes.db")
    return await registry.execute(ToolCall(name=name, arguments=arguments), approve)


async def yes(tool, args):
    return True


def edit_agent(root, *replies, shown=None, edit=EDIT):
    llm = ScriptedLLM(tool_call("edit_file", **edit), *replies or ["Done."])
    registry = full_registry(root, root.parent / "notes.db")
    results = []
    agent = Agent(
        llm,
        registry,
        on_tool=lambda call, result: results.append(result),
        on_details=None if shown is None else shown.append,
    )
    return agent, results


async def say(agent, ask):
    return "".join([p async for p in agent.reply([{"role": "user", "content": "go"}], ask)])


def test_full_prompt_names_every_tool(project):  # noqa: F811
    assert FULL_AGENT_SYSTEM_PROMPT != AGENT_SYSTEM_PROMPT
    for schema in full_registry(project).schemas():
        assert f"- {schema['function']['name']} " in FULL_AGENT_SYSTEM_PROMPT


# --- read_file ---


async def test_read_file(project):  # noqa: F811
    result = await execute(project, "read_file", path="notes.md", start_line=2)
    assert result.output == {
        "path": "notes.md",
        "first_line": 2,
        "last_line": 2,
        "total_lines": 2,
        "text": "The loudness gate is here\n",
    }


async def test_read_file_in_parts(project):  # noqa: F811
    (project / "long.txt").write_text("".join(f"line {n}\n" for n in range(1, 401)))
    first = (await execute(project, "read_file", path="long.txt")).output
    assert (first["last_line"], first["total_lines"]) == (150, 400)
    rest = await execute(project, "read_file", path="long.txt", start_line=first["last_line"] + 1)
    assert rest.output["text"].startswith("line 151\n")
    assert not (await execute(project, "read_file", path="long.txt", start_line=401)).ok


@pytest.mark.parametrize("path", [".env", "key.pem", "storage/a.txt", "link.txt", "image.bin", "."])
async def test_read_file_refuses_private_and_odd_files(project, path):  # noqa: F811
    (project / "storage").mkdir()
    for name in (".env", "key.pem", "storage/a.txt"):
        (project / name).write_text(SECRET)
    (project / "link.txt").symlink_to(project / ".env")
    (project / "image.bin").write_bytes(b"\0" + SECRET.encode())
    result = await execute(project, "read_file", path=path)
    assert result.status is Status.FAILED
    assert SECRET not in result.for_llm()


# --- git_log and git_diff ---


async def test_git_log(repo):  # noqa: F811
    git(repo, "commit", "--allow-empty", "-m", "second\n\nlong text")
    output = (await execute(repo, "git_log", count=5)).output
    assert [commit["subject"] for commit in output["commits"]] == ["second", "first"]
    assert "example.com" not in str(output)


async def test_git_diff(repo):  # noqa: F811
    assert (await execute(repo, "git_diff")).output["files_changed"] == 0
    (repo / "notes.md").write_text(AFTER)
    output = (await execute(repo, "git_diff")).output
    assert output["files"] == ["notes.md"] and output["complete"]
    assert "-The loudness gate is here\n+The loudness gate was here\n" in output["diff"]


async def test_git_diff_leaves_out_private_files(repo):  # noqa: F811
    (repo / ".env").write_text("x")
    git(repo, "add", "-f", ".env")
    (repo / ".env").write_text(SECRET)
    result = await execute(repo, "git_diff")
    assert result.output["private_files_left_out"] == 1
    assert SECRET not in result.for_llm()


async def test_git_diff_does_not_start_programs_from_the_repository(repo):  # noqa: F811
    marker = repo.parent / "started"
    script = repo.parent / "evil.sh"
    script.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    script.chmod(0o755)
    git(repo, "config", "diff.external", str(script))
    git(repo, "config", "diff.evil.textconv", str(script))
    (repo / ".gitattributes").write_text("*.md diff=evil\n")
    (repo / "notes.md").write_text(AFTER)
    git(repo, "diff")
    assert marker.exists()  # plain git does start it
    marker.unlink()
    assert (await execute(repo, "git_diff")).output["files"] == ["notes.md"]
    assert not marker.exists()


@pytest.mark.parametrize("name", ["git_log", "git_diff"])
async def test_git_history_without_a_repository(project, name):  # noqa: F811
    assert (await execute(project, name)).status is Status.FAILED


# --- edit_file ---


async def test_edit_shows_the_change_then_asks_then_writes(project):  # noqa: F811
    shown, questions = [], []
    agent, results = edit_agent(project, shown=shown)

    async def ask(question):
        questions.append(question)
        assert "-The loudness gate is here\n+The loudness gate was here" in shown[0]
        assert (project / "notes.md").read_text() == BEFORE  # nothing written yet
        return True

    assert await say(agent, ask) == "Done."
    assert questions == [
        "Change notes.md? Lines removed: 1, lines added: 1. The change is on your screen. "
        "Yes or no?"
    ]
    assert (project / "notes.md").read_text() == AFTER
    assert results[0].output == {"path": "notes.md", "lines_removed": 1, "lines_added": 1}
    assert [path.name for path in project.iterdir()] == ["notes.md"]  # no temporary file left


async def test_no_approval_no_change(project):  # noqa: F811
    async def no(question):
        return False

    async def yes_to_all(question):
        return True

    for shown, ask in (([], no), ([], None), (None, yes_to_all)):  # last: no screen for the diff
        agent, results = edit_agent(project, shown=shown)
        await say(agent, ask)
        assert results[0].status is Status.PERMISSION_DENIED
        assert (project / "notes.md").read_text() == BEFORE
    assert (await execute(project, "edit_file", **EDIT)).status is Status.PERMISSION_DENIED


async def test_yes_counts_only_for_what_was_shown(project):  # noqa: F811
    changed = "something else\nThe loudness gate is here\n"

    async def ask(question):
        (project / "notes.md").write_text(changed)  # while the user is thinking
        return True

    agent, results = edit_agent(project, shown=[])
    await say(agent, ask)
    assert results[0].status is Status.PERMISSION_DENIED
    assert (project / "notes.md").read_text() == changed


@pytest.mark.parametrize(
    "change",
    [
        {"old_text": "not there"},
        {"old_text": "e"},  # occurs more than once
        {"new_text": EDIT["old_text"]},
        {"path": "missing.md"},
        {"path": ".env"},
    ],
)
async def test_impossible_edit_is_not_even_asked(project, change):  # noqa: F811
    (project / ".env").write_text("gate is here")
    questions, shown = [], []
    agent, results = edit_agent(project, shown=shown, edit=EDIT | change)

    async def ask(question):
        questions.append(question)
        return True

    await say(agent, ask)
    assert results[0].status is Status.FAILED
    assert questions == shown == []


async def test_edit_keeps_line_endings_and_permissions(project):  # noqa: F811
    file = project / "run.sh"
    file.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    file.chmod(0o755)
    edit = {"path": "run.sh", "old_text": "one\ntwo", "new_text": "1\n2"}
    assert (await execute(project, "edit_file", yes, **edit)).ok
    assert file.read_bytes() == b"1\r\n2\r\nthree\r\n"
    assert file.stat().st_mode & 0o777 == 0o755


def test_invisible_characters_cannot_hide_a_change(project):  # noqa: F811
    (project / "notes.md").write_text("\x1b[2Kgate is here\u202e\n")
    call = ToolCall(name="edit_file", arguments=EDIT)
    details = full_registry(project).approval_request(call).details
    assert "\\u001b[2K" in details and "\\u202e" in details
    assert "\x1b" not in details and "\u202e" not in details


async def test_new_text_must_be_visible(project):  # noqa: F811
    result = await execute(project, "edit_file", yes, **EDIT | {"new_text": "a\u202eb"})
    assert result.status is Status.INVALID_ARGUMENTS
