"""Puts the tools, the memory and the prompt together, for the voice app and the typed chat."""

import logging
from collections.abc import Callable
from pathlib import Path

from voiceagent.core.settings import PROJECT_ROOT, Settings
from voiceagent.llm.prompts import AGENT_SYSTEM_PROMPT, FULL_AGENT_SYSTEM_PROMPT, with_memory
from voiceagent.llm.tool_calls import ToolCall
from voiceagent.memory.facts import Fact, FactStore
from voiceagent.memory.history import HistoryStore, Turn
from voiceagent.memory.index import Index, Memory
from voiceagent.tools import DATABASE, default_registry, full_registry
from voiceagent.tools.builtin.memory_tools import Forget, Recall, Remember
from voiceagent.tools.builtin.read_file import read_text
from voiceagent.tools.builtin.search_documents import SearchDocuments
from voiceagent.tools.sandbox import Workspace

log = logging.getLogger(__name__)

DOCUMENT_TYPES = {".md", ".txt"}
# From this similarity on, the documents are searched if the LLM wants to answer without a tool.
# 89% of 150 questions about the documents are above it, and 20% of 157 other requests from the
# validation examples, mostly ones about files and git.
CLOSE_MATCH = 0.62


class Toolbox:
    """`registry` and `system_prompt()`. The prompt changes when a fact is saved or deleted."""

    def __init__(
        self,
        settings: Settings,
        root: Path = PROJECT_ROOT,
        database: Path = DATABASE,
        make_embedder: Callable | None = None,
    ):
        self._index: Index | None = None
        self._memory: Memory | None = None
        self._on_change: Callable[[], None] = lambda: None
        self._history: HistoryStore | None = None
        self._conversation: int | None = None
        if not settings.all_tools:
            self.registry = default_registry(root, database)
            return
        self.registry = full_registry(root, database)
        self._history = HistoryStore(database)
        try:
            self._index = Index(database.parent / "qdrant", (make_embedder or _embedder)(settings))
        except Exception:
            # For example a second assistant is running: only one can open the index.
            log.exception("Memory and document search are off")
            return
        self._index.update_documents(read_documents(Workspace(root)))
        self._memory = Memory(FactStore(database), self._index)
        for tool in (
            SearchDocuments(self._index),
            Recall(self._memory),
            Remember(self._memory, lambda: self._on_change()),
            Forget(self._memory, lambda: self._on_change()),
        ):
            self.registry.register(tool)

    @property
    def keeps_history(self) -> bool:
        return self._history is not None

    def fallback_call(self, text: str) -> ToolCall | None:
        """Search the documents, if the question clearly fits them.

        Asked to decide for themselves, the models searched in 1 and 6 of 24 cases and otherwise
        guessed or said that they did not know.
        """
        if self._memory is None or self._index.document_similarity(text) < CLOSE_MATCH:
            return None
        return ToolCall(name=SearchDocuments.name, arguments={"question": text[:300]})

    def on_memory_change(self, callback: Callable[[], None]) -> None:
        self._on_change = callback

    def system_prompt(self) -> str:
        if self._history is None:
            return AGENT_SYSTEM_PROMPT
        if self._memory is None:
            return FULL_AGENT_SYSTEM_PROMPT
        return with_memory(FULL_AGENT_SYSTEM_PROMPT, [fact.text for fact in self._memory.newest()])

    def new_conversation(self) -> None:
        """The next turn starts a new saved conversation."""
        self._conversation = None

    def save_turn(self, user: str, reply: str) -> None:
        """Keep a finished turn. A full disk must not end the conversation."""
        if self._history is None:
            return
        try:
            if self._conversation is None:
                self._conversation = self._history.start()
            self._history.add(self._conversation, user, reply)
        except Exception:
            log.exception("The turn could not be saved")

    # For the memory page. They read files, so call them on a thread.

    def facts(self) -> list[Fact]:
        return self._memory.all() if self._memory else []

    def forget(self, fact_id: int) -> bool:
        deleted = self._memory is not None and self._memory.forget(fact_id)
        if deleted:
            self._on_change()
        return deleted

    def turns(self) -> list[Turn]:
        return self._history.turns() if self._history else []

    def delete_conversation(self, number: int) -> bool:
        if self._history is None:
            return False
        if number == self._conversation:
            self._conversation = None  # what is said from now on is a new one
        return self._history.delete(number) > 0

    def close(self) -> None:
        if self._index is not None:
            self._index.close()


def read_documents(workspace: Workspace) -> dict[str, str]:
    documents = {}
    for real in workspace.files():
        if real.suffix.lower() in DOCUMENT_TYPES:
            try:
                documents[workspace.relative(real)] = read_text(real)
            except Exception:
                log.warning("A document could not be read and is left out")
    return documents


def _embedder(settings: Settings):
    from voiceagent.memory.embeddings import Embedder

    return Embedder(settings)
