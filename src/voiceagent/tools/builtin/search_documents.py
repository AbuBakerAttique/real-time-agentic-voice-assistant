"""Find the passages of the project's documents that answer a question. Read-only."""

from pydantic import BaseModel, Field

from voiceagent.memory.index import Index
from voiceagent.tools.base import Permission, Tool, ToolInput

MAX_TEXT = 1_000  # five of them stay below the limit for one tool result


class SearchDocumentsInput(ToolInput):
    question: str = Field(
        min_length=3, max_length=300, description="What to look for, as a full question"
    )


class Passage(BaseModel):
    path: str
    section: str
    line: int
    text: str


class SearchDocumentsOutput(BaseModel):
    passages: list[Passage]  # best first; they may still not contain the answer


class SearchDocuments(Tool):
    name = "search_documents"
    description = (
        "Find passages in the user's documents (Markdown and text files) that answer a question."
    )
    Input = SearchDocumentsInput
    Output = SearchDocumentsOutput
    permission = Permission.SAFE
    timeout_s = 5.0

    def __init__(self, index: Index):
        self._index = index

    def run(self, args: SearchDocumentsInput) -> SearchDocumentsOutput:
        return SearchDocumentsOutput(
            passages=[
                Passage(
                    path=hit.path,
                    section=" > ".join(hit.headings),
                    line=hit.first_line,
                    text=hit.text[:MAX_TEXT],
                )
                for hit in self._index.search_documents(args.question, limit=5)
            ]
        )
