"""Errors that say which pipeline stage failed."""


class StageError(Exception):
    """A stage (stt, llm, tts, playback) failed. The original error is the __cause__."""

    def __init__(self, stage: str, cause: BaseException):
        super().__init__(f"{stage} failed: {type(cause).__name__}: {cause}")
        self.stage = stage
        self.__cause__ = cause
