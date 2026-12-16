"""The current local date and time."""

from collections.abc import Callable
from datetime import datetime

from pydantic import BaseModel

from voiceagent.tools.base import NoInput, Permission, Tool


class DatetimeOutput(BaseModel):
    weekday: str
    date: str
    time: str
    timezone: str


class GetDatetime(Tool):
    name = "get_datetime"
    description = "Get the current local date, weekday and time."
    Output = DatetimeOutput
    permission = Permission.SAFE
    timeout_s = 1.0

    def __init__(self, now: Callable[[], datetime] = lambda: datetime.now().astimezone()):
        self._now = now  # replaced in tests

    def run(self, args: NoInput) -> DatetimeOutput:
        now = self._now()
        # Written out in words: a small model misreads formats like 03/04/2026.
        return DatetimeOutput(
            weekday=f"{now:%A}",
            date=f"{now.day} {now:%B %Y}",
            time=f"{now:%H:%M}",
            timezone=now.tzname() or "local",
        )
