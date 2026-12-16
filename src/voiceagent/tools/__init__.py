"""Tools the assistant can use."""

from voiceagent.tools.builtin.calculate import Calculate
from voiceagent.tools.builtin.get_datetime import GetDatetime
from voiceagent.tools.registry import ToolRegistry


def default_registry() -> ToolRegistry:
    return ToolRegistry([Calculate(), GetDatetime()])
