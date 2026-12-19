"""See and delete what the assistant has stored about you.

uv run python scripts/memory.py                     # remembered facts and conversations
uv run python scripts/memory.py --forget 3          # delete fact number 3
uv run python scripts/memory.py --delete-chat 2     # delete conversation number 2
uv run python scripts/memory.py --delete-all-chats

A fact deleted here also leaves the search index the next time the assistant starts.
"""

import argparse

from voiceagent.memory.facts import FactStore
from voiceagent.memory.history import HistoryStore
from voiceagent.tools import DATABASE


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--forget", type=int, metavar="NUMBER")
    choice.add_argument("--delete-chat", type=int, metavar="NUMBER")
    choice.add_argument("--delete-all-chats", action="store_true")
    args = parser.parse_args()
    facts, history = FactStore(DATABASE), HistoryStore(DATABASE)
    if args.forget is not None:
        print("Deleted." if facts.delete(args.forget) else "There is no such fact.")
    elif args.delete_chat is not None or args.delete_all_chats:
        print(f"Deleted {history.delete(args.delete_chat)} turns.")
    else:
        print("Remembered facts:")
        for fact in facts.all():
            print(f"  {fact.id}. {fact.text}")
        for turn in history.turns():
            print(f"\nConversation {turn.conversation}, {turn.said_at}")
            print(f"  you: {turn.user}\n  assistant: {turn.reply}")


if __name__ == "__main__":
    main()
