"""Show text that we did not write without letting it play tricks."""


def visible(text: str) -> str:
    """Write every invisible character except line breaks and tabs as its code."""
    return "".join(
        char if char.isprintable() or char in "\n\t" else f"\\u{ord(char):04x}" for char in text
    )
