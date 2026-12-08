"""Select short GSM8K word problems from the permitted training split."""


def short_steps(conversation, record):
    parts = conversation["messages"][-1]["content"]
    steps = sum(part["type"] == "python" for part in parts)
    return 1 <= steps <= 2
