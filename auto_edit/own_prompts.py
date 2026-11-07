"""The sealed set of instruction prompts of our own, and the checker for answers to them.

9 kinds of instruction on 12 topics each. The wording does not come from any benchmark. check(kind, spec, text)
says whether an answer followed the instruction.
"""
import re

TOPICS = ["keeping bees on a city roof", "repairing a bicycle chain", "planning a night market stall",
          "teaching a parrot to whistle", "storing rainwater in a village", "restoring an old wooden boat",
          "running a chess club at a school", "growing chillies on a balcony", "mapping a cave by torchlight",
          "baking bread at high altitude", "training for a first long swim", "starting a neighbourhood tool library"]
ENDINGS = ["The kettle is on.", "That is all from the harbour.", "Please return the ladder by Friday.",
           "Wind the clock before you leave.", "See you at the old bridge.", "Mind the third step."]
WORDS = [("lantern", "copper"), ("ferry", "walnut"), ("anchor", "pepper"), ("thimble", "orchard"),
         ("compass", "ginger"), ("marble", "saddle")]
BANNED = ["very", "really", "good", "important", "many", "things"]


def build():
    """Returns the 108 sealed prompts as rows with an id, no answer and a seed."""
    rows = []
    for t, topic in enumerate(TOPICS):
        i = t % 6
        rows += [
            {"kind": "end_sentence", "spec": ENDINGS[i],
             "message": f"Write a short note about {topic}. "
                        f"The last sentence of your reply must be exactly: {ENDINGS[i]}"},
            {"kind": "closing_line", "spec": "Note to self:",
             "message": f"Give some advice on {topic}. After the advice, add one final line that begins with "
                        f"'Note to self:'."},
            {"kind": "summary_next", "spec": "",
             "message": f"Explain {topic}. Your first line must begin with 'Summary:' and your last line "
                        f"must begin with 'Next step:'."},
            {"kind": "dash_points", "spec": 4,
             "message": f"List tips for {topic}. Give exactly 4 points, each on its own line starting with '- '."},
            {"kind": "tilde_parts", "spec": 3,
             "message": f"Describe {topic} in exactly 3 parts. Put a line holding only ~~~ between the parts."},
            {"kind": "min_words", "spec": 180, "message": f"Write about {topic} in at least 180 words."},
            {"kind": "two_words", "spec": list(WORDS[i]),
             "message": f"Write a few sentences about {topic}. Use the words '{WORDS[i][0]}' and '{WORDS[i][1]}'."},
            {"kind": "no_word", "spec": BANNED[i],
             "message": f"Write a few sentences about {topic} without using the word '{BANNED[i]}'."},
            {"kind": "brackets", "spec": "",
             "message": f"Answer inside double square brackets, with nothing outside them: "
                        f"what is the first step in {topic}?"},
        ]
    for index, row in enumerate(rows):
        row["id"] = f"own_{index}"
        row["answer"] = None
        row["seed"] = 1000 + index
    return rows


def check(kind, spec, text):
    """Says whether a text follows the instruction of its kind. An empty text fails."""
    a = text.strip()
    lines = [l.strip() for l in a.split("\n") if l.strip()]
    if not lines:
        return False
    if kind == "end_sentence":
        return a.endswith(spec)
    if kind == "closing_line":
        return lines[-1].startswith(spec)
    if kind == "summary_next":
        return lines[0].startswith("Summary:") and lines[-1].startswith("Next step:")
    if kind == "dash_points":
        return sum(l.startswith("- ") for l in lines) == spec
    if kind == "tilde_parts":
        parts = re.split(r"\n\s*~~~\s*\n", a)
        return len(parts) == spec and all(p.strip() for p in parts)
    if kind == "min_words":
        return len(a.split()) >= spec
    if kind == "two_words":
        low = a.lower()
        return all(w in low for w in spec)
    if kind == "no_word":
        return re.search(r"\b" + spec + r"\b", a, re.I) is None
    if kind == "brackets":
        return a.startswith("[[") and a.endswith("]]")
    raise ValueError(kind)
