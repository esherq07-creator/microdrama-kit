"""Who says what. Pure functions, all unit-tested.

Narration text switches speaker with a character id in curly braces:

    The door opened. {mother} [angry] Where have you been? {ben} [scared] Nowhere!

Every line starts with the narrator, and `{narrator}` switches back inside a line.
"""
from __future__ import annotations

import re

from . import timing

NARRATOR = "narrator"
SPEAKER_RE = re.compile(r"\{\s*([^{}]*?)\s*\}")


def split_line(line: str) -> list[tuple[str, str]]:
    """One line as (speaker, text) turns. Empty stretches are dropped."""
    parts = SPEAKER_RE.split(line)
    pairs = [(NARRATOR, parts[0])] + list(zip(parts[1::2], parts[2::2]))
    return [(who, " ".join(text.split())) for who, text in pairs if text.strip()]


def turns(lines: list[str]) -> list[tuple[str, str]]:
    """The whole script as turns. A speaker who carries on into the next line stays one
    turn, so their delivery does not reset there."""
    out: list[tuple[str, str]] = []
    for line in lines:
        for who, text in split_line(line):
            if out and out[-1][0] == who:
                out[-1] = (who, f"{out[-1][1]} {text}")
            else:
                out.append((who, text))
    return out


def turn_durations(gaps: list[tuple[float, float]], count: int, total: float) -> list[float] | None:
    """How long each turn lasts, cut mid-gap. None unless there is exactly one gap per change of turn."""
    inner = [(a, b) for a, b in gaps if a > 0.05 and b < total - 0.05]
    if len(inner) != count - 1:
        return None
    cuts = [0.0] + [(a + b) / 2 for a, b in inner] + [total]
    return [round(b - a, 3) for a, b in zip(cuts, cuts[1:])]


def line_durations(lines: list[str], per_turn: list[float], silences: list[tuple[float, float]]) -> list[float]:
    """Per-line durations from per-turn ones. Where one turn runs over several lines, it is
    split at real pauses inside that turn."""
    pieces: list[tuple[str, list[tuple[int, str]]]] = []      # speaker, [(line number, text)]
    for n, line in enumerate(lines):
        for who, text in split_line(line):
            if pieces and pieces[-1][0] == who:
                pieces[-1][1].append((n, text))
            else:
                pieces.append((who, [(n, text)]))
    out, start = [0.0] * len(lines), 0.0
    for (_, said), length in zip(pieces, per_turn):
        inside = [(a - start, b - start) for a, b in silences if a >= start and b <= start + length]
        for (n, _), d in zip(said, timing.blocks_from_silences(inside, [t for _, t in said], length)):
            out[n] += d
        start += length
    return [round(d, 3) for d in out]


def speakers(line: str) -> list[str]:
    """Everyone but the narrator who speaks in a line, in order of first appearance."""
    return list(dict.fromkeys(who for who, _ in split_line(line) if who != NARRATOR))


def problems(line: str) -> list[str]:
    """Mistakes in one line's speaker marks."""
    found = []
    if re.search(r"[{}]", SPEAKER_RE.sub("", line)):
        found.append("unmatched { or } around a speaker")
    marks = [who for who in SPEAKER_RE.findall(line)]
    if "" in marks:
        found.append("empty {} speaker mark")
    if any(not timing.strip_tags(text) for _, text in split_line(line)) or \
            len([1 for who, _ in split_line(line) if who != NARRATOR]) < len([m for m in marks if m != NARRATOR]):
        found.append("a speaker mark with no words after it")
    return found
