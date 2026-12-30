"""Candidate dates read from the request: code turns "friday" into a date, the model only picks one.

An ambiguous phrase gives every reading as its own candidate ("next friday" is the coming friday or
the one a week later; 03/04 is the 3rd of April or March 4th), so the choice stays with the model.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

from musdk.contract.schema import Option

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
SMALL_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                 "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
# Whole month names or the usual abbreviations, so "3 marbles" and "review 12 decisions" are no dates.
_MONTH = r"(" + "|".join([*MONTHS, "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sept", "sep", "oct", "nov",
                         "dec"]) + r")\b\.?"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"(?:,?\s+(\d{4}))?"

_PATTERNS = [
    ("relative", re.compile(r"\b(day after tomorrow|tomorrow|today|tonight)\b")),
    ("weekday", re.compile(r"\b(next\s+|this\s+|last\s+)?(" + "|".join(WEEKDAYS) + r")\b")),
    ("in", re.compile(r"\bin\s+(\d{1,3}|" + "|".join(SMALL_NUMBERS) + r")\s+(days?|weeks?)\b")),
    ("iso", re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")),
    ("day_month", re.compile(r"\b" + _DAY + r"\s+(?:of\s+)?" + _MONTH + _YEAR + r"\b")),
    ("month_day", re.compile(r"\b" + _MONTH + r"\s+" + _DAY + _YEAR + r"\b")),
    ("slash", re.compile(r"(?<![\d/])\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b")),
]


def _quote_pattern(opener: str, closer: str) -> str:
    """One quote form: escapes are kept inside the span, and an apostrophe between two word characters
    is part of it, so "Bob's party" and 'Don't panic' are read whole."""
    inner = rf"\\.|[^{re.escape(closer)}\\]"
    if opener in "'‘":
        inner += rf"|(?<=\w){re.escape(closer)}(?=\w)"
    return rf"{re.escape(opener)}((?:{inner}){{1,200}}){re.escape(closer)}"


# A quoted span, quote marks included. A quote does not open right after a word character, nor close
# right before one, so "I'm" is not a quote. Shared with candidates.py.
QUOTED_SPAN = re.compile(r"(?<!\w)(?:" + "|".join(
    _quote_pattern(opener, closer) for opener, closer in
    [('"', '"'), ("'", "'"), ("`", "`"), ("“", "”"), ("‘", "’")]) + r")(?!\w)")
_TOKEN = re.compile(r"[A-Za-z]+")
# Words written before a date that belong to it when a date is cut out of the text ("due friday").
DATE_LEAD_WORDS = ("on", "by", "due", "for", "until", "till", "before")
_DATE_WORDS = (*WEEKDAYS, *MONTHS, "today", "tonight", "tomorrow")
# Real words one edit away from a date word: they are never read as a misspelled date.
_NEVER_SNAP = frozenset({
    "match", "marsh", "larch", "parch", "sundae", "sundry", "toady", "toddy", "frida", "deceiver",
})
_SnapMap = list[tuple[int, int]]


def date_spans(text: str, today: date) -> list[tuple[int, int, str, date]]:
    """Where the text writes a date, as (start, end, written, date) in order of appearance.

    start and end index text itself, also when a misspelled date word was read ("saturady"). An
    ambiguous phrase gives one tuple per reading, with the same span.
    """
    return [(start, end, text[start:end], day) for start, end, _, day, _, _ in _found(text, today)]


def mask_date_spans(text: str, today: date | None = None, lead_words: tuple[str, ...] = DATE_LEAD_WORDS,
                    fill: str = ";") -> str:
    """The text with every date phrase and the lead words just before it ("on", "due") blanked out.

    The result has the length of text: each phrase becomes fill followed by spaces, so positions in
    the masked text are positions in text.
    """
    spans = sorted({(start, end) for start, end, *_ in _found(text, today or date.today())})
    lead = re.compile(r"(?:\b(?:" + "|".join(map(re.escape, lead_words)) + r")\s+)+$", re.IGNORECASE) \
        if lead_words else None
    out = list(text)
    for start, end in spans:
        if lead is not None:
            match = lead.search(text[:start])
            if match is not None:
                start = match.start()
        out[start:end] = fill + " " * (end - start - 1)
    return "".join(out)


def normalize_date_typos(text: str) -> str:
    """The text with misspelled date words outside quotes written correctly ("wendsday" -> "wednesday")."""
    return _normalized(text)[0]


def snap_date_word(word: str) -> str:
    """The date word a single token misspells, lowercased, or the token lowercased if it is none.

    One edit (a transposition counts as one) is allowed for words of 5 to 7 letters, two edits for a
    target of 8 or more letters with the same first letter. A tie between targets, a real word in
    _NEVER_SNAP or a word that is already a date word is left as it is.
    """
    lower = word.lower()
    if lower in _DATE_WORDS or lower in _NEVER_SNAP or len(lower) < 5:
        return lower
    best: list[tuple[int, str]] = []
    for target in _DATE_WORDS:
        if lower == f"{target}s":
            continue
        if target in MONTHS and len(target) < 6:
            continue
        if abs(len(target) - len(lower)) > 2:
            continue
        distance = _edit_distance(lower, target)
        near = distance <= 1 and len(lower) <= 7
        far = distance <= 2 and len(target) >= 8 and lower[0] == target[0]
        if near or far:
            best.append((distance, target))
    best.sort()
    if not best or (len(best) > 1 and best[0][0] == best[1][0]):
        return lower
    return best[0][1]


def _edit_distance(a: str, b: str) -> int:
    """Optimal string alignment distance: insertions, deletions, substitutions, adjacent swaps."""
    previous2: list[int] = []
    previous = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        current = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                current[j] = min(current[j], previous2[j - 2] + 1)
        previous2, previous = previous, current
    return previous[len(b)]


def _normalized(text: str) -> tuple[str, _SnapMap]:
    """The text with date typos fixed, and for each of its characters the (start, end) it came from."""
    quoted = [(m.start(), m.end()) for m in QUOTED_SPAN.finditer(text)]
    parts: list[str] = []
    source: _SnapMap = []
    position = 0
    for token in _TOKEN.finditer(text):
        if any(start <= token.start() < end for start, end in quoted):
            continue
        snapped = snap_date_word(token.group(0))
        if snapped == token.group(0).lower():
            continue
        parts.append(text[position:token.start()])
        source += [(i, i + 1) for i in range(position, token.start())]
        parts.append(snapped)
        source += [(token.start(), token.end())] * len(snapped)
        position = token.end()
    parts.append(text[position:])
    source += [(i, i + 1) for i in range(position, len(text))]
    return "".join(parts), source


def _found(text: str, today: date) -> list[tuple[int, int, str, date, str | None, bool]]:
    """Every reading as (start, end, written, date, note, ambiguous); start and end index text and
    written is that span of text in lowercase, as the user wrote it."""
    normalized, source = _normalized(text)
    # Lowercased one character at a time, so positions stay those of normalized ("İ" grows when lowered).
    lower = "".join(c.lower() if len(c.lower()) == 1 else c for c in normalized)
    found = []
    for pattern_name, pattern in _PATTERNS:
        for match in pattern.finditer(lower):
            readings = list(dict.fromkeys(_readings(pattern_name, match, today)))
            notes = _reading_notes(pattern_name, len(readings))
            start, end = source[match.start()][0], source[match.end() - 1][1]
            for index, day in enumerate(readings):
                note = notes[index] if notes else None
                found.append((start, end, text[start:end].lower(), day, note, len(readings) > 1))
    return sorted(found, key=lambda item: item[0])


def date_candidates(text: str, today: date) -> list[Option]:
    """Every date the request writes, as (label, date), in order of appearance, one per date."""
    found = _found(text, today)
    # Every reading of an ambiguous phrase stays, so its group survives another phrase naming the same
    # day; a single reading is dropped when its day is already offered.
    taken = {day for _, _, _, day, _, ambiguous in found if ambiguous}
    options = []
    for _, _, written, day, note, ambiguous in found:
        if day not in taken or ambiguous:
            taken.add(day)
            prefix = f"{note}: " if note else ""
            option = (f"{written} ({prefix}{day.strftime('%A')} {day.isoformat()})", day)
            if option not in options:
                options.append(option)
    return options


def ambiguity_groups(options: list[Option]) -> list[list[int]]:
    """Index groups of options that are readings of the same written phrase."""
    groups: dict[str, list[int]] = {}
    for index, (label, _) in enumerate(options):
        groups.setdefault(label.split(" (", 1)[0], []).append(index)
    return [indices for indices in groups.values() if len(indices) > 1]


def _reading_notes(pattern_name: str, count: int) -> list[str]:
    if count < 2:
        return []
    if pattern_name == "weekday":
        return ["coming", "one week later"]
    if pattern_name == "slash":
        return ["day first", "month first"]
    return []


def _readings(pattern_name: str, match: re.Match, today: date) -> list[date]:
    if pattern_name == "relative":
        return [today + timedelta(days={"today": 0, "tonight": 0, "tomorrow": 1}.get(match.group(1), 2))]
    if pattern_name == "weekday":
        index, qualifier = WEEKDAYS.index(match.group(2)), (match.group(1) or "").strip()
        if qualifier == "last":
            return [today - timedelta(days=(today.weekday() - index - 1) % 7 + 1)]
        coming = today + timedelta(days=(index - today.weekday() - 1) % 7 + 1)
        return [coming, coming + timedelta(days=7)] if qualifier == "next" else [coming]
    if pattern_name == "in":
        count = int(match.group(1)) if match.group(1).isdigit() else SMALL_NUMBERS[match.group(1)]
        return [today + timedelta(days=count * (7 if match.group(2).startswith("week") else 1))]
    if pattern_name == "iso":
        return _valid(today, int(match.group(1)), int(match.group(2)), int(match.group(3)))
    if pattern_name == "day_month":
        return _dated(today, _month_number(match.group(2)), int(match.group(1)), match.group(3))
    if pattern_name == "month_day":
        return _dated(today, _month_number(match.group(1)), int(match.group(2)), match.group(3))
    first, second, year = int(match.group(1)), int(match.group(2)), match.group(3)
    return _dated(today, second, first, year) + _dated(today, first, second, year)


def _month_number(written: str) -> int:
    return next(i for i, m in enumerate(MONTHS, 1) if m.startswith(written.rstrip(".")[:3]))


def _dated(today: date, month: int, day: int, year: str | None) -> list[date]:
    """A day and month, in the written year, or else the next time it comes (today included)."""
    if year:
        return _valid(today, int(year), month, day)
    this_year = _valid(today, today.year, month, day)
    if this_year and this_year[0] >= today:
        return this_year
    return _valid(today, today.year + 1, month, day)


def _valid(today: date, year: int, month: int, day: int) -> list[date]:
    try:
        return [date(year, month, day)]
    except ValueError:
        return []
