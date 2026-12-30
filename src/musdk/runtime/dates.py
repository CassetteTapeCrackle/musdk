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


def date_candidates(text: str, today: date) -> list[Option]:
    """Every date the request writes, as (label, date), in order of appearance, one per date."""
    found: list[tuple[int, str, date, str | None, bool]] = []
    lower = text.lower()
    for pattern_name, pattern in _PATTERNS:
        for match in pattern.finditer(lower):
            readings = list(dict.fromkeys(_readings(pattern_name, match, today)))
            notes = _reading_notes(pattern_name, len(readings))
            for index, day in enumerate(readings):
                note = notes[index] if notes else None
                found.append((match.start(), match.group(0), day, note, len(readings) > 1))
    # Every reading of an ambiguous phrase stays, so its group survives another phrase naming the same
    # day; a single reading is dropped when its day is already offered.
    taken = {day for _, _, day, _, ambiguous in found if ambiguous}
    options = []
    for _, written, day, note, ambiguous in sorted(found, key=lambda f: f[0]):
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
