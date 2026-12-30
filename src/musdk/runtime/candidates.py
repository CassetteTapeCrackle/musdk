"""Candidate values for text arguments, read from the request: the model picks one, it never writes one.

Adapted from SystemOneAgents code/src/s1agent/candidates.py
(github.com/eltzanis/SystemOneAgents, Apache-2.0): quoted spans, content phrases and where a value
is written. Their path, number, biomedical and CSV readers are left out: our apps take none of them.
Every candidate is built from words the request writes, in order of appearance, without duplicates.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import cache

from musdk.backends.lexical import STOP_WORDS, words
from musdk.contract.schema import LanguageHints
from musdk.runtime.dates import MONTHS, WEEKDAYS, mask_date_spans, snap_date_word


def _quote_pattern(opener: str, closer: str) -> str:
    """One quote form: escapes are kept inside the span, and an apostrophe between two word characters
    is part of it, so "Bob's party" and 'Don't panic' are read whole."""
    inner = rf"\\.|[^{re.escape(closer)}\\]"
    if opener in "'‘":
        inner += rf"|(?<=\w){re.escape(closer)}(?=\w)"
    return rf"{re.escape(opener)}((?:{inner}){{1,200}}){re.escape(closer)}"


# A quote does not open right after a word character, nor close right before one, so "I'm" is not a quote.
_QUOTED = re.compile(r"(?<!\w)(?:" + "|".join(
    _quote_pattern(opener, closer) for opener, closer in
    [('"', '"'), ("'", "'"), ("`", "`"), ("“", "”"), ("‘", "’")]) + r")(?!\w)")
_ESCAPED_QUOTE = re.compile(r"\\([\"'`“”‘’])")
# A number (with decimals, a currency sign and a unit such as "3pm") or a word of any script.
_WORD = re.compile(r"[$€£]?\d+(?:[.,]\d+)*(?:[^\W\d_][\w'’+-]*)?|[^\W\d_][\w'’+-]*")
_BREAKS = re.compile(r"(?<!\d),|,(?!\d)|[;:()]|\b(?:and|or|then|with|from|in|on|of|into|to|for|by|as)\b",
                     re.IGNORECASE)

# Words that describe the request rather than name a value ("add buy milk", "please"). An app adds
# its own through LanguageHints.command_words.
COMMAND_WORDS = {
    "add", "create", "make", "put", "new", "remove", "delete", "drop", "erase", "clear", "rename",
    "change", "set", "move", "list", "show", "item", "items",
    "my", "your", "please", "thanks", "enough", "now", "later", "again", "also", "just"
}

_TIME_WORDS = {
    "today", "tonight", "tomorrow", "yesterday", "day", "days", "week", "weeks", "weekend", "weekends",
    "month", "months", "year", "years", "next", "this", "coming", "morning", "afternoon", "evening",
    "night", "noon", "midnight", "after", "before", *WEEKDAYS, *MONTHS, *(month[:3] for month in MONTHS),
}


# Words a title may hold inside ("date with janet", "walk to the park") in a loose title span.
_INTERIOR_WORDS = frozenset({"with", "of", "about", "for", "to", "at", "in", "on"})
# Of those, the ones that still end a title before a list name or a time ("to my list", "at noon").
_DESTINATION = (r"\b(?:for|to|at|in|on)\b(?=\s+(?:(?:my|the|your|our|this|that|a)\s+)?"
                r"(?:list|lists|todo|to-do|todos|tasks?|items?|noon|midnight|morning|afternoon|evening|"
                r"night|tonight|today|tomorrow|weekend|\d))")
# Words that lead into a date cut out of the text. "due" counts only when the app lists it as a title
# boundary word, so bare hints keep "pay rent due".
_DATE_LEADS = ("on", "by", "for", "until", "till", "before")


@cache
def _title_boundary(extra_words: tuple[str, ...], loose: bool = False) -> re.Pattern[str]:
    """Where a title span ends. A strict span ends at every function word; a loose one keeps the
    _INTERIOR_WORDS unless one leads into a list name or a time."""
    words = {"and", "or", "then", "with", "from", "in", "on", "of", "into", "to", "for", "by", "as",
             "at", "about", "called", "named", "before", "after", "until", "till", "around",
             *extra_words, *WEEKDAYS, *MONTHS, *(month[:3] for month in MONTHS), "today",
             "tonight", "tomorrow", "yesterday", "next", "this", "coming"}
    if loose:
        words -= _INTERIOR_WORDS
    alternation = "|".join(map(re.escape, sorted(words, key=len, reverse=True)))
    destination = "|" + _DESTINATION if loose else ""
    return re.compile(r"[,;:()!?]|\.(?=\s|$)|\b(?:" + alternation + r")\b" + destination, re.IGNORECASE)


@cache
def _blockers(before_words: tuple[str, ...], after_words: tuple[str, ...]) -> tuple[
        re.Pattern[str] | None, re.Pattern[str] | None]:
    """Patterns for the words just before and just after a known title that rule it out as a candidate."""
    def alternation(words: tuple[str, ...]) -> str:
        return "|".join(re.escape(word) for word in sorted(words, key=len, reverse=True))

    before = (re.compile(rf"\b(?:{alternation(before_words)})\s+(?:(?:the|my|a|an)\s+)?$")
              if before_words else None)
    after = re.compile(rf"\s+(?:{alternation(after_words)})\b") if after_words else None
    return before, after


_TITLE_INTRO = re.compile(r"\b(?:to|for|about|called|named|add|create|make)\b", re.IGNORECASE)
_NO_HINTS = LanguageHints()


def _dedup(values: Iterable[str], strip: bool = True) -> list[str]:
    seen: set[str] = set()
    out = []
    for value in values:
        value = value.strip().rstrip(".,;:?!") if strip else value.strip()
        if value and value not in seen:
            seen.add(value)
            out.append(value)
    return out


def quoted(text: str) -> list[str]:
    """Quoted spans, exactly as written."""
    spans = (next(group for group in m.groups() if group is not None) for m in _QUOTED.finditer(text))
    return _dedup((_ESCAPED_QUOTE.sub(r"\1", span) for span in spans), strip=False)


def phrases(text: str, max_words: int = 4, limit: int = 63,
            known_titles: Iterable[str] = (), hints: LanguageHints = _NO_HINTS) -> list[str]:
    """Runs of up to max_words content words, plus conservative title phrases.

    Content phrases are cut at punctuation and function words; command and stop words never belong
    to them. Title phrases keep stop and action words when they follow "to", "for", "about",
    "called", "named" or an add or rename clause, or when they match a title already in state.
    Quoted spans are candidates of their own, so they are cut out first. Dates ("on saturday",
    "due wendsday", "in 3 days") are cut out next, so a date word is never offered as a title.
    item_nouns and hints are the app's LanguageHints: its item nouns, command words, title boundary
    words and the blockers that rule a known title out. Without hints no app-specific word is known.
    """
    masked_titles = _QUOTED.sub(lambda match: ";" + " " * (len(match.group(0)) - 1), text)
    dated = mask_date_spans(masked_titles, lead_words=(*_DATE_LEADS, *hints.title_boundary_words))
    drop = STOP_WORDS | COMMAND_WORDS | {word.lower() for word in hints.command_words}
    out = []
    for chunk in _BREAKS.split(dated):
        for run in _runs(chunk, drop):
            for n in range(1, max_words + 1):
                out += [" ".join(run[i: i + n]) for i in range(len(run) - n + 1)]
    out = [phrase for phrase in out if not _only_time_words(phrase)]
    titles = _dedup(_title_phrases(text, masked_titles, dated, known_titles, max_words,
                                   _item_filler(hints.item_nouns), drop, hints))
    return _fit(_dedup(out + titles), set(titles), limit)


def _runs(chunk: str, drop: set[str]) -> Iterable[list[str]]:
    """Content words of a chunk, in runs: a symbol or other punctuation between two words ends a run."""
    run: list[str] = []
    end = None
    for match in _WORD.finditer(chunk):
        word = match.group(0)
        if run and chunk[end:match.start()].strip():
            yield run
            run = []
        end = match.end()
        if word.lower() not in drop and (len(word) > 1 or not (word.isascii() and word.isalpha())):
            run.append(word)
    if run:
        yield run


def _fit(found: list[str], titles: set[str], limit: int) -> list[str]:
    """The first limit phrases, but title phrases are never the ones cut: content phrases go first, last first."""
    excess = len(found) - limit
    kept = []
    for phrase in reversed(found):
        if excess > 0 and phrase not in titles:
            excess -= 1
        else:
            kept.append(phrase)
    return kept[::-1][:limit]


def _only_time_words(phrase: str) -> bool:
    return all(snap_date_word(word) in _TIME_WORDS for word in phrase.split())


def _item_filler(item_nouns: Iterable[str]) -> re.Pattern[str] | None:
    nouns = "|".join(re.escape(noun) for noun in item_nouns)
    if not nouns:
        return None
    return re.compile(rf"^\s*(?:(?:a|an|the)\s+)?(?:new\s+)?(?:{nouns})\b\s*", re.IGNORECASE)


def _title_phrases(text: str, masked: str, dated: str, known_titles: Iterable[str], max_words: int,
                   filler: re.Pattern[str] | None, drop: set[str], hints: LanguageHints) -> list[str]:
    """Title candidates. masked is text with quotes blanked, dated is masked with dates blanked too;
    all three have the same length, so a span found in one is sliced from text."""
    found: list[tuple[int, str]] = []
    excluded = _old_title_source_spans(masked)
    for title in known_titles:
        normalized = " ".join(str(title).split())
        if not normalized:
            continue
        pattern = r"(?<![\w])" + r"\s+".join(re.escape(part) for part in normalized.split()) + r"(?![\w])"
        for match in re.finditer(pattern, masked, re.IGNORECASE):
            if _known_title_candidate(masked, match.start(), match.end(), excluded, hints):
                found.append((match.start(), normalized))
    for match in _TITLE_INTRO.finditer(dated):
        for loose in (False, True):
            span = text[match.end(): _title_span_end(dated, match.end(), hints.title_boundary_words, loose)]
            if filler is not None and match.group(0).lower() in {"add", "create", "make"}:
                span = filler.sub("", span, count=1)
            title = _title_from_span(span, max_words, drop)
            if title is not None:
                found.append((match.start(), title))
    found.sort(key=lambda item: item[0])
    seen: set[str] = set()
    out = []
    for _, title in found:
        key = title.lower()
        if key not in seen:
            seen.add(key)
            out.append(title)
    return out


def _old_title_source_spans(masked: str) -> list[tuple[int, int]]:
    """Ranges between "rename" or "change" and their "to": the old title names a task, not a new title."""
    spans = []
    for rename in re.finditer(r"\b(?:rename|change)\b", masked, re.IGNORECASE):
        to = re.search(r"\bto\b", masked[rename.end():], re.IGNORECASE)
        if to is not None:
            spans.append((rename.start(), rename.end() + to.start()))
    return spans


def _known_title_candidate(masked: str, start: int, end: int,
                           excluded: list[tuple[int, int]], hints: LanguageHints) -> bool:
    if _inside(start, end, excluded):
        return False
    before_blocker, after_blocker = _blockers(hints.title_before_blockers, hints.title_after_blockers)
    if before_blocker is not None and before_blocker.search(masked[max(0, start - 24):start].lower()):
        return False
    return after_blocker is None or after_blocker.match(masked[end:end + 24].lower()) is None


def _inside(start: int, end: int, excluded: list[tuple[int, int]]) -> bool:
    return any(start < span_end and end > span_start for span_start, span_end in excluded)


def _title_span_end(masked: str, start: int, boundary_words: tuple[str, ...], loose: bool = False) -> int:
    boundary = _title_boundary(boundary_words, loose).search(masked, start)
    return boundary.start() if boundary is not None else len(masked)


def _title_from_span(span: str, max_words: int, drop: set[str]) -> str | None:
    """A span of words worth offering as a title, or None if it is too short, long or generic.

    Keeps spans of two to max_words words that mix at least one stop or action word with a real
    content word, so ordinary content phrases are not duplicated and request filler is left out.
    """
    tokens = [match.group(0) for match in _WORD.finditer(span)]
    if not 2 <= len(tokens) <= max_words:
        return None
    lower = [token.lower() for token in tokens]
    if not any(token in drop for token in lower):
        return None
    if not any(token not in drop and token not in _TIME_WORDS for token in lower):
        return None
    return " ".join(tokens)


def spans(text: str, value: str) -> list[tuple[int, int]]:
    """Where the request writes a value, as (start, end) pairs, case ignored."""
    if not value.strip():
        return []
    pattern = r"(?<![\w])" + re.escape(value) + r"(?![\w])"
    return [(m.start(), m.end()) for m in re.finditer(pattern, text, re.IGNORECASE)]


def mask_quoted(text: str, fill: str = "x") -> str:
    """The text with every quoted span replaced by fill characters of the same length."""
    return _QUOTED.sub(lambda match: fill * len(match.group(0)), text)


def has_phrase(request: str, value: str, hints: LanguageHints = _NO_HINTS) -> bool:
    """Whether the request writes value: as a candidate phrase or quote, or unquoted as written."""
    normalized = " ".join(value.lower().split())
    if not normalized:
        return False
    candidates = {" ".join(item.lower().split()) for item in (*quoted(request), *phrases(request, hints=hints))}
    if normalized in candidates:
        return True
    # A title with command or stop words can still be written unquoted as one phrase.
    unquoted = " ".join(mask_quoted(request, " ").lower().split())
    pattern = r"(?<![\w])" + re.escape(normalized) + r"(?![\w])"
    return re.search(pattern, unquoted) is not None


def content_words(text: str, command_words: Iterable[str] = ()) -> set[str]:
    """The words of text that are neither command words nor the app's own command words."""
    drop = COMMAND_WORDS | set(command_words)
    return {word for word in words(text) if word not in drop}
