import pytest

from musdk.apps.todo.hints import HINTS
from musdk.contract.schema import LanguageHints
from musdk.runtime.candidates import content_words, phrases, quoted, spans


def test_quoted_keeps_the_span_as_written_and_ignores_apostrophes():
    assert quoted("I'm adding 'Call the bank!' and \"pay rent\"") == ["Call the bank!", "pay rent"]


def test_phrases_drop_command_words_and_cut_at_function_words():
    found = phrases("please add buy oat milk to my list")
    assert "buy oat milk" in found
    assert not any(word in phrase.split() for phrase in found for word in ("add", "please", "my"))
    assert "milk list" not in found  # "to" cuts the phrase


def test_phrases_leave_quoted_spans_to_quoted():
    assert all("bank" not in p for p in phrases("rename it to 'call the bank'"))


def test_phrases_are_unique_and_in_order():
    found = phrases("milk, milk and bread")
    assert found == ["milk", "bread"]


@pytest.mark.parametrize(("request_text", "title"), [
    ("add call the bank for tomorrow", "call the bank"),
    ("add book a haircut on friday", "book a haircut"),
    ("add call the plumber", "call the plumber"),
    ("create a task called call the plumber", "call the plumber"),
    ("rename call the dentist to call the plumber", "call the plumber"),
    ("remind me to call the bank tomorrow", "call the bank"),
])
def test_title_phrases_keep_stop_and_action_words_in_natural_requests(request_text, title):
    assert title in phrases(request_text, hints=HINTS)


def test_title_phrases_match_known_state_titles_but_not_a_rename_source():
    known = ["call the dentist", "book a haircut"]
    assert "call the dentist" in phrases("call the dentist", known_titles=known, hints=HINTS)
    assert "call the dentist" in phrases("add call the dentist", known_titles=known, hints=HINTS)
    found = phrases("rename call the dentist to call the plumber", known_titles=known, hints=HINTS)
    assert "call the plumber" in found
    assert "call the dentist" not in found


def test_title_phrases_keep_stress_quoted_titles_with_quoted_and_stay_deduplicated():
    requests = [
        ("add 'call the bank' for tomorrow", "call the bank"),
        ("add 'book a haircut' on friday", "book a haircut"),
        ("rename call the dentist to 'call the bank'", "call the bank"),
        ("add 'do the dishes' and add 'book the room'", "do the dishes"),
    ]
    for request_text, title in requests:
        found = phrases(request_text, hints=HINTS)
        assert len(found) == len(set(found))
        assert title in quoted(request_text)
        assert title not in found


def test_title_phrases_leave_generic_filler_and_dates_out():
    found = phrases("add a task due tomorrow", hints=HINTS)
    assert "a task" not in found
    assert "my list" not in phrases("add buy stamps to my list", hints=HINTS)
    assert all(len(phrase.split()) <= 4 for phrase in phrases("add call the plumber and book the room", hints=HINTS))


def test_bare_hints_keep_todo_words_and_cut_no_title_at_due():
    bare = LanguageHints()
    assert content_words("complete the task done todo") == {"complete", "task", "done", "todo"}
    assert "pay rent" in phrases("add pay rent due friday", hints=HINTS)
    assert "pay rent due" in phrases("add pay rent due friday", hints=bare)
    assert content_words("complete the task", HINTS.command_words) == set()


def test_known_title_blockers_come_from_the_hints():
    known = ["call the dentist"]
    assert "call the dentist" not in phrases("tick call the dentist", known_titles=known, hints=HINTS)
    assert "call the dentist" in phrases("tick call the dentist", known_titles=known, hints=LanguageHints())
    assert "call the dentist" not in phrases("call the dentist is done", known_titles=known, hints=HINTS)


def test_spans_find_whole_words_only_case_ignored():
    assert spans("Buy milk, then buymilk, then MILK", "milk") == [(4, 8), (29, 33)]
    assert spans("anything", "  ") == []
