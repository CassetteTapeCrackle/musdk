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


@pytest.mark.parametrize(("request_text", "value"), [
    ("change amount to 51.20", "51.20"),
    ("pay $51.20 for rent", "$51.20"),
    ("add 3 coffees for 12", "3"),
    ("add 3 coffees for 12", "12"),
    ("add 3 coffees for 12", "3 coffees"),
    ("price 1,200 euros", "1,200"),
    ("meet at 3pm", "3pm"),
])
def test_numbers_decimals_and_amounts_are_candidates(request_text, value):
    assert value in phrases(request_text)


def test_a_number_inside_a_phrase_is_kept():
    found = phrases("buy an iPhone 15 pro")
    assert "iPhone 15 pro" in found
    assert "iPhone pro" not in found


@pytest.mark.parametrize(("request_text", "value"), [
    ('add "Bob\'s birthday party"', "Bob's birthday party"),
    ('rename it to "Don\'t panic: a guide"', "Don't panic: a guide"),
    ("add 'Don't panic' now", "Don't panic"),
    ("add ‘Bob’s party’ now", "Bob’s party"),
    ('add "say \\"hi\\" twice"', 'say "hi" twice'),
    ("add 'it\\'s fine'", "it's fine"),
    ("add `x`", "x"),
    ("add “curly quotes”", "curly quotes"),
])
def test_quoted_reads_apostrophes_and_escaped_quotes_inside_a_span(request_text, value):
    assert quoted(request_text) == [value]


def test_quoted_ignores_contractions_and_plural_possessives():
    assert quoted("I'm sure the dogs' toys and cats' beds are fine") == []


def test_phrases_cut_a_quoted_span_with_an_apostrophe_out_of_the_content_phrases():
    found = phrases('rename it to "Bob\'s birthday party" and buy milk')
    assert "birthday" not in " ".join(found)
    assert "milk" in found


@pytest.mark.parametrize(("request_text", "expected"), [
    ("café au lait", ["café", "au lait", "café au lait"]),
    ("Zoë's résumé", ["Zoë's", "résumé", "Zoë's résumé"]),
    ("«réunion équipe»", ["réunion équipe"]),
    ("买牛奶", ["买牛奶"]),
])
def test_non_ascii_words_stay_whole(request_text, expected):
    found = phrases(request_text)
    assert all(value in found for value in expected)
    assert not {"caf", "Zo", "sum"} & set(found)


def test_phrases_do_not_join_words_across_symbols_or_punctuation():
    found = phrases("buy eggs & bread, milk / butter - jam")
    assert {"eggs", "bread", "milk", "butter", "jam"} <= set(found)
    assert not any(phrase in found for phrase in ("eggs bread", "bread milk", "milk butter", "butter jam"))


def test_phrases_fit_the_63_options_a_question_takes_and_keep_title_phrases():
    request = "add call the bank for tomorrow, then " + " ".join(f"item{i}" for i in range(40))
    found = phrases(request, hints=HINTS)
    assert len(found) == 63
    assert "call the bank" in found
    assert len(phrases(" ".join(f"w{i}" for i in range(100)))) == 63

@pytest.mark.parametrize("request_text", [
    "add task walk the dog on saturday and add task date with janet on wednesday",
    "add task walk the dog on saturady and add task date with janet on wendsday",
])
def test_dates_are_cut_out_before_titles_and_interior_prepositions_stay(request_text):
    found = phrases(request_text, hints=HINTS)
    assert "walk the dog" in found and "date with janet" in found
    assert not any(word in phrase.split() for phrase in found
                   for word in ("saturday", "wednesday", "saturady", "wendsday", "on"))


def test_interior_prepositions_still_end_a_title_before_a_list_or_a_time():
    assert "call the bank" in phrases("add call the bank for tomorrow", hints=HINTS)
    found = phrases("please add buy oat milk to my list", hints=HINTS)
    assert "buy oat milk" in found and not any("list" in phrase for phrase in found)
    assert "pick up kids" in phrases("add pick up kids at noon", hints=HINTS)
    assert all("in 3" not in phrase and "days" not in phrase
               for phrase in phrases("add call mom in 3 days", hints=HINTS))


def test_destination_item_nouns_come_from_hints():
    with_hints = phrases("add buy oat milk to my tasks", hints=HINTS)
    assert "buy oat milk" in with_hints and not any("tasks" in phrase for phrase in with_hints)
    assert "report on tasks" in phrases("add report on tasks", hints=LanguageHints())
