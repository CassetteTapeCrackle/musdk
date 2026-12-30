from datetime import date

import pytest

from musdk.runtime.dates import ambiguity_groups, date_candidates

MONDAY = date(2026, 12, 21)


def dates(text, today=MONDAY):
    return [d for _, d in date_candidates(text, today)]


@pytest.mark.parametrize(("text", "expected"), [
    ("do it today", [MONDAY]),
    ("tomorrow please", [date(2026, 12, 22)]),
    ("the day after tomorrow", [date(2026, 12, 23)]),
    ("by friday", [date(2026, 12, 25)]),
    ("on monday", [date(2026, 12, 28)]),  # a weekday is never today
    ("next friday", [date(2026, 12, 25), date(2027, 1, 1)]),  # both readings
    ("in 3 days", [date(2026, 12, 24)]),
    ("in two weeks", [date(2027, 1, 4)]),
    ("on 2027-02-14", [date(2027, 2, 14)]),
    ("on 14 february", [date(2027, 2, 14)]),  # no year: the next one to come
    ("on December 31st", [date(2026, 12, 31)]),
    ("dec 25, 2027", [date(2027, 12, 25)]),
    ("on 03/04", [date(2027, 4, 3), date(2027, 3, 4)]),  # day first, then month first
    ("on 25/12", [date(2026, 12, 25)]),  # 12/25 is no date the other way
])
def test_reads_dates(text, expected):
    assert dates(text) == expected


def test_no_date_gives_no_candidate():
    assert dates("buy milk and call mum") == []


def test_invalid_dates_are_dropped():
    assert dates("on 2026-02-30 or 31 february") == []


def test_dates_in_order_of_appearance_once_each_with_a_readable_label():
    options = date_candidates("friday, or tomorrow, or 25 december", MONDAY)
    assert [d for _, d in options] == [date(2026, 12, 25), date(2026, 12, 22)]
    assert options[0][0] == "friday (Friday 2026-12-25)"


def test_ambiguous_slash_date_labels_name_day_and_month_first_readings():
    options = date_candidates("on 03/04", MONDAY)
    assert [label for label, _ in options] == [
        "03/04 (day first: Saturday 2027-04-03)",
        "03/04 (month first: Thursday 2027-03-04)",
    ]


def test_ambiguous_next_weekday_labels_name_both_readings():
    options = date_candidates("next friday", MONDAY)
    assert [label for label, _ in options] == [
        "next friday (coming: Friday 2026-12-25)",
        "next friday (one week later: Friday 2027-01-01)",
    ]


def test_unambiguous_slash_date_label_has_no_ambiguous_reading_note():
    assert date_candidates("on 25/12", MONDAY) == [("25/12 (Friday 2026-12-25)", date(2026, 12, 25))]


@pytest.mark.parametrize("text", [
    "review 12 decisions", "3 marbles", "read novel 5", "call Janet 4 times", "5 mayors", "the 4th of marching",
    "septic 9", "10 augustine",
])
def test_words_that_only_start_like_a_month_are_no_dates(text):
    assert dates(text) == []


@pytest.mark.parametrize(("text", "expected"), [
    ("5 jan", [date(2027, 1, 5)]),
    ("5 jan.", [date(2027, 1, 5)]),
    ("5 sept", [date(2027, 9, 5)]),
    ("5 sep 2027", [date(2027, 9, 5)]),
    ("dec 25", [date(2026, 12, 25)]),
    ("march 3rd", [date(2027, 3, 3)]),
    ("12 December", [date(2027, 12, 12)]),
])
def test_exact_month_names_and_abbreviations_still_read(text, expected):
    assert dates(text) == expected


@pytest.mark.parametrize(("text", "expected"), [
    ("2027/01/02", [date(2027, 1, 2)]),
    ("2027/1/2", [date(2027, 1, 2)]),
    ("due 2027-01-02", [date(2027, 1, 2)]),
])
def test_year_first_dates_keep_the_year(text, expected):
    assert dates(text) == expected


def test_a_year_first_date_is_not_also_read_as_day_month():
    assert dates("2026/12/25") == [date(2026, 12, 25)]
    assert dates("25/12/2026") == [date(2026, 12, 25)]


@pytest.mark.parametrize(("text", "expected"), [
    ("last friday", [date(2026, 12, 18)]),
    ("last monday", [date(2026, 12, 14)]),  # never today
    ("last sunday", [date(2026, 12, 20)]),
    ("last friday or friday", [date(2026, 12, 18), date(2026, 12, 25)]),
])
def test_last_weekday_is_the_previous_one(text, expected):
    assert dates(text) == expected


def test_ambiguity_group_survives_another_phrase_naming_one_reading():
    for text in ("on 03/04 or 2027-04-03", "2027-04-03 or 03/04", "tomorrow, 2027-03-04 and 03/04"):
        options = date_candidates(text, MONDAY)
        groups = ambiguity_groups(options)
        assert len(groups) == 1 and len(groups[0]) == 2, text


def test_a_repeated_ambiguous_phrase_is_offered_once():
    assert len(date_candidates("03/04 and again 03/04", MONDAY)) == 2


def test_next_friday_keeps_both_readings_after_a_plain_friday():
    options = date_candidates("friday or next friday", MONDAY)
    assert [d for _, d in options] == [date(2026, 12, 25), date(2027, 1, 1)]
    assert ambiguity_groups(options) == [[0, 1]]
