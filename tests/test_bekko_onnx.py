import json
from pathlib import Path

import pytest

pytest.importorskip("onnxruntime")

from musdk.backends.bekko_onnx import NO, YES, BekkoOnnx, render, split_budget

MODEL_DIR = Path(__file__).parents[1] / "models" / "bekko-v0-17m"


@pytest.mark.parametrize(("lengths", "expected"), [
    ((3, 4, 100), (3, 4)),      # both fit
    ((80, 80, 100), (50, 50)),  # both cut to half
    ((10, 200, 100), (10, 90)),  # the instruction leaves its unused room to the state
    ((80, 80, 101), (51, 50)),  # odd budget favours the instruction
])
def test_split_budget(lengths, expected):
    assert split_budget(*lengths) == expected


def test_render_noul_matches_bekko_training_format():
    state_text, candidates = render({"subject": "Sale"}, ["no", "yes"], "noul")
    assert json.loads(state_text) == {"noul": {"yes": YES, "no": NO}, "state": {"subject": "Sale"}}
    assert " " not in state_text.replace(YES, "").replace(NO, "")  # compact JSON, as in the fixtures
    assert candidates == [f"Candidate: false: {NO}", f"Candidate: true: {YES}"]


def test_render_choice_numbers_candidates_from_zero():
    _, candidates = render({"request": "x"}, ["add", "delete"], "choice")
    assert candidates == ["Candidate: 0: add", "Candidate: 1: delete"]


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="download the 17M ONNX model into models/ first")
def test_17m_model_picks_the_obvious_topic():
    model = BekkoOnnx(MODEL_DIR)
    decision = model.choice({"article": "The tennis player won the final in three sets on Sunday."},
                            "Which topic best describes the news article?",
                            ["Sports news.", "Business and economic news.", "Science and technology news."])
    assert decision.choice == "Sports news." and decision.confidence > 0.5
