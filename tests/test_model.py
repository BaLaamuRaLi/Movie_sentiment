import joblib
import pytest


@pytest.fixture(scope="module")
def pipeline():
    """Load the saved sentiment pipeline once for all tests."""
    return joblib.load("models/sentiment_pipeline.pkl")


def test_empty_and_whitespace_reviews(pipeline):
    """Ensure empty or whitespace-only reviews do not crash the pipeline."""
    empty_inputs = ["", "   ", "\n\t  "]
    preds = pipeline.predict(empty_inputs)
    probas = pipeline.predict_proba(empty_inputs)

    assert len(preds) == len(empty_inputs)
    assert probas.shape == (len(empty_inputs), 2)
    # Every probability row should sum to 1.0
    for row in probas:
        assert pytest.approx(sum(row), rel=1e-5) == 1.0


def test_short_reviews(pipeline):
    """Ensure single-word and very short reviews return expected sentiment."""
    short_positive = ["Masterpiece", "Brilliant movie"]
    short_negative = ["Terrible", "Boring waste"]

    pos_preds = pipeline.predict(short_positive)
    neg_preds = pipeline.predict(short_negative)

    assert all(p == 1 for p in pos_preds), f"Expected positive (1), got {pos_preds}"
    assert all(p == 0 for p in neg_preds), f"Expected negative (0), got {neg_preds}"


def test_negation_reviews(pipeline):
    """Ensure bigrams capture negation flips like 'not good' and 'not bad'."""
    negated_negative = [
        "This movie was not good at all.",
        "I did not enjoy this boring film.",
    ]
    negated_positive = [
        "Honestly, this movie was not bad at all!",
        "Not boring, actually very entertaining.",
    ]

    neg_preds = pipeline.predict(negated_negative)
    pos_preds = pipeline.predict(negated_positive)

    assert all(p == 0 for p in neg_preds), f"Failed negative negation: {neg_preds}"
    assert all(p == 1 for p in pos_preds), f"Failed positive negation: {pos_preds}"
