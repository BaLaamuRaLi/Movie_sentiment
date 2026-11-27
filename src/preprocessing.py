import re
from sklearn.base import BaseEstimator, TransformerMixin


class TextCleaner(BaseEstimator, TransformerMixin):
    """Custom scikit-learn transformer with negation-aware cleaning."""

    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [self._clean_text(text) for text in X]

    @staticmethod
    def _clean_text(text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            return ""
        # 1. Remove HTML tags like <br />
        text = re.sub(r"<[^>]+>", " ", text)
        # 2. Expand common negative contractions (wasn't -> was not, didn't -> did not)
        text = re.sub(r"n['’]t\b", " not", text.lower())
        # 3. Keep letters and spaces only
        text = re.sub(r"[^a-z\s]", " ", text)
        # 4. Tag the word immediately following a negation cue (e.g., "not bad" -> "not bad_neg")
        text = re.sub(r"\b(not|no|never)\s+([a-z]+)\b", r"\1 \2_neg", text)
        # 5. Collapse multiple spaces
        text = re.sub(r"\s+", " ", text).strip()
        return text
