import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import normalize


class MedicalTextFeatures(TransformerMixin, BaseEstimator):
    """Fit vocabulary on training only; retain sentence order and pair interactions."""

    def __init__(self, fields=("query",), ngram_max=3, max_features=80000, interactions=True):
        self.fields = fields
        self.ngram_max = ngram_max
        self.max_features = max_features
        self.interactions = interactions

    def fit(self, records, y=None):
        self.vectorizer_ = TfidfVectorizer(
            analyzer="char", ngram_range=(1, self.ngram_max), min_df=1,
            sublinear_tf=True, max_features=self.max_features, dtype=np.float64,
        )
        self.vectorizer_.fit([normalize(row[f]) for row in records for f in self.fields])
        return self

    def transform(self, records):
        parts = [self.vectorizer_.transform([normalize(r[f]) for r in records]) for f in self.fields]
        if len(parts) == 1 or not self.interactions:
            return sparse.hstack(parts, format="csr")
        left, right = parts
        stats = []
        for row in records:
            a, b = (normalize(row[f]) for f in self.fields)
            ca, cb = set(a), set(b)
            inter = len(ca & cb)
            stats.append([
                inter / max(len(ca | cb), 1),
                inter / max(len(ca), 1), inter / max(len(cb), 1),
                min(len(a), len(b)) / max(len(a), len(b), 1),
                float(a == b), float(a in b), float(b in a),
            ])
        # |u-v| and u*v supply signals that a concatenation-only linear model lacks.
        # Left/right and directional coverages are kept because QQR is asymmetric.
        return sparse.hstack([left, right, abs(left - right), left.multiply(right),
                              sparse.csr_matrix(np.asarray(stats))], format="csr")
