"""Versioned encoding view and train-only Ridge feature pipelines."""
import re
from collections import Counter

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

ENCODING_VERSION = 'mixed-utf8-cp1252-punctuation-v1'
# Only observed, unambiguous punctuation artifacts. Unknown C1 values remain intact.
PUNCTUATION = {0x85: '…', 0x91: '‘', 0x92: '’', 0x93: '“', 0x94: '”', 0x96: '–'}
# Exact valid UTF-8 byte sequences observed in the TSV; no speculative replacement.
UTF8_SEQUENCES = {bytes.fromhex(h).decode('latin1'): bytes.fromhex(h).decode('utf8')
                  for h in ('e28098', 'e28099', 'e2809c', 'e2809d', 'e280a6', 'c3bc')}


def repair_text(text):
    """Repair a Latin-1 view; preserve unidentified bytes/characters verbatim."""
    for source, target in UTF8_SEQUENCES.items():
        text = text.replace(source, target)
    return ''.join(PUNCTUATION.get(ord(char), char) for char in text)


def encoding_changes(text):
    """Counts by mapping, plus remaining unidentified control characters."""
    changes = Counter()
    for source, target in UTF8_SEQUENCES.items():
        n = text.count(source)
        if n:
            changes[f'utf8:{source.encode("latin1").hex()}->{ord(target):04x}'] += n
            text = text.replace(source, target)
    for source, target in PUNCTUATION.items():
        n = text.count(chr(source))
        if n:
            changes[f'cp1252:{source:02x}->{ord(target):04x}'] += n
    fixed = repair_text(text)
    return dict(changes), {f'{ord(c):02x}': n for c,n in Counter(fixed).items() if 0x80 <= ord(c) <= 0x9f}


class EncodingView(BaseEstimator, TransformerMixin):
    def __init__(self, version='original'):
        self.version = version

    def fit(self, X, y=None):
        if self.version not in ('original', ENCODING_VERSION):
            raise ValueError('Unsupported encoding policy')
        return self

    def transform(self, X):
        return [repair_text(t) for t in X] if self.version == ENCODING_VERSION else list(X)


class WordCount(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray([[len(text.split())] for text in X], dtype=float)


def ridge_pipeline(*, alpha=1.0, encoding='original', chars=False, length=False, length_only=False):
    branches = []
    if not length_only:
        branches.append(('word', TfidfVectorizer(ngram_range=(1,2), max_features=30_000)))
    if chars:
        branches.append(('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), max_features=30_000)))
    if length or length_only:
        # Raw count for the exact existing word-count baseline; scaler only for the combination.
        branches.append(('length', Pipeline([('count',WordCount()),('scale',StandardScaler())]) if length else WordCount()))
    return Pipeline([('encoding',EncodingView(encoding)),('features',FeatureUnion(branches)),('ridge',Ridge(alpha=alpha,solver='lsqr'))])
