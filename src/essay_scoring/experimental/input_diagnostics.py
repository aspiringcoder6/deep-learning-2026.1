"""Train-only abnormal-input signals. Deliberately no rejection thresholds."""
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from essay_scoring.models.han import WORD, SENTENCE_BREAK


class InputDiagnostics:
    def fit(self,texts):
        self.vectorizer=TfidfVectorizer(ngram_range=(1,2),max_features=10_000)
        matrix=self.vectorizer.fit_transform(texts)
        self.centroid=normalize(np.asarray(matrix.mean(axis=0)))
        self.vocabulary=set(w for t in texts for w in WORD.findall(t.casefold()))
        return self

    def measure(self,texts):
        similarities=np.asarray(self.vectorizer.transform(texts)@self.centroid.T).reshape(-1)
        rows=[]
        for text,similarity in zip(texts,similarities):
            words=WORD.findall(text.casefold())
            ngrams=list(zip(words,words[1:],words[2:],words[3:]))
            sentences=[s.strip().casefold() for s in SENTENCE_BREAK.split(text) if s.strip()]
            rows.append({'token_count':len(words),'train_vocabulary_oov_fraction':sum(w not in self.vocabulary for w in words)/max(1,len(words)),
                         'repeated_4gram_fraction':1-len(set(ngrams))/len(ngrams) if ngrams else 0.,
                         'max_exact_sentence_share':max(Counter(sentences).values())/len(sentences) if sentences else 0.,
                         'train_topic_centroid_cosine':float(similarity)})
        return rows
