from sklearn.feature_extraction.text import HashingVectorizer
from chromadb.api.types import EmbeddingFunction


class HashEmbedding(EmbeddingFunction):
    """A lightweight text-to-numbers converter that needs no model download."""

    def __init__(self):
        self._vectorizer = HashingVectorizer(
            n_features=4096,
            ngram_range=(1, 2),
            stop_words="english",
            norm="l2",
            alternate_sign=False,
        )

    @staticmethod
    def name():
        return "athena_hash"

    def __call__(self, input):
        return self._vectorizer.transform(list(input)).toarray().tolist()
