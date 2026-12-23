"""The model: words to TF-IDF to SVD to k-means, plus keywords per group."""
import math
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

from textproc import PLACEHOLDERS, TextProcessor, join_fields

SEED = 42
MIN_WORDS = 3
LONG_BODY = 100
GROUP_CHOICES = range(4, 13)


def with_pairs(words):
    """The words of a post plus its pairs of neighbouring words."""
    pairs = [f'{a} {b}' for a, b in zip(words, words[1:])
             if a not in PLACEHOLDERS and b not in PLACEHOLDERS]
    return words + pairs


def training_posts(posts):
    """Leave out reposts and weekly threads with the same text every time."""
    seen, kept = set(), []
    for post in posts:
        title = post['title'].strip().lower()
        body = post['body'].strip().lower()
        keys = {(title, body, post['ocr_text'])}
        if len(body) >= LONG_BODY:
            keys.add(body)
        if not keys & seen:
            kept.append(post)
        seen |= keys
    return kept


class PostGrouper:
    """Trains on posts and puts new ones into the groups it found."""

    def __init__(self, dims=100, min_df=3):
        self.dims = dims
        self.min_df = min_df
        self.text = TextProcessor()
        self.tfidf = self.svd = self.kmeans = None
        self.keywords = {}

    def words(self, post):
        """Words of one post; title, body and image text all count."""
        return self.text.tokenize(join_fields(
            post['title'], post['body'], post.get('ocr_text', '')))

    def fit_vectors(self, docs):
        """Learn the word weights and return one unit vector per post."""
        self.tfidf = TfidfVectorizer(
            analyzer=with_pairs, min_df=self.min_df, max_df=0.5,
            max_features=50000, sublinear_tf=True)
        weights = self.tfidf.fit_transform(docs)
        dims = min(self.dims, min(weights.shape) - 1)
        self.svd = TruncatedSVD(dims, n_iter=5, random_state=SEED)
        self.kmeans, self.keywords = None, {}
        return normalize(self.svd.fit_transform(weights))

    def vectors(self, docs):
        """Unit vectors for posts the model has not seen."""
        return normalize(self.svd.transform(self.tfidf.transform(docs)))

    def fit_groups(self, vectors, docs, k):
        """Group the vectors and describe each group."""
        self.kmeans = KMeans(k, n_init=10, random_state=SEED)
        labels = self.kmeans.fit_predict(vectors)
        self.keywords = telling_words(docs, labels)
        return labels

    def assign(self, docs):
        """Group of each new post; None when it has no known word.

        Links and mentions don't count here, since they say nothing about the
        topic.
        """
        if self.kmeans is None:
            raise RuntimeError('No groups yet. Run --train first.')
        if not docs:
            return []
        labels = self.kmeans.predict(self.vectors(docs))
        known = set(self.tfidf.vocabulary_) - PLACEHOLDERS
        return [int(group) if known.intersection(doc) else None
                for group, doc in zip(labels, docs)]

    def save(self, folder):
        """Keep the model on this computer. Never load one from elsewhere."""
        Path(folder).mkdir(parents=True, exist_ok=True)
        joblib.dump(self, Path(folder) / 'grouper.joblib')

    @staticmethod
    def load(folder):
        """Read back a model that ``save`` wrote."""
        path = Path(folder) / 'grouper.joblib'
        if not path.exists():
            raise RuntimeError('No model yet. Run --train first.')
        return joblib.load(path)


def telling_words(docs, labels, top=15):
    """Words that set each group apart from the others.

    Counts the posts that hold a word, not every mention. A word scores high
    when it is in many posts of the group and in a larger share of them than
    elsewhere, so words that are common everywhere drop out.
    """
    labels = np.asarray(labels)
    seen = [set(doc) - PLACEHOLDERS for doc in docs]
    total = Counter(word for words in seen for word in words)
    out = {}
    for group in sorted(set(labels.tolist())):
        inside = [w for w, g in zip(seen, labels) if g == group]
        counts = Counter(word for words in inside for word in words)
        size, rest = len(inside), max(len(docs) - len(inside), 1)

        def score(word):
            share = (counts[word] + 0.5) / (size + 1)
            other = (total[word] - counts[word] + 0.5) / (rest + 1)
            return counts[word] * math.log(share / other)
        out[group] = sorted(counts, key=lambda w: (-score(w), w))[:top]
    return out


def stability(vectors, labels, k, repeats=6, share=0.8):
    """How much the groups stay the same when a fifth of the posts is left out.

    Regroups random 80% samples, places all posts in the result, and averages
    the adjusted Rand index against the groups from all posts. 1 means the
    same groups every time, 0 means no better than chance.
    """
    scores = []
    for repeat in range(repeats):
        rng = np.random.default_rng(repeat)
        pick = rng.permutation(len(vectors))[:max(int(share * len(vectors)),
                                                  k)]
        model = KMeans(k, n_init=3, random_state=repeat).fit(vectors[pick])
        scores.append(adjusted_rand_score(labels, model.predict(vectors)))
    return float(np.mean(scores))


def compare_group_counts(vectors, choices=GROUP_CHOICES):
    """Score each number of groups by stability and silhouette."""
    rows = []
    for k in choices:
        if k >= len(vectors):
            break
        labels = KMeans(k, n_init=10, random_state=SEED).fit_predict(vectors)
        rows.append({
            'k': k,
            'stability': round(stability(vectors, labels, k), 4),
            'silhouette': round(float(silhouette_score(
                vectors, labels, metric='cosine')), 4),
            'largest_group': round(float(
                np.bincount(labels).max() / len(labels)), 4)})
    return rows


def most_stable(rows):
    """The number of groups with the highest stability; ties go to fewer."""
    return max(rows, key=lambda row: (row['stability'], -row['k']))['k']
