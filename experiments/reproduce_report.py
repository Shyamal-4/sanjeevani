"""Re-run the method described in the report: six classifiers with majority voting.

This is a reconstruction written from the report, not the original 2024 code.
Hyperparameters are not given in the report, so scikit-learn defaults are used.
It runs on the cleaned SymptomsDisease.csv, not the original data file.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import spacy
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

CSV_PATH = Path(__file__).resolve().parent.parent / "SymptomsDisease.csv"
SEED = 42


def models(dense: bool) -> dict:
    # MultinomialNB needs non-negative input; word vectors contain negative values.
    mnb = make_pipeline(MinMaxScaler(), MultinomialNB()) if dense else MultinomialNB()
    return {
        "MNB": mnb,
        "LR": LogisticRegression(max_iter=5000),
        "RF": RandomForestClassifier(random_state=SEED),
        "KNN": KNeighborsClassifier(),
        "MLP": MLPClassifier(max_iter=1000, random_state=SEED),
        "SVM": SVC(),
    }


def majority(votes) -> int:
    """Most voted label; a tie goes to the label voted first (MNB, LR, ... order)."""
    return Counter(votes).most_common(1)[0][0]


def evaluate(name: str, texts, y, features) -> None:
    preds = {m: np.zeros_like(y) for m in list(models(True)) + ["Voting"]}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for train, test in folds.split(texts, y):
        x_train, x_test, dense = features(texts[train], texts[test])
        for label, model in models(dense).items():
            preds[label][test] = model.fit(x_train, y[train]).predict(x_test)
        for i in test:
            preds["Voting"][i] = majority([preds[m][i] for m in preds if m != "Voting"])
    print(f"\n{name} (5-fold CV, {len(y)} rows, {len(set(y))} classes)")
    print(f"{'model':8}{'accuracy':>10}{'precision':>11}{'weighted':>10}")
    for label, p in preds.items():
        prec = precision_score(y, p, average="macro", zero_division=0)
        weighted = precision_score(y, p, average="weighted", zero_division=0)
        print(f"{label:8}{accuracy_score(y, p):10.4f}{prec:11.4f}{weighted:10.4f}")


def main() -> None:
    with CSV_PATH.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    texts = np.array([r["Text"] for r in rows], dtype=object)
    y = np.unique([r["Disease name"] for r in rows], return_inverse=True)[1]

    nlp = spacy.load("en_core_web_lg")

    def embed(batch):
        out = []
        for doc in nlp.pipe(batch):
            kept = [t.vector for t in doc if not (t.is_stop or t.is_punct) and t.has_vector]
            out.append(np.mean(kept, axis=0) if kept else np.zeros(nlp.vocab.vectors_length))
        return np.array(out)

    def spacy_features(train, test):
        return embed(train), embed(test), True

    def tfidf_features(train, test):
        v = TfidfVectorizer(stop_words="english")
        return v.fit_transform(train), v.transform(test), False

    evaluate("spaCy averaged word vectors (as in the report)", texts, y, spacy_features)
    evaluate("TF-IDF", texts, y, tfidf_features)


if __name__ == "__main__":
    main()
