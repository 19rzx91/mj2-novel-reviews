"""模型部分：随机森林（类别 / 爆款）+ KMeans 文本聚类。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from analysis import CATEGORY_ORDER


def text_matrix(texts, min_df: int = 3, max_features: int = 4000):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), min_df=min_df, max_features=max_features)
    X = vec.fit_transform(texts)
    return X, vec


def train_category_model(df: pd.DataFrame, top_classes: int = 10, seed: int = 42) -> dict:
    sub = df[df["primary_category"].isin(CATEGORY_ORDER)].copy()
    X, vec = text_matrix(sub["review_text"])
    y = sub["primary_category"].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    clf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
        n_jobs=-1, random_state=seed,
    )
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)

    labels = pd.Series(y).value_counts().head(top_classes).index.tolist()
    labels = [c for c in CATEGORY_ORDER if c in labels]
    cm = confusion_matrix(y_te, pred, labels=labels, normalize="true") * 100
    report = classification_report(y_te, pred, output_dict=True, zero_division=0)
    per_class = (
        pd.DataFrame(report).T.loc[[c for c in labels if c in report]]
        .assign(support=lambda d: d["support"].astype(int))
    )

    names = vec.get_feature_names_out()
    imp = pd.Series(clf.feature_importances_, index=names).sort_values(ascending=False)

    return {
        "n_train": int(X_tr.shape[0]),
        "n_test": int(X_te.shape[0]),
        "classes": int(len(set(y))),
        "accuracy": accuracy_score(y_te, pred),
        "macro_f1": f1_score(y_te, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_te, pred, average="weighted", zero_division=0),
        "confusion": pd.DataFrame(cm, index=labels, columns=labels),
        "per_class": per_class,
        "importance": imp.head(18),
        "labels": labels,
    }


def train_like_model(df: pd.DataFrame, seed: int = 42) -> dict:
    sub = df.copy()
    threshold = float(sub["likes"].median())
    y = (sub["likes"] > threshold).astype(int).to_numpy()

    X_text, vec = text_matrix(sub["review_text"])
    meta = pd.get_dummies(sub["platform"], prefix="pf").astype(float).to_numpy()
    extra = np.column_stack([
        sub["text_len"].to_numpy() / 500.0,
        sub["category_count"].to_numpy() / 3.0,
        (sub["review_date"].dt.year.fillna(2020).to_numpy() - 2020) / 6.0,
    ])
    X = sparse.hstack([X_text, sparse.csr_matrix(meta), sparse.csr_matrix(extra)]).tocsr()
    names = list(vec.get_feature_names_out()) + list(pd.get_dummies(sub["platform"], prefix="pf").columns) + [
        "正文长度/500", "类别数/3", "年份(2020→2026)",
    ]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    clf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
        n_jobs=-1, random_state=seed,
    )
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)

    imp = pd.Series(clf.feature_importances_, index=names).sort_values(ascending=False).head(18)
    return {
        "threshold": threshold,
        "n": int(len(sub)),
        "pos_rate": float(y.mean()),
        "accuracy": accuracy_score(y_te, pred),
        "auc": roc_auc_score(y_te, proba),
        "importance": imp,
    }


def _word_matrix(texts, min_df: int = 3, max_features: int = 3000):
    from analysis import tokens

    vec = TfidfVectorizer(analyzer=tokens, token_pattern=None, min_df=min_df, max_features=max_features)
    return vec.fit_transform(texts), vec


def cluster_texts(df: pd.DataFrame, k: int = 6, seed: int = 42) -> pd.DataFrame:
    X, vec = _word_matrix(df["review_text"])
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(X)
    names = np.array(vec.get_feature_names_out())

    top_n = 8
    rows = []
    for i in range(k):
        center = km.cluster_centers_[i]
        top = names[np.argsort(center)[-top_n:][::-1]]
        mask = labels == i
        sample = df.loc[mask, "review_text"].iloc[0].replace("\n", " ") if mask.any() else ""
        if len(sample) > 34:
            sample = sample[:34] + "…"
        rows.append({
            "簇": f"C{i + 1}",
            "条数": int(mask.sum()),
            "占比": f"{mask.mean() * 100:.1f}%",
            "常见字词": "、".join(top),
            "示例": sample,
        })
    out = pd.DataFrame(rows).sort_values("条数", ascending=False).reset_index(drop=True)
    return out
