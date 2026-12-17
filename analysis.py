"""数据加载与统计计算：不依赖 streamlit，便于单测和复用。"""

from __future__ import annotations

import gzip
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent


def _default_data() -> Path:
    env = os.environ.get("REVIEWS_FILE")
    if env:
        return Path(env)
    for name in ("reviews_classified.jsonl.gz", "reviews_classified.jsonl"):
        for folder in (BASE, BASE.parent):
            cand = folder / name
            if cand.exists():
                return cand
    return BASE / "reviews_classified.jsonl.gz"


DEFAULT_DATA = _default_data()

CATEGORY_ORDER = [
    "剧情差", "情节不合理", "人物降智", "角色崩坏", "角色单薄",
    "烂尾挖坑", "文笔差", "设定崩坏", "感情线难看",
    "抄袭融梗", "三观争议", "过誉营销", "弃书劝退", "整体差评",
]
RESIDUAL = ["疑似正面", "未分类"]

STOPWORDS = set("""
小说 作者 真的 就是 感觉 觉得 一个 没有 什么 这个 那个 还是 可以 但是 因为 所以 已经 自己 不是 我们 他们 你们
这样 那样 知道 看到 看完 看的 看了 有点 一点 非常 特别 其实 然后 而且 不过 如果 虽然 现在 时候 东西 地方
这本 这本书 一部 一本 这种 那种 这么 那么 只是 只有 还有 也是 都是 不会 不能 可能 应该 需要 进行 出现 整个
读者 网文 网络 文学 作品 内容 部分 方面 一些 很多 更多 比较 直接 完全 实在 真是 确实 一样 一下 一直 开始 最后
之后 之前 里面 出来 起来 上去 下去 的话 来说 而言 以为 认为 发现 表示 由于 对于 关于 通过 根据 以及 或者
并且 然而 于是 当然 居然 竟然 简直 根本 到底 毕竟 反正 估计 大概 似乎 好像 或许 也许 不能 不会 不用 不如
""".split())

PUNCT_RE = re.compile(r"^[\W_]+$", re.UNICODE)


def _clean_categories(value: str) -> list[str]:
    if not value:
        return []
    seen = []
    for c in str(value).split("|"):
        if c and c not in seen:
            seen.append(c)
    return seen


def load_df(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path or DEFAULT_DATA)
    rows = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")
    df["likes"] = pd.to_numeric(df["likes"], errors="coerce").fillna(0).astype(int)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["categories"] = df["categories"].map(_clean_categories)
    df["category_count"] = df["categories"].map(len)
    df["text_len"] = df["review_text"].str.len()
    df["month"] = df["review_date"].dt.to_period("M").astype(str)
    df["year"] = df["review_date"].dt.year
    df["weekday"] = df["review_date"].dt.dayofweek
    df["weekday_cn"] = df["weekday"].map(dict(enumerate(["周一", "周二", "周三", "周四", "周五", "周六", "周日"])))
    return df


def kpis(df: pd.DataFrame) -> dict:
    dates = df["review_date"].dropna()
    return {
        "total": len(df),
        "books": df["book_series"].nunique(),
        "platforms": df["platform"].nunique(),
        "avg_len": float(df["text_len"].mean()),
        "median_len": float(df["text_len"].median()),
        "median_likes": float(df["likes"].median()),
        "start": dates.min().strftime("%Y-%m-%d"),
        "end": dates.max().strftime("%Y-%m-%d"),
        "specific": int(df["primary_category"].isin([c for c in CATEGORY_ORDER if c not in ("弃书劝退", "整体差评")]).sum()),
        "vague": int(df["primary_category"].isin(["整体差评", "弃书劝退", "未分类"]).sum()),
        "positive": int((df["primary_category"] == "疑似正面").sum()),
        "multi": int((df["category_count"] > 1).sum()),
    }


def _all_months(df: pd.DataFrame) -> pd.Index:
    dates = df["review_date"].dropna()
    if dates.empty:
        return pd.Index([])
    return pd.period_range(dates.min(), dates.max(), freq="M").astype(str)


def monthly_by_platform(df: pd.DataFrame) -> pd.DataFrame:
    g = df.dropna(subset=["review_date"]).groupby(["month", "platform"]).size().unstack(fill_value=0)
    return g.reindex(_all_months(df), fill_value=0)


def monthly_total(df: pd.DataFrame) -> pd.Series:
    s = df.dropna(subset=["review_date"]).groupby("month").size()
    return s.reindex(_all_months(df), fill_value=0).sort_index()


def category_counts(df: pd.DataFrame, order: list[str] | None = None) -> pd.Series:
    counter = Counter()
    for cats in df["categories"]:
        counter.update(cats)
    s = pd.Series(counter, dtype=int)
    order = order or CATEGORY_ORDER
    s = s.reindex([c for c in order if c in s.index] + [c for c in s.index if c not in order]).fillna(0).astype(int)
    return s.sort_values(ascending=False)


def primary_counts(df: pd.DataFrame) -> pd.Series:
    s = df["primary_category"].value_counts()
    order = CATEGORY_ORDER + RESIDUAL
    s = s.reindex([c for c in order if c in s.index] + [c for c in s.index if c not in order]).fillna(0).astype(int)
    return s


def platform_category_pct(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["platform", "categories"]].explode("categories").dropna(subset=["categories"])
    ct = d.groupby(["categories", "platform"]).size().unstack(fill_value=0)
    ct = ct.reindex([c for c in CATEGORY_ORDER if c in ct.index])
    ct = ct.reindex(columns=[p for p in ["豆瓣", "哔哩哔哩", "Reddit"] if p in ct.columns])
    return ct.div(ct.sum(axis=0), axis=1) * 100


def book_category_matrix(df: pd.DataFrame, top_books: int = 12) -> pd.DataFrame:
    books = df["book_series"].value_counts().head(top_books).index
    d = df[df["book_series"].isin(books)][["book_series", "categories"]].explode("categories").dropna()
    ct = d.groupby(["book_series", "categories"]).size().unstack(fill_value=0)
    ct = ct.reindex(index=books, columns=[c for c in CATEGORY_ORDER if c in ct.columns])
    return ct.div(ct.sum(axis=1), axis=0) * 100


def cooccurrence(df: pd.DataFrame) -> pd.DataFrame:
    cats = CATEGORY_ORDER
    idx = {c: i for i, c in enumerate(cats)}
    m = np.zeros((len(cats), len(cats)), dtype=int)
    for row in df["categories"]:
        for a in row:
            for b in row:
                if a in idx and b in idx:
                    m[idx[a], idx[b]] += 1
    return pd.DataFrame(m, index=cats, columns=cats)


def weekday_category_pct(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["weekday_cn", "categories"]].explode("categories").dropna(subset=["categories"])
    ct = d.groupby(["weekday_cn", "categories"]).size().unstack(fill_value=0)
    ct = ct.reindex(index=["周一", "周二", "周三", "周四", "周五", "周六", "周日"])
    ct = ct[[c for c in CATEGORY_ORDER if c in ct.columns]]
    return ct.div(ct.sum(axis=1), axis=0) * 100


def tokens(text: str) -> list[str]:
    import jieba

    out = []
    for w in jieba.cut(str(text)):
        w = w.strip().lower()
        if len(w) < 2 or w in STOPWORDS or PUNCT_RE.match(w) or w.isdigit():
            continue
        out.append(w)
    return out


def word_freq(texts, top_n: int = 12) -> pd.Series:
    counter = Counter()
    for t in texts:
        counter.update(tokens(t))
    return pd.Series(dict(counter.most_common(top_n)))


def top_terms_by_category(df: pd.DataFrame, category: str, top_n: int = 12) -> pd.Series:
    sub = df[df["categories"].map(lambda x: category in x)]
    return word_freq(sub["review_text"], top_n)


def distinctive_terms(df: pd.DataFrame, category: str, top_n: int = 12, min_count: int = 5) -> pd.Series:
    """对数几率：该类词频占比 / 其余样本词频占比，越大越「这类专属」。"""
    mask = df["categories"].map(lambda x: category in x)
    c1, c2 = Counter(), Counter()
    for t in df.loc[mask, "review_text"]:
        c1.update(tokens(t))
    for t in df.loc[~mask, "review_text"]:
        c2.update(tokens(t))
    n1, n2 = max(sum(c1.values()), 1), max(sum(c2.values()), 1)
    rows = []
    for w, n in c1.items():
        if n < min_count:
            continue
        score = np.log((n / n1) / ((c2.get(w, 0) + 1) / n2))
        rows.append((w, n, score))
    rows.sort(key=lambda r: -r[2])
    return pd.Series({w: round(s, 2) for w, _, s in rows[:top_n]})


def quotes(df: pd.DataFrame, category: str, n: int = 4, seed: int = 0, min_len: int = 20) -> pd.DataFrame:
    sub = df[(df["primary_category"] == category) & (df["text_len"] >= min_len)]
    if sub.empty:
        sub = df[df["categories"].map(lambda x: category in x)]
    if sub.empty:
        return sub
    rng = np.random.default_rng(seed)
    idx = rng.choice(sub.index.to_numpy(), size=min(n, len(sub)), replace=False)
    return sub.loc[idx]


def random_quote(df: pd.DataFrame, seed: int, n: int = 3, min_len: int = 30) -> pd.DataFrame:
    sub = df[df["text_len"] >= min_len]
    rng = np.random.default_rng(seed)
    idx = rng.choice(sub.index.to_numpy(), size=min(n, len(sub)), replace=False)
    return sub.loc[idx]


def sample_note(df: pd.DataFrame) -> dict:
    return {
        "first": df["review_date"].min().strftime("%Y-%m-%d"),
        "last": df["review_date"].max().strftime("%Y-%m-%d"),
        "douban": int((df["platform"] == "豆瓣").sum()),
        "bili": int((df["platform"] == "哔哩哔哩").sum()),
        "reddit": int((df["platform"] == "Reddit").sum()),
    }
