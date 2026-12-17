"""小说负评 · Streamlit 展示页

运行：
    cd MJ2/app
    streamlit run app.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import charts as C
import models as M
from analysis import (
    CATEGORY_ORDER,
    RESIDUAL,
    book_category_matrix,
    category_counts,
    cooccurrence,
    distinctive_terms,
    kpis,
    load_df,
    monthly_by_platform,
    monthly_total,
    platform_category_pct,
    primary_counts,
    quotes,
    random_quote,
    sample_note,
    top_terms_by_category,
    weekday_category_pct,
    word_freq,
)

APP_DIR = Path(__file__).resolve().parent


def _data_file(name: str) -> Path:
    candidates = [APP_DIR / name, APP_DIR.parent / name, APP_DIR / (name + ".gz"), APP_DIR.parent / (name + ".gz")]
    for c in candidates:
        if c.exists():
            return c
    return APP_DIR / name


DATA_CSV = _data_file("reviews_classified.csv")
DATA_JSONL = _data_file("reviews_classified.jsonl")

CSV_COLUMNS = [
    "review_id", "platform", "book_series", "book_title", "rating", "review_text", "review_date", "likes",
    "categories", "primary_category", "category_count", "negative_basis", "source_title", "source_url",
    "source_item_id", "api_url", "collected_at",
]


def data_csv_bytes(df: pd.DataFrame) -> bytes:
    """与 reviews_classified.csv 相同 17 列，UTF-8 BOM；数据由已加载的 df 生成。"""
    out = df[CSV_COLUMNS].copy()
    out["review_date"] = pd.to_datetime(out["review_date"]).dt.strftime("%Y-%m-%d")
    out["rating"] = pd.to_numeric(out["rating"], errors="coerce").map(
        lambda v: "" if pd.isna(v) else (str(int(v)) if float(v).is_integer() else str(v))
    )
    out["categories"] = out["categories"].map(
        lambda v: "|".join(v) if isinstance(v, (list, tuple)) else ("" if pd.isna(v) else str(v))
    )
    return out.to_csv(index=False).encode("utf-8-sig")

st.set_page_config(
    page_title="小说负评 · 2751 条读者不满",
    page_icon="📎",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
html, body, .stApp { background: #f7f3ea; color: #2a2622; }
.stApp { font-family: "Microsoft YaHei", "PingFang SC", sans-serif; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] { visibility: hidden; height: 0; }
.block-container { padding-top: 2.0rem; padding-bottom: 3.2rem; max-width: 1200px; }

section[data-testid="stSidebar"] {
  background: #f1ebdf;
  border-right: 1px solid #e2d8c6;
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2 { font-size: 1rem; }

h1, h2, h3, h4 { font-family: "Noto Serif SC", "Songti SC", "STSong", "SimSun", Georgia, serif; color: #2a2622; }
h1 { font-size: 2.05rem; font-weight: 600; letter-spacing: .01em; margin-bottom: .2rem; }
h2 { font-size: 1.18rem; font-weight: 600; margin-top: 1.6rem; }
h3 { font-size: .98rem; font-weight: 600; }

.kicker { font-size: .70rem; letter-spacing: .18em; color: #8a7f70; text-transform: uppercase; margin-bottom: .5rem; }
.lede { font-size: .93rem; color: #5d554a; line-height: 1.85; max-width: 62rem; }

.rule { border-top: 1px solid #e2d8c6; margin: 1.5rem 0 1.3rem; }

.prop { border-left: 3px solid #b5432c; padding: .1rem 0 .1rem .85rem; margin-bottom: .6rem; }
.prop .q { font-size: .70rem; letter-spacing: .10em; color: #8a7f70; margin-bottom: .25rem; }
.prop .v { font-family: "Noto Serif SC", "Songti SC", serif; font-size: 1.42rem; line-height: 1.35; margin-bottom: .3rem; }
.prop .d { font-size: .80rem; color: #6f675c; line-height: 1.65; }
.prop.teal { border-left-color: #2f6f6b; }
.prop.navy { border-left-color: #33415c; }

.kpi { padding: .2rem 0 .1rem 0; }
.kpi .l { font-size: .74rem; color: #7c7264; letter-spacing: .04em; }
.kpi .v { font-family: "Noto Serif SC", "Songti SC", serif; font-size: 1.95rem; line-height: 1.25; margin-top: .15rem; }
.kpi .s { font-size: .72rem; color: #948a7b; }

.quote { background: #fbf8f1; border-left: 2px solid #c9b79c; padding: .8rem .95rem .75rem .95rem; margin-bottom: .8rem; }
.quote .t { font-size: .87rem; line-height: 1.85; color: #332f29; display: -webkit-box; -webkit-line-clamp: 5; -webkit-box-orient: vertical; overflow: hidden; min-height: 6.45rem; }
.quote .m { font-size: .70rem; color: #948a7b; margin-top: .5rem; letter-spacing: .03em; }

.note { font-size: .78rem; color: #7c7264; line-height: 1.8; }
.tag { display:inline-block; font-size:.68rem; color:#6f675c; border:1px solid #d8cdb9; padding:.05rem .4rem; margin-right:.3rem; }

.side-title { font-family: "Noto Serif SC", "Songti SC", serif; font-size: 1.22rem; font-weight: 600; margin-bottom: .15rem; }
.side-sub { font-size: .80rem; color: #6f675c; line-height: 1.6; }
.side-meta { font-size: .70rem; color: #8a7f70; line-height: 1.9; }

section[data-testid="stSidebar"] div[role="radiogroup"] label {
  padding: .18rem 0; font-size: .88rem; color: #4a443b;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { color: #b5432c; }

div[data-testid="stDownloadButton"] button, .stButton button {
  background: #fbf8f1; border: 1px solid #d8cdb9; color: #4a443b; border-radius: 2px;
  font-size: .82rem; padding: .35rem .9rem;
}
div[data-testid="stDownloadButton"] button:hover, .stButton button:hover { border-color: #b5432c; color: #b5432c; }

div[data-testid="stDataFrame"] { border: 1px solid #e2d8c6; }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# 数据与缓存
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_df() -> pd.DataFrame:
    return load_df()


@st.cache_resource(show_spinner="正在训练随机森林（类别判别）…")
def get_category_model():
    return M.train_category_model(get_df())


@st.cache_resource(show_spinner="正在训练随机森林（爆款预测）…")
def get_like_model():
    return M.train_like_model(get_df())


@st.cache_resource(show_spinner="正在做 KMeans 聚类…")
def get_clusters():
    return M.cluster_texts(get_df(), k=6)


df = get_df()
K = kpis(df)
NOTE = sample_note(df)


# ----------------------------------------------------------------------------
# 小组件
# ----------------------------------------------------------------------------
def kpi_html(label: str, value: str, sub: str = "") -> str:
    return f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'


def kpi_row(items: list[tuple[str, str, str]]):
    cols = st.columns(len(items), gap="large")
    for col, (label, value, sub) in zip(cols, items):
        col.markdown(kpi_html(label, value, sub), unsafe_allow_html=True)


def prop_html(q: str, v: str, d: str, tone: str = "") -> str:
    return f'<div class="prop {tone}"><div class="q">{q}</div><div class="v">{v}</div><div class="d">{d}</div></div>'


def quote_html(row, meta: str = "") -> str:
    text = str(row["review_text"]).replace("\n", " ").strip()
    if len(text) > 180:
        text = text[:180] + "…"
    meta = meta or f"{row['platform']}｜{row['book_series']}｜{row['review_date']:%Y-%m-%d}"
    return f'<div class="quote"><div class="t">{text}</div><div class="m">{meta}</div></div>'


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def fmt_int(n) -> str:
    return f"{int(n):,}"


def section_head(title: str, desc: str = ""):
    st.markdown(f"## {title}")
    if desc:
        st.markdown(f'<div class="note">{desc}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# 侧边栏
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-title">小说负评</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-sub">2751 条公开评论里，读者到底在不满什么</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="side-meta" style="margin-top:.6rem">{fmt_int(K["total"])} 条 · {K["books"]} 部作品<br>'
        f'{K["start"]} 至 {K["end"]}</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    PAGES = ["① 总览", "② 分类", "③ 节律", "④ 文本", "⑤ 模型", "⑥ 方法与数据"]
    page = st.radio("导航", PAGES, label_visibility="collapsed")

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-meta">豆瓣 580 条 · 哔哩哔哩 2166 条 · Reddit 5 条<br>'
        '采集 2026-12-15 / 16<br>已去用户名、头像、主页、IP</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-meta">只采公开可见内容，未登录、未绕验证码。<br>'
        '分类为关键词规则，未逐条人工复核。</div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# ① 总览
# ----------------------------------------------------------------------------
def page_overview():
    st.markdown('<div class="kicker">小说负评 · 读者不满的结构</div>', unsafe_allow_html=True)
    st.markdown("# 2751 条负评，近六成没说出具体问题")
    st.markdown(
        f'<div class="lede">从豆瓣短评、B站视频评论区和 Reddit 里收集公开负评，'
        f'逐条打上「剧情 / 逻辑 / 人物 / 文笔 / 抄袭 / 三观」等标签。'
        f'时间跨度 {K["start"]} 至 {K["end"]}，覆盖 {K["books"]} 部作品、{K["platforms"]} 个平台。'
        f'同一本书在不同平台被骂的点并不一样。</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    specific_pct = K["specific"] / K["total"] * 100
    vague_pct = K["vague"] / K["total"] * 100
    pos_pct = K["positive"] / K["total"] * 100
    plag = int(df["categories"].map(lambda x: "抄袭融梗" in x).sum())
    mt = monthly_total(df)
    peak_month = mt.idxmax() if len(mt) else ""
    peak_n = int(mt.max()) if len(mt) else 0
    y2026 = (df["year"] == 2026).mean() * 100

    c1, c2, c3 = st.columns(3, gap="large")
    c1.markdown(prop_html(
        "命题一 · 说不说得清",
        f"{specific_pct:.1f}% 指向具体问题",
        f"其余 {vague_pct:.1f}% 只留下「难看 / 弃书 / 失望」或没有给出理由，"
        f"另有 {pos_pct:.1f}% 疑似正面（误入样本）。按主类计，一条评论只归一处。",
    ), unsafe_allow_html=True)
    c2.markdown(prop_html(
        "命题二 · 重不重看哪一类",
        f"{plag} 条提到抄袭融梗",
        "诡秘之主 66 条、十日终焉 63 条、大奉打更人 23 条；其中既有指控，也有「这也算抄？」的反驳。",
        "teal",
    ), unsafe_allow_html=True)
    c3.markdown(prop_html(
        "命题三 · 曲线能不能读",
        f"{peak_month.replace('-', '/')} 单月 {peak_n} 条",
        f"其中 B站 175 条，由采集到的几个高评论视频贡献；2026 年整体占 {y2026:.1f}%。"
        "曲线只看样本结构，不代表全网讨论热度。",
        "navy",
    ), unsafe_allow_html=True)

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    kpi_row([
        ("评论总量", f"{fmt_int(K['total'])} 条", f"精编 113 + 批量 2638"),
        ("平均正文", f"{K['avg_len']:.0f} 字", f"中位数 {K['median_len']:.0f} 字"),
        ("覆盖作品", f"{K['books']} 部", "网文为主，含严肃文学"),
        ("多标签评论", f"{fmt_int(K['multi'])} 条", f"{K['multi'] / K['total'] * 100:.1f}% 命中 ≥2 类"),
        ("中位点赞", f"{K['median_likes']:.0f}", "豆瓣「有用」/ B站点赞"),
    ])

    st.markdown(
        '<div class="note" style="margin-top:1rem">'
        '样本为公开可见的负面表达，不是随机抽样：豆瓣只取 1–2 星，B站取自吐槽向视频评论区，'
        '因此所有比例只在「这样搜出来的内容」里成立，不能外推到全部读者。</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.markdown("### 每月评论量 · 按平台拆分")
        show(C.fig_area_monthly(monthly_by_platform(df)))
        st.markdown(
            '<div class="note">B站评论随视频发布与讨论周期分布，2026-08 的峰（175 条）来自当月几个高评论视频；'
            '豆瓣短评从 2020 年开始零星分布。</div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown("### 各类别条数")
        cc = category_counts(df).head(12)
        show(C.fig_hbar(cc, color=None, height=4.0, width=4.6))

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### 平台构成")
        pc = df["platform"].value_counts()
        show(C.fig_hbar(pc, color=None, height=2.4, width=4.9))
    with c2:
        st.markdown("### 被评最多的作品")
        bc = df["book_series"].value_counts().head(10)
        show(C.fig_hbar(bc, color=C.TEAL, height=3.2, width=4.9))


# ----------------------------------------------------------------------------
# ② 分类
# ----------------------------------------------------------------------------
def page_categories():
    st.markdown('<div class="kicker">分类 · 十四类问题</div>', unsafe_allow_html=True)
    st.markdown("# 每一类各自长什么样")
    st.markdown(
        '<div class="lede">选一类，看它的规模、走势、常用词和原话。分类是多标签，'
        '一条评论可以同时骂剧情和文笔；主类取命中次数最多的那一类。</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    counts = category_counts(df)
    labels = [f"{c}（{int(counts.get(c, 0))}）" for c in CATEGORY_ORDER if c in counts.index]
    picked = st.selectbox("选择类别", labels, index=0, label_visibility="collapsed")
    cat = picked.split("（")[0]

    sub = df[df["categories"].map(lambda x: cat in x)]
    n = len(sub)
    pct = n / len(df) * 100
    avg_len = sub["text_len"].mean() if n else 0
    med_like = sub["likes"].median() if n else 0

    kpi_row([
        ("这一类共", f"{fmt_int(n)} 条", f"多标签计数"),
        ("占全部样本", f"{pct:.1f}%", f"总样本 {fmt_int(len(df))}"),
        ("平均长度", f"{avg_len:.0f} 字", f"全部样本 {K['avg_len']:.0f} 字"),
        ("中位点赞", f"{med_like:.0f}", f"全部样本 {K['median_likes']:.0f}"),
    ])

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.markdown(f"### {cat} · 每月条数")
        months = pd.period_range(df["review_date"].min(), df["review_date"].max(), freq="M").astype(str)
        ms = sub.groupby("month").size().reindex(months, fill_value=0)
        show(C.fig_line(ms, width=4.9))
    with c2:
        st.markdown(f"### {cat} · 常见用词")
        wf = top_terms_by_category(df, cat, 12)
        show(C.fig_hbar(wf, color=C.CATEGORY_COLORS.get(cat, C.RUST), height=3.4, label_fmt="{:.0f}", width=4.9))

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    st.markdown("### 平台 × 类别")
    st.markdown('<div class="note">每一列是一个平台，颜色越深说明该平台越常提到这一类。Reddit 仅 5 条，样本过少未纳入热图。</div>', unsafe_allow_html=True)
    show(C.fig_heatmap(platform_category_pct(df[df["platform"] != "Reddit"]), fmt="{:.0f}", cbar_label="列内 %", height=5.2, x_rotation=0, width=5.4))

    st.markdown("### 作品 × 类别")
    st.markdown('<div class="note">取评论量前 12 的作品，按行归一化；空白表示该作品几乎不涉及这一类。</div>', unsafe_allow_html=True)
    show(C.fig_heatmap(book_category_matrix(df, 12), fmt="{:.0f}", cbar_label="行内 %", height=5.4, x_rotation=30))

    with st.expander("类别共现矩阵（一条评论同时命中两类）"):
        show(C.fig_heatmap(cooccurrence(df), fmt="{:.0f}", cbar_label="条数", height=5.6, x_rotation=40))

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    st.markdown("### 这一类的几条原话")
    st.markdown('<div class="note">只保留正文，已去用户名、头像与主页链接。</div>', unsafe_allow_html=True)
    if "quote_seed" not in st.session_state:
        st.session_state.quote_seed = 7
    if st.button("换一批", key=f"shuffle_{cat}"):
        st.session_state.quote_seed += 1

    qs = quotes(df, cat, n=4, seed=st.session_state.quote_seed + len(cat))
    if qs.empty:
        st.markdown('<div class="note">这一类暂无足够长的原话。</div>', unsafe_allow_html=True)
    else:
        rows = list(qs.iterrows())
        for i in range(0, len(rows), 2):
            cols = st.columns(2, gap="large")
            for col, (_, row) in zip(cols, rows[i:i + 2]):
                with col:
                    st.markdown(quote_html(row), unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# ③ 节律
# ----------------------------------------------------------------------------
def page_rhythm():
    st.markdown('<div class="kicker">节律 · 时间与星期</div>', unsafe_allow_html=True)
    st.markdown("# 什么时候骂得最多")
    st.markdown(
        '<div class="lede">发布时间只精确到日。豆瓣短评的日期是读者打分那天，B站评论是发言那天，'
        '两者混在一起只能看结构：哪一年在讨论、哪一类更集中在周末。</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    mt = monthly_total(df)
    mtp = mt[mt > 0]
    c1, c2, c3, c4 = st.columns(4, gap="large")
    c1.markdown(kpi_html("月份数", f"{len(mtp)}", "有评论的月份"), unsafe_allow_html=True)
    c2.markdown(kpi_html("单月最高", f"{int(mtp.max())}", mtp.idxmax().replace("-", "/") if len(mtp) else ""), unsafe_allow_html=True)
    c3.markdown(kpi_html("单月最低", f"{int(mtp.min())}", mtp.idxmin().replace("-", "/") if len(mtp) else ""), unsafe_allow_html=True)
    c4.markdown(kpi_html("2026 年占比", f"{(df['year'] == 2026).mean() * 100:.1f}%", "B站样本偏近"), unsafe_allow_html=True)

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.markdown("### 每月评论量")
    show(C.fig_area_monthly(monthly_by_platform(df), height=3.8))

    st.markdown(
        '<div class="note">单月 2026-08 的 181 条（其中 B站 175 条）来自采集到的几个高评论视频；'
        'B站评论随视频发布与讨论周期分布，不是当月全网差评突然变多。2026 年整体占 37.7%，'
        '是 B站样本偏近与豆瓣近年短评叠加的结果。</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### 按年份")
        show(C.fig_bar(df.groupby("year").size(), height=3.0, width=4.9))
    with c2:
        st.markdown("### 按星期")
        wd = df.groupby("weekday_cn").size().reindex(["周一", "周二", "周三", "周四", "周五", "周六", "周日"])
        show(C.fig_bar(wd, color=C.TEAL, height=3.0, width=4.9))

    st.markdown("### 星期 × 类别")
    st.markdown('<div class="note">按行归一化，看每一类在星期上的分布，而不是绝对量。</div>', unsafe_allow_html=True)
    show(C.fig_heatmap(weekday_category_pct(df), fmt="{:.0f}", cbar_label="行内 %", height=5.4, x_rotation=28))

    st.markdown(
        '<div class="note">星期差异很弱，且受平台采集时段影响；这里只作描述，不做「周末更容易崩溃」之类的推断。</div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# ④ 文本
# ----------------------------------------------------------------------------
def page_text():
    st.markdown('<div class="kicker">文本 · 长度、用词与互动</div>', unsafe_allow_html=True)
    st.markdown("# 负评写得有多长，用什么词")
    st.markdown(
        '<div class="lede">豆瓣短评受字数框限制，B站评论更长、更口语。长度和点赞的关系很弱，'
        '说明「骂得长」并不等于「被认同」。</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    long_pct = (df["text_len"] > 300).mean() * 100
    kpi_row([
        ("平均长度", f"{K['avg_len']:.0f} 字", f"中位 {K['median_len']:.0f} 字"),
        ("超过 300 字", f"{long_pct:.1f}%", f"{fmt_int((df['text_len'] > 300).sum())} 条"),
        ("最长", f"{int(df['text_len'].max())} 字", "单条上限 1000 字"),
        ("零点赞", f"{(df['likes'] == 0).mean() * 100:.1f}%", "多数评论没有互动"),
    ])

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### 正文长度分布")
        show(C.fig_hist(df["text_len"], bins=40, width=4.9))
    with c2:
        st.markdown("### 点赞分布（log）")
        show(C.fig_hist(np.log1p(df["likes"]), bins=30, color=C.TEAL, xlabel="log(1+点赞)", width=4.9))

    st.markdown("### 长度 × 点赞")
    st.markdown('<div class="note">横轴正文长度，纵轴 log(1+点赞)；点越密说明该区间样本越多。</div>', unsafe_allow_html=True)
    show(C.fig_scatter(df["text_len"], np.log1p(df["likes"]), xlabel="正文长度（字）", ylabel="log(1+点赞)", height=3.2))

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    st.markdown("### 各类别的「专属词」")
    st.markdown(
        '<div class="note">对数几率：该词在这一类里的占比 ÷ 在其余样本里的占比。数值越大，越能代表这一类。</div>',
        unsafe_allow_html=True,
    )
    cat = st.selectbox("类别", CATEGORY_ORDER, index=0, label_visibility="collapsed", key="dist_cat")
    dt = distinctive_terms(df, cat, 12)
    if dt.empty:
        st.markdown('<div class="note">样本不足。</div>', unsafe_allow_html=True)
    else:
        show(C.fig_hbar(dt, color=C.CATEGORY_COLORS.get(cat, C.RUST), height=3.6, label_fmt="{:.2f}"))

    st.markdown("### 全样本高频词")
    show(C.fig_hbar(word_freq(df["review_text"], 15), color=C.OLIVE, height=4.0))


# ----------------------------------------------------------------------------
# ⑤ 模型
# ----------------------------------------------------------------------------
def page_models():
    st.markdown('<div class="kicker">模型 · 随机森林与聚类</div>', unsafe_allow_html=True)
    st.markdown("# 这些标签能被文本区分吗")
    st.markdown(
        '<div class="lede">用 TF-IDF 字符 n-gram 做特征，训练两个随机森林：一个判断主类，'
        '一个预测评论会不会成为高赞。另用词级 TF-IDF + KMeans 看文本自然聚成几团。</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    st.markdown("### 一 · 随机森林：主类判别")
    cm = get_category_model()
    kpi_row([
        ("测试集准确率", f"{cm['accuracy'] * 100:.1f}%", f"{cm['n_test']} 条测试样本"),
        ("宏平均 F1", f"{cm['macro_f1']:.2f}", f"加权 F1 {cm['weighted_f1']:.2f}"),
        ("类别数", f"{cm['classes']}", "热图取前 10 类"),
        ("训练样本", f"{fmt_int(cm['n_train'])}", "字符 2–3 gram / 4000 维"),
    ])

    st.markdown(
        '<div class="note" style="margin-top:.8rem">注意：标签本身由关键词规则生成，'
        '模型能学到同一批词，准确率偏高是预期结果。它证明的是「类别在文本上可分」，'
        '不能当作分类质量的外部验证。</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### 混淆矩阵（行内 %，取样本量前 10 类）")
    show(C.fig_confusion(cm["confusion"], height=5.0))

    st.markdown("#### 最重要的字符 n-gram（2–3 字）")
    show(C.fig_importance(cm["importance"], height=4.2))

    st.markdown("#### 各类别精确率 / 召回率")
    show_df = cm["per_class"][["precision", "recall", "f1-score", "support"]].copy()
    show_df.columns = ["精确率", "召回率", "F1", "样本数"]
    show_df = show_df.round(2).sort_values("F1", ascending=False)
    st.dataframe(show_df, width="stretch")

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    st.markdown("### 二 · 随机森林：会不会成为高赞")
    lm = get_like_model()
    kpi_row([
        ("AUC", f"{lm['auc']:.2f}", "测试集"),
        ("准确率", f"{lm['accuracy'] * 100:.1f}%", f"阈值 {lm['threshold']:.0f} 赞"),
        ("正例占比", f"{lm['pos_rate'] * 100:.1f}%", "高于中位点赞"),
        ("特征", "文本 + 平台 + 元数据", "TF-IDF + 平台 + 长度 + 年份"),
    ])
    st.markdown(
        '<div class="note" style="margin-top:.8rem">AUC 明显高于 0.5，说明「什么样的评论更容易被点赞」有可学的模式，'
        '但互动量同时受平台、时间、推荐算法影响。特征重要性里平台排在最前，说明差异很大一部分来自平台，'
        '不是文笔或观点本身。</div>',
        unsafe_allow_html=True,
    )
    st.markdown("#### 特征重要性")
    show(C.fig_importance(lm["importance"], height=4.2))

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    st.markdown("### 三 · KMeans：文本自然聚成几团")
    cl = get_clusters()
    st.dataframe(cl, width="stretch", hide_index=True)
    st.markdown(
        '<div class="note">簇是词级 TF-IDF 的 KMeans 结果：一条评论归一个簇，所以各簇条数相加等于 2751。'
        '「常见字词」是簇中心权重最高的词，可用来判断这一簇在聊什么；它是探索性分组，不保证语义纯净。</div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# ⑥ 方法与数据
# ----------------------------------------------------------------------------
def page_method():
    st.markdown('<div class="kicker">方法与数据</div>', unsafe_allow_html=True)
    st.markdown("# 数据怎么来的，能说到哪一步")
    st.markdown(
        '<div class="lede">这一页给要核对数字的人。每个数都能从 reviews_classified.csv 一步步算回来。</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    st.markdown("### 一 · 从抓取到入库")
    c1, c2, c3, c4 = st.columns(4, gap="large")
    for col, (label, value, desc) in zip(
        [c1, c2, c3, c4],
        [
            ("抓", "2751 条", "豆瓣短评接口 + B站评论区接口 + Reddit 5 条；只用公开接口，不登录。"),
            ("筛", "2638 条", "豆瓣只留 1–2 星且有正文；B站按负面词表 + 书名相关性过滤。"),
            ("清", "113 + 2638", "首批 113 条人工精选；批量批次去重、去零宽字符、统一日期口径。"),
            ("定", "14 类 + 兜底", "12 个具体问题 + 弃书劝退 / 整体差评，另有未分类 / 疑似正面；多标签，主类取命中最多。"),
        ],
    ):
        col.markdown(
            f'<div class="prop"><div class="q">{label}</div><div class="v">{value}</div>'
            f'<div class="d">{desc}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### 二 · 分类判定顺序")
        st.markdown(
            '<div class="note">'
            '一、有没有抄 / 融梗 / 缝合 → 抄袭融梗<br>'
            '二、有没有性别、物化、低俗争议 → 三观争议<br>'
            '三、有没有降智、智商下线 → 人物降智<br>'
            '四、人设前后矛盾、OOC、强行洗白 → 角色崩坏<br>'
            '五、烂尾、太监、挖坑不填 → 烂尾挖坑<br>'
            '六、逻辑漏洞、牵强、前后矛盾 → 情节不合理<br>'
            '七、世界观 / 战力体系混乱 → 设定崩坏<br>'
            '八、感情线尴尬、恋爱脑 → 感情线难看<br>'
            '九、工具人、脸谱化、扁平 → 角色单薄<br>'
            '十、文笔、语病、流水账 → 文笔差<br>'
            '十一、过誉、硬吹、刷分 → 过誉营销<br>'
            '十二、剧情水、节奏拖、无聊 → 剧情差<br>'
            '十三、弃书、看不下去 → 弃书劝退<br>'
            '十四、只剩「难看 / 垃圾」 → 整体差评'
            '</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown("### 三 · 偏在哪儿")
        st.markdown(
            '<div class="note">'
            '<b>关键词决定看见什么。</b>用「烂 / 难看 / 降智」去搜，搜到的自然是愿意直接开骂的人；'
            '只打分不写字的读者进不来。<br><br>'
            '<b>平台单一。</b>中文样本几乎只有豆瓣和 B站，小红书、知乎、贴吧均不可用或被反爬挡住。<br><br>'
            '<b>时间不均。</b>2026 年占 37.7%，单月 2026-08 有 181 条；趋势只能看样本结构，不代表全网热度。<br><br>'
            '<b>作品不均。</b>诡秘之主 409 条，The Midnight Library 只有 3 条，跨作品比较要谨慎。'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    st.markdown("### 四 · 数据与代码")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if DATA_CSV.exists():
            csv_bytes = DATA_CSV.read_bytes()
        else:
            csv_bytes = data_csv_bytes(get_df())
        if csv_bytes:
            st.download_button(
                "下载 reviews_classified.csv（2751 条，17 列）",
                data=csv_bytes,
                file_name="reviews_classified.csv",
                mime="text/csv",
                width="stretch",
            )
        st.markdown(
            '<div class="note">字段：review_id、platform、book_series、book_title、rating、review_text、'
            'review_date、likes、categories、primary_category、category_count、source_url 等。<br>'
            '图表中文字体：内置 Noto Sans SC 子集（assets/fonts，OFL 1.1），保证云端中文正常显示。</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="note">复算：<br>'
            '数据加载与统计：<code>app/analysis.py</code><br>'
            '随机森林 / 聚类：<code>app/models.py</code><br>'
            '页面与样式：<code>app/app.py</code>、<code>app/charts.py</code><br>'
            '分类规则：<code>collect/classify-reviews.mjs</code></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="note">数据仅用于课程研究。评论版权归原作者，引用请回溯 source_url；'
        '页面不展示任何用户名、头像、主页或 IP 属地。</div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
PAGES = {
    "① 总览": page_overview,
    "② 分类": page_categories,
    "③ 节律": page_rhythm,
    "④ 文本": page_text,
    "⑤ 模型": page_models,
    "⑥ 方法与数据": page_method,
}
PAGES[page]()
