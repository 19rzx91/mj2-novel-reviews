"""统一的图表样式：奶油底色 + 砖红/墨绿/藏青，尽量贴近参考稿的排版感。"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

# 打包一份中文字体子集（Noto Sans SC，OFL）：Streamlit Cloud 是 Linux 环境，没有微软雅黑/黑体，
# 不注册的话 matplotlib 里的中文会变成方框。加载失败时回退到系统字体。
_FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
_FONT_FAMILY = "DejaVu Sans"
for _font_file in sorted(_FONT_DIR.glob("*.otf")) + sorted(_FONT_DIR.glob("*.ttf")):
    try:
        font_manager.fontManager.addfont(str(_font_file))
        _FONT_FAMILY = font_manager.FontProperties(fname=str(_font_file)).get_name()
        break
    except Exception:
        continue

BG = "#f7f3ea"
CARD = "#efe8da"
INK = "#2a2622"
MUTED = "#6f675c"
GRID = "#ddd3c2"
RUST = "#b5432c"
TEAL = "#2f6f6b"
OLIVE = "#8a8b4a"
NAVY = "#33415c"
TAN = "#c9b79c"
DEEP_RED = "#8c2f2f"

PLATFORM_COLORS = {"豆瓣": RUST, "哔哩哔哩": TEAL, "Reddit": NAVY}

CATEGORY_COLORS = {
    "剧情差": RUST, "情节不合理": "#c26a3f", "人物降智": "#a8552f",
    "角色崩坏": "#8c2f2f", "角色单薄": "#c98b6b", "烂尾挖坑": DEEP_RED,
    "文笔差": OLIVE, "设定崩坏": "#6f7b3f", "感情线难看": "#b07a8a",
    "抄袭融梗": NAVY, "三观争议": "#4a5a78", "过誉营销": "#7a6a58",
    "弃书劝退": "#9a8f7c", "整体差评": "#b9ab95",
    "疑似正面": "#8fa39b", "未分类": "#cfc5b4",
}

HEAT_CMAP = LinearSegmentedColormap.from_list("paper_red", ["#f7f3ea", "#e3c3b4", "#c97a5f", "#8c2f2f"])
BLUE_CMAP = LinearSegmentedColormap.from_list("paper_blue", ["#f7f3ea", "#c9d2dc", "#7d8ea6", "#33415c"])

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [_FONT_FAMILY, "Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": GRID,
    "font.size": 9,
    "axes.titlesize": 10,
})


def _clean(ax, grid_axis: str | None = "y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.7, alpha=0.9)
        ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=8)
    return ax


def fig_area_monthly(pivot: pd.DataFrame, height: float = 3.4):
    fig, ax = plt.subplots(figsize=(7.4, height), dpi=150)
    x = np.arange(len(pivot.index))
    cols = [c for c in ["豆瓣", "哔哩哔哩", "Reddit"] if c in pivot.columns]
    ax.stackplot(x, [pivot[c].to_numpy() for c in cols], labels=cols,
                 colors=[PLATFORM_COLORS[c] for c in cols], alpha=0.92, linewidth=0)
    idx = np.unique(np.linspace(0, len(x) - 1, min(10, len(x))).astype(int))
    ax.set_xticks(idx)
    ax.set_xticklabels([pivot.index[i][2:].replace("-", "/") for i in idx], fontsize=7.5)
    ax.set_xlim(0, len(x) - 1)
    ax.set_ylabel("条数", fontsize=8)
    _clean(ax, "y")
    ax.legend(loc="upper left", frameon=False, fontsize=7.5, ncol=3, handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(pad=0.6)
    return fig


def fig_hbar(series: pd.Series, color=RUST, height: float | None = None, pct: bool = False, label_fmt="{:.0f}", width: float = 6.6):
    n = len(series)
    h = height or max(2.2, 0.32 * n + 0.9)
    fig, ax = plt.subplots(figsize=(width, h), dpi=150)
    y = np.arange(n)[::-1]
    colors = [CATEGORY_COLORS.get(k, PLATFORM_COLORS.get(k, RUST)) for k in series.index] if color is None else color
    ax.barh(y, series.to_numpy(), color=colors, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(series.index, fontsize=8)
    ax.set_xlim(0, series.max() * 1.18 if len(series) else 1)
    for yi, v in zip(y, series.to_numpy()):
        txt = f"{v:.1f}%" if pct else label_fmt.format(v)
        ax.text(v + series.max() * 0.015, yi, txt, va="center", fontsize=7.5, color=MUTED)
    _clean(ax, "x")
    ax.set_xlabel("")
    fig.tight_layout(pad=0.4)
    return fig


def fig_heatmap(matrix: pd.DataFrame, cmap=HEAT_CMAP, fmt: str = "{:.0f}", cbar_label: str = "",
                height: float | None = None, annot: bool = True, x_rotation: int = 0, width: float | None = None):
    rows, cols = matrix.shape
    h = height or max(2.6, 0.34 * rows + 1.4)
    w = width or max(6.2, 0.42 * cols + 3.0)
    fig, ax = plt.subplots(figsize=(w, h), dpi=150)
    data = matrix.to_numpy(dtype=float)
    im = ax.imshow(data, aspect="auto", cmap=cmap)
    ax.set_xticks(np.arange(cols))
    ax.set_xticklabels(matrix.columns, fontsize=7.5, rotation=x_rotation, ha="right" if x_rotation else "center")
    ax.set_yticks(np.arange(rows))
    ax.set_yticklabels(matrix.index, fontsize=7.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if annot and rows * cols <= 200:
        vmax = np.nanmax(data) if data.size else 1
        for i in range(rows):
            for j in range(cols):
                v = data[i, j]
                if np.isnan(v):
                    continue
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.8,
                        color="#fbf8f1" if v > vmax * 0.62 else MUTED)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.ax.tick_params(labelsize=6.5, length=0, colors=MUTED)
    cbar.outline.set_visible(False)
    if cbar_label:
        cbar.set_label(cbar_label, fontsize=7, color=MUTED)
    fig.tight_layout(pad=0.4)
    return fig


def fig_line(series: pd.Series, color=RUST, height: float = 2.6, width: float = 6.6):
    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    x = np.arange(len(series))
    ax.plot(x, series.to_numpy(), color=color, linewidth=1.6)
    ax.fill_between(x, series.to_numpy(), color=color, alpha=0.12, linewidth=0)
    idx = np.unique(np.linspace(0, len(x) - 1, min(9, len(x))).astype(int))
    ax.set_xticks(idx)
    ax.set_xticklabels([series.index[i][2:].replace("-", "/") for i in idx], fontsize=7.5)
    ax.set_xlim(0, max(1, len(x) - 1))
    _clean(ax, "y")
    fig.tight_layout(pad=0.5)
    return fig


def fig_bar(series: pd.Series, color=RUST, height: float = 2.6, rotate: int = 0, width: float = 6.6):
    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    x = np.arange(len(series))
    ax.bar(x, series.to_numpy(), color=color, width=0.62)
    ax.set_xticks(x)
    ax.set_xticklabels(series.index, fontsize=7.5, rotation=rotate, ha="right" if rotate else "center")
    _clean(ax, "y")
    fig.tight_layout(pad=0.5)
    return fig


def fig_hist(values, bins=30, color=RUST, height: float = 2.6, xlabel="正文长度（字）", width: float = 6.6):
    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    ax.hist(values, bins=bins, color=color, alpha=0.85, linewidth=0)
    ax.set_xlabel(xlabel, fontsize=8)
    _clean(ax, "y")
    fig.tight_layout(pad=0.5)
    return fig


def fig_scatter(x, y, color=RUST, height: float = 3.0, xlabel="", ylabel=""):
    fig, ax = plt.subplots(figsize=(6.6, height), dpi=150)
    ax.scatter(x, y, s=8, color=color, alpha=0.35, linewidths=0)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    _clean(ax, "y")
    fig.tight_layout(pad=0.5)
    return fig


def fig_importance(series: pd.Series, color=TEAL, height: float = 3.4, width: float = 6.6):
    return fig_hbar(series.sort_values(ascending=False), color=color, height=height, label_fmt="{:.3f}", width=width)


def fig_confusion(cm: pd.DataFrame, height: float | None = None):
    return fig_heatmap(cm, cmap=BLUE_CMAP, fmt="{:.0f}", cbar_label="行内 %", height=height, x_rotation=35, width=7.4)
