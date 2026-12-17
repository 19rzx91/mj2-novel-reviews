# 字体说明

`NotoSansSC-Dashboard.otf` 是 **Noto Sans SC（思源黑体）** 的子集，只保留看板图表会用到的字符（全部评论原文、书名、类别名、图表标签与常用符号，共约 3,600 个字符），用于让 Streamlit Cloud（Linux 环境）上的 matplotlib 也能正常显示中文。

- 原始字体：Noto Sans SC（本机已安装的静态 OTF）
- 许可：SIL Open Font License 1.1（OFL-1.1），可自由使用、修改与再分发
- 许可说明：https://openfontlicense.org / https://github.com/notofonts/noto-cjk/blob/main/Sans/LICENSE
- 子集方式：`python -m fontTools.subset <原字体> --text-file=<字符集> --no-hinting --layout-features=kern`

运行时不依赖 fontTools；`charts.py` 启动时用 matplotlib 的 `font_manager.addfont()` 注册该文件，并把它放在 `font.sans-serif` 列表首位。
