"""耐心资本研究展示平台 v9 / Release 1.1，公开数据采用脱敏口径。"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from scipy import stats
from discovery import TARGETS, open_view, render_search
from home_reader import render_reader
from factor_brief import build_factor_brief
from research_guide import current_result, factor_result, render_guide
from reading_notes import METHOD, TRADEOFF, CORPUS, score_message
from evidence_review import HEADLINES, SHORT, RISK_EXAMPLE, review_sentence
from finbert_live import DIM_LEXICON, EXAMPLES, FROZEN_THRESHOLD, analyze_text, model_available

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[2] if len(APP_DIR.parents) > 2 else APP_DIR
RISK_STATEMENT = "我们鼓励试错，支持科研攻关。"
TEXT_SAMPLES = {"term": "公司未来五年加大投入", "confidence": "公司对未来充满信心",
                "risk": RISK_STATEMENT, "risk-plan": RISK_EXAMPLE}
if APP_DIR.parent.name == "outputs":
    PROJECT_ROOT = APP_DIR.parent.parent
REAL_TEXT_PATH = PROJECT_ROOT / "outputs" / "文本推理" / "公司年文本得分_正式.csv"
DICT_BASE_PATH = PROJECT_ROOT / "outputs" / "全量文本批量推理" / "company_year_dict_baseline.csv"
UNIFIED_PANEL_PATH = PROJECT_ROOT / "outputs" / "基础面板状态与行业统一" / "基础面板_行业统一与状态补缺.csv"
COLORS = ["#172F49", "#00776F", "#A76B20", "#BD4B32", "#718599"]
QUADRANTS = ["实质性耐心型（双高）", "高文本低行为（需防口号化）", "低调务实型（长期资金陪伴）", "常规均衡型"]
QUAD_COLORS = dict(zip(QUADRANTS, [COLORS[1], COLORS[3], "#346396", "#8197A7"]))
TIERS = ["无连续12季主动持股", "长期持股·低档(T1)", "长期持股·中档(T2)", "长期持股·高档(T3)"]


CORE = {"nqi_pct": "NQI", "tfp_pct": "TFP", "rd_pct": "研发", "text_display_pct": "文本", "beh_display_pct": "行为"}
DIMS = {"dim_labor_pct": "劳动者", "dim_capital_pct": "劳动资料", "dim_object_pct": "劳动对象", "dim_greenq_pct": "绿色与质量"}

st.set_page_config(page_title="耐心资本 · 新质生产力研究平台", page_icon="▪", layout="wide", initial_sidebar_state="collapsed")
pio.templates["research"] = go.layout.Template(layout=dict(
    colorway=COLORS, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
    font=dict(family="Segoe UI, Noto Sans SC, Microsoft YaHei, sans-serif", color="#1E293B"),
    xaxis=dict(showgrid=False, showline=True, linecolor="#CBD5E1", zeroline=False),
    yaxis=dict(showgrid=True, gridcolor="#EEF2F6", zerolinecolor="#EEF2F6"),
    polar=dict(bgcolor="#FFFFFF", radialaxis=dict(gridcolor="#EEF2F6"),
               angularaxis=dict(gridcolor="#EEF2F6"))))
pio.templates.default = "plotly_white+research"
px.defaults.color_discrete_sequence = COLORS


def tab_lead(text):
    st.markdown(f'<p class="tab-lead">{html.escape(text)}</p>', unsafe_allow_html=True)


def data_grid(frame, *, column_config=None):
    """Keep the interactive grid's native sort and export with room for one text line."""
    st.dataframe(frame, width="stretch", hide_index=True, row_height=46, column_config=column_config)


def chart(fig, height=390, margin=None, bottom_legend=False):
    fig.update_layout(height=height, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                      margin=margin or dict(l=20, r=20, t=48, b=36),
                      legend=dict(title_text="", orientation="h", yanchor="top" if bottom_legend else "bottom", y=-.09 if bottom_legend else 1.02, xanchor="left", x=0))
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo":False, "displayModeBar":"hover","scrollZoom":False})


def card(label, value, note="", tone="navy", dot=""):
    return dict(label=label, value=value, note=note, tone=tone, dot=dot)


def render_stat_strip(cards: list[dict]):
    tiles = []
    for item in cards:
        label, value, note, tone = [html.escape(str(item[key])) for key in ("label", "value", "note", "tone")]
        dot = html.escape(item.get("dot", ""))
        marker = f'<span class="kpi-dot" style="background-color:{dot}" aria-hidden="true"></span>' if dot else ""
        tiles.append(f'<div class="kpi {tone}"><div>{marker}{label}</div><strong>{value}</strong><small>{note}</small></div>')
    st.markdown(f'<div class="stat-strip cols-{len(cards)}">' + "".join(tiles) + '</div>', unsafe_allow_html=True)


def density(x, y, xlabel, ylabel):
    order = [pct_to_interval(i) for i in range(0, 100, 10)]
    counts = pd.crosstab(y, x).reindex(index=order, columns=order, fill_value=0)
    fig = go.Figure(go.Heatmap(z=counts.to_numpy(), x=order, y=order, colorscale="Blues",
                               texttemplate="%{z}", showscale=False,
                               hovertemplate="%{x} × %{y}<br>频数 %{z}<extra></extra>"))
    fig.update_layout(xaxis_title=xlabel, yaxis_title=ylabel)
    return fig


def category_bar(frame, x, y, color, labels, error=None):
    fig = px.bar(frame, x=x, y=y, color=x, color_discrete_map=color, labels=labels, error_y=error)
    fig.update_traces(texttemplate="%{y:.2f}", textposition="outside", cliponaxis=False)
    if error:
        upper = frame[y] + frame[error].fillna(0)
        span = max(upper.max(), 0) - min((frame[y] - frame[error].fillna(0)).min(), 0)
        fig.update_traces(texttemplate=None)
        fig.add_scatter(x=frame[x], y=upper + .045 * span, mode="text", text=frame[y],
                        texttemplate="%{text:.4f}", textposition="top center", hoverinfo="skip", cliponaxis=False)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(tickangle=0, automargin=True)
    return fig


def pct_to_interval(value, missing="暂无有效分位"):
    if pd.isna(value):
        return missing
    low = min(90, max(0, int(float(value) // 10 * 10)))
    return f"{low}–{low + 10}%"


def pct_to_plain(value, missing="暂无有效分位"):
    labels = ("行业末 10%", "行业后 10%–20%", "行业后 20%–30%", "行业后 30%–40%", "行业中下游",
              "行业中上游", "行业前 30%–40%", "行业前 20%–30%", "行业前 10%–20%", "行业前 10%")
    return missing if pd.isna(value) else labels[min(9, max(0, int(value // 10)))]


def pct_to_sub(value):
    return "暂无有效分位" if pd.isna(value) else f"第 {pct_to_interval(value)[:-1]} 百分位"


def bucket_mid(value):
    return np.nan if pd.isna(value) else min(90, max(0, int(float(value) // 10 * 10))) + 5


@st.cache_data(show_spinner=False)
def load_csv(filename):
    path = APP_DIR / "data" / filename
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def need_data(filename):
    frame = load_csv(filename)
    if frame.empty:
        st.info(f"当前环境未挂载 {filename}，请部署时带上已准备好的 data 目录。")
    return frame


def choose_filter(container, label, frame, column, key):
    options = ["全部"] + sorted(frame[column].dropna().unique().tolist())
    if st.session_state.get(key,"全部") not in options:
        st.session_state[key] = "全部"
    choice = container.selectbox(label, options, key=key, persist_state="session")
    return frame if choice == "全部" else frame[frame[column] == choice]


def diagnosis(row):
    suggestions = {
        QUADRANTS[0]: "文本承诺与长期资金陪伴同时处于较高展示区间，可继续核查研发项目里程碑及持续投入。",
        QUADRANTS[1]: "年报长期表述得分较高，暂未观察到主动权益基金连续持股满 12 个季度。可结合资本开支和研发支出进一步核查。",
        QUADRANTS[2]: "长期资金陪伴较为稳定，文本表达相对克制，建议关注长期项目兑现与信息披露质量。",
        QUADRANTS[3]: "暂未呈现双维同时较高的特征，建议结合研发周期与资金结构持续跟踪。"}
    high_tech = "高新技术企业" if row.high_tech == 1 else "未标记为高新技术企业"
    green = "绿色金改试点区" if row.green_fin_zone == 1 else "非绿色金改试点区"
    extra = "重点跟踪技术成果转化。" if row.high_tech == 1 else "结合行业技术更新周期评估。"
    extra += "可进一步观察绿色融资与项目投入是否匹配。" if row.green_fin_zone == 1 else "关注绿色投入与经营改善的持续性。"
    return (f"{row.sector_name}（{row.ind_fe_code}） · {row.province} · {row.ownership} · {high_tech} · {green}\n\n"
            f"{suggestions.get(row.quadrant, '当年缺少正式文本评分，暂无法判断言行象限。')}{extra}")


def research_grade(row):
    if pd.isna(row.text_display_pct):
        return "待评 · 正式文本评分缺失"
    if pd.isna(row.nqi_pct):
        return "待评 · NQI 缺失"
    if row.quadrant == QUADRANTS[1]:
        return "B · 需防口号化"
    if row.nqi_pct >= 80 and row.quadrant == QUADRANTS[0]:
        return "A+ · 实质引领"
    if row.nqi_pct >= 60 and row.quadrant in (QUADRANTS[0], QUADRANTS[2]):
        return "A · 稳健务实"
    return "C · 培育观察" if row.nqi_pct < 40 else "B+ · 常规均衡"


def gap_summary(row):
    ranks = {name: bucket_mid(row[field]) for field, name in DIMS.items() if pd.notna(row[field])}
    if not ranks:
        return "四维均缺少有效分位。"
    best, weak = max(ranks.values()), min(ranks.values())
    best_names = "、".join(name for name, mid in ranks.items() if mid == best)
    weak_names = "、".join(name for name, mid in ranks.items() if mid == weak)
    if weak >= 50:
        scope = "四维" if len(ranks) == len(DIMS) else "已知分位的维度"
        return (f"{scope}均处于行业中上游以上；最强优势维度为 {best_names}（{pct_to_plain(best)}），"
                f"相对提升空间集中在 {weak_names}（{pct_to_plain(weak)}）。")
    return (f"最强优势维度：{best_names}（{pct_to_plain(best)}）；"
            f"首要补短板维度：{weak_names}（{pct_to_plain(weak)}，低于行业中位数）。")


RADAR = {**DIMS, "text_display_pct": "文本维", "beh_display_pct": "行为维"}


def report_markdown(row, peer=None):
    lines = [f"# 企业耐心资本诊断简报：{row.anon_code}", f"诊断年度：{int(row.year)}", "",
             f"## 双维定位：{row.quadrant}", diagnosis(row), "", "## 同行业分位区间"]
    for field, name in {**CORE, **DIMS, "capex_pers_pct": "资本开支持续性", "rd_smooth_pct": "研发平滑度"}.items():
        missing = "早期滚动窗口暂无" if field in ("capex_pers_pct", "rd_smooth_pct") else "暂无有效分位"
        lines.append(f"- {name}：{pct_to_plain(row[field], missing)}")
    if pd.notna(row.pci_z_pct):
        lines.append(f"- 双维 Z 等权综合排名：{pct_to_plain(row.pci_z_pct)}")
    lines += [f"- 文本来源：{'全量正式 FinBERT' if row.has_formal_finbert == 1 else '当年正式评分缺失'}",
              f"- 连续 ≥12 季主动基金持股：{'有' if row.has_long_active_fund == 1 else '无'}", "",
              "图形以分位区间中点定位。文本维按全量正式 FinBERT 语义得分在主样本同年度、同行业中的位置计算，行为维按长期持股情况映射。",
              "本报告仅用于学术研究；相关性诊断不能识别企业真实动机，也不构成因果结论或投资建议。",
              "数据安全：仅含脱敏编号、行业属性和分位区间，无真实证券代码、公司简称及原始财务金额。"]
    lines += ["", "## 研究分位评级", research_grade(row), "学术分位定位映射，非商业投资评级", gap_summary(row)]
    if peer is not None:
        lines += ["", f"## 同业对标 · {peer.anon_code} · {peer.quadrant}", f"以下依次为 {row.anon_code} / {peer.anon_code}"]
        lines.extend(f"- {name}：{pct_to_plain(row[k])} / {pct_to_plain(peer[k])}" for k, name in RADAR.items())
    return "\n".join(lines)


firm_explorer = st.components.v2.component(
    'research_firm_history',
    html='<div id="firm-root"></div>',
    css=(APP_DIR/'firm_explorer.css').read_text(encoding='utf-8-sig'),
    js=(APP_DIR/'firm_explorer.js').read_text(encoding='utf-8-sig'),
)


def slim_rows(names, values, colors, *, display, hover, row_px=36, right=76,
              percentile=False, signed=False, caption=None, key=None, label_gap=0):
    """Stable row spacing and a separate value column, including missing and negative data."""
    labels = list(names)
    data = np.asarray(values, dtype=float)
    finite = np.isfinite(data)
    if not finite.any():
        st.caption("当前范围内无有效观测，请更换年份或筛选条件。")
        return
    rows = list(range(len(labels)))
    annotations = [display(v) if ok else "暂无" for v, ok in zip(data, finite)]
    notes = [hover(v) if ok else "暂无" for v, ok in zip(data, finite)]
    fig = go.Figure(go.Bar(x=data, y=rows, width=8 / row_px, orientation="h", marker_color=colors,
                           hovertext=labels, customdata=notes,
                           hovertemplate="%{hovertext}<br>%{customdata}<extra></extra>"))
    fig.update_yaxes(range=[len(rows)-.5, -.5], tickmode="array", tickvals=rows, ticktext=labels,
                     tickfont_size=12, showgrid=False, showline=False, zeroline=False, automargin=True)
    if label_gap:
        separate_bar_labels(fig, label_gap)
    fig.update_xaxes(visible=False)
    for y, text in enumerate(annotations):
        fig.add_annotation(xref="paper", x=1, xshift=8, xanchor="left", y=y, showarrow=False,
                           text=text, font=dict(size=12, color=COLORS[0] if finite[y] else "#657789"))
    top = 10
    if percentile:
        fig.update_xaxes(range=[0, 100])
        fig.add_vline(x=50, line_width=1, line_dash="dot", line_color="#597586")
        fig.add_annotation(x=50, y=1, yref="paper", yanchor="bottom", showarrow=False,
                           text="第 50 分位", font=dict(size=11, color="#526776"))
        top = 25
    elif signed:
        limit = float(np.abs(data[finite]).max()) or 1
        fig.update_xaxes(range=[-1.04 * limit, 1.04 * limit])
        fig.add_vline(x=0, line_width=1, line_color="#718599")
    else:
        fig.update_xaxes(range=[0, max(float(data[finite].max()) * 1.02, .0001)])
    if caption:
        st.caption(caption)
    fig.update_layout(showlegend=False)
    margin = dict(l=3, r=right, t=top, b=8)
    fig.update_layout(height=top + row_px * len(rows) + 8, margin=margin,
                      paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displaylogo": False, "displayModeBar": "hover", "scrollZoom": False})


@st.fragment
def render_firm_trends(history, row):
    """Changing the trend series should leave the firm explorer and its selected year in place."""
    view = st.segmented_control("走势指标", ["核心指标", "新质生产力四维"], default="核心指标",
                                key="firm_trend", persist_state="session", required=True, label_visibility="collapsed")
    fields = CORE if view == "核心指标" else DIMS
    if len(history) < 2:
        values = [bucket_mid(row[k]) for k in fields]
        slim_rows(fields.values(), values, COLORS[1], display=pct_to_interval,
                  hover=pct_to_plain, percentile=True, right=78, key="firm_single_year",
                  caption="当前仅有一个年度，按当年行业分位区间中点绘制。")
        return
    fig = go.Figure()
    for i, (field, name) in enumerate(fields.items()):
        fig.add_scatter(x=history.year, y=history[field].map(bucket_mid), mode="lines+markers",
                        name=name, line=dict(color=COLORS[i], width=3 if field == "nqi_pct" else 1.8),
                        customdata=history[field].map(pct_to_plain),
                        hovertemplate="%{x} 年　%{customdata}<extra>%{fullData.name}</extra>")
    fig.update_yaxes(range=[0, 100], title="分位区间中点")
    fig.update_xaxes(tickformat="d", nticks=min(6, len(history)))
    chart(fig, 344, dict(l=14, r=16, t=64, b=24))


def firm_radar(axes, profiles, key):
    """Keep the legend out of the polar domain so it can wrap without shrinking the plot."""
    fig = go.Figure()
    legend = []
    palette = [(COLORS[1], "solid"), ("#667e91", "dash"), ("#395c9c", "dot")]
    for (name, values), (color, dash) in zip(profiles, palette):
        if not any(pd.notna(values)):
            continue
        primary = dash == "solid"
        fig.add_scatterpolar(
            theta=axes + axes[:1], r=values + values[:1], name=name, mode="lines+markers",
            line=dict(color=color, width=2 if primary else 1.6, dash=dash),
            marker=dict(size=6 if primary else 4),
            fill="toself" if primary and all(pd.notna(values)) else "none", fillcolor="rgba(0,119,111,.085)",
            hovertemplate="%{theta}　%{r:.1f}<extra>%{fullData.name}</extra>")
        legend.append(f'<span class="series-{dash}">{html.escape(name)}</span>')
    fig.update_layout(
        height=322 if len(axes) == 6 else 292, showlegend=False,
        margin=dict(l=65, r=65, t=26, b=26, autoexpand=False),
        polar=dict(gridshape="linear", angularaxis=dict(rotation=90, direction="clockwise",
                   tickfont=dict(size=12), gridcolor="#dce6e9", linecolor="#dce6e9", ticks=""),
                   radialaxis=dict(range=[0, 100], angle=35, tickvals=[25, 50, 75],
                                   tickfont=dict(size=10, color="#657d8f"), gridcolor="#dce6e9",
                                   showline=False, ticks="")))
    st.plotly_chart(fig, key=key, width="stretch", theme=None,
                    config={"displayModeBar":False, "scrollZoom":False})
    st.html('<div class="firm-radar-legend">' + "".join(legend) + '</div>')


def render_firm_six(row, peer, sector_year):
    # The disclosed holding scale is mapped, and the other four axes average indicators.
    # A constant P50 ring is therefore not the median of these six displayed series.
    axes = [*DIMS.values(), "长期表述", "长期持股"]
    current = [bucket_mid(row[k]) for k in RADAR]
    if peer is None:
        displayed = sector_year[list(RADAR)].apply(lambda col: col.map(bucket_mid))
        reference = displayed.median().where(displayed.count() >= 2).tolist()
        label = "同行业中位数"
        if len(sector_year) > 1:
            st.caption(f"{int(row.year)} 年{row.sector_name}有 {len(sector_year):,} 家展示企业。"
                       "各维度按可用分位区间中点取中位数。可在页首「同业对照」指定另一家企业。")
        else:
            st.caption("该年度本行业只有这一家展示企业，暂无法比较中位数。可在页首「切换企业」选择其他年份。")
    else:
        reference = [bucket_mid(peer[k]) for k in RADAR]
        label = "对照企业"
        st.caption(f"{int(row.year)} 年同业对照　{row.anon_code} 与 {peer.anon_code}。"
                   "在页首「同业对照」取消选择即可恢复同行业中位数。")
    with st.container(key="firm_six"):
        plot, details = st.columns([.48, .52], vertical_alignment="center", gap="medium")
        with plot:
            firm_radar(axes, [(row.anon_code, current), (label if peer is None else peer.anon_code, reference)],
                       "firm_six_plot")
        with details:
            lines = []
            for axis, own, benchmark in zip(axes, current, reference):
                gap = own - benchmark
                diff = "—" if pd.isna(gap) else "持平" if gap == 0 else f"{gap:+.0f}"
                own_value = "—" if pd.isna(own) else f"{own:.0f}"
                other = "—" if pd.isna(benchmark) else f"{benchmark:.0f}"
                lines.append(f'<tr><th scope="row">{axis}</th><td>{own_value}</td><td>{other}</td><td>{diff}</td></tr>')
            st.html('<table class="firm-six-data"><thead><tr><th>维度</th><th>本企业</th>'
                    f'<th>{label}</th><th>分位差</th></tr></thead><tbody>{"".join(lines)}</tbody></table>')
            st.caption("分位差为本企业减去对照值。长期持股采用映射分位，缺少可比数据时显示「—」。")


def choose_chart_year(widget, state_key, available):
    event = st.session_state[widget]
    year = event.get("select_year") if isinstance(event, dict) else event.select_year
    if isinstance(year, int) and year in available:
        st.session_state[state_key] = year


def render_enterprise():
    df = need_data("real_desensitized_firms.csv")
    if df.empty:
        return
    state = st.session_state
    target = state.pop("diagnosis_target", None)
    if target:
        state.update(firm_mode="样本档案", firm_sector="全部", firm_quad="全部",
                     firm_code=target[0], firm_year=int(target[1]), firm_peer=None)
    state.setdefault("firm_mode", "样本档案")
    with st.container(horizontal=True, vertical_alignment="center", key="firm_tools", gap="small"):
        mode = state.firm_mode
        title = st.empty()
        if mode == "样本档案":
            with st.popover("切换企业", key="firm_filters"):
                code_box = st.container()
                year_box = st.container()
                st.caption("按行业或象限缩小可选范围")
                sub = choose_filter(st, "行业门类", df, "sector_name", "firm_sector")
                if state.get("firm_quad", "全部") not in ["全部", *sub.quadrant.unique()]:
                    state.firm_quad = "全部"
                sub = choose_filter(st, "言行象限", sub, "quadrant", "firm_quad")
                st.button("清除筛选", key="firm_clear", on_click=state.update,
                          args=(dict(firm_sector="全部", firm_quad="全部"),))
            if sub.empty:
                st.info("没有符合条件的企业，请清除筛选。")
                return
            codes = sorted(sub.anon_code.unique())
            if "firm_code" not in state:
                latest = sub[(sub.year == sub.year.max()) & (sub.quadrant == QUADRANTS[0])]
                if not latest.empty:
                    best = latest.sort_values(["nqi_pct", "anon_code"], ascending=[False, True]).iloc[0]
                    state.update(firm_code=best.anon_code, firm_year=int(best.year))
            if state.get("firm_code") not in codes:
                state.firm_code = codes[0]
            firm = code_box.selectbox("脱敏企业编号", codes, key="firm_code", persist_state="session")
            history = sub[sub.anon_code == firm].sort_values("year")
            years = sorted(history.year.astype(int).tolist(), reverse=True)
            if state.get("firm_year") not in years:
                state.firm_year = years[0]
            year = year_box.selectbox("诊断年份", years, key="firm_year", persist_state="session",
                                      format_func=lambda y: f"{y} 年")
            row = history[history.year == year].iloc[0]
            title.html(f'<h1 class="firm-heading">{html.escape(firm)} <small>{year} 年</small></h1>')
            sector_year = df[(df.year == year) & (df.ind_sector == row.ind_sector)]
            peers = sector_year[sector_year.anon_code != firm].set_index("anon_code", drop=False)
            with st.popover("同业对照", key="firm_comparison"):
                if peers.empty:
                    st.caption("这一年没有其他同行业样本。")
                    choice = None
                else:
                    if state.get("firm_peer") not in peers.index:
                        state.firm_peer = None
                    choice = st.selectbox("同年同行业企业", sorted(peers.index), index=None,
                                          key="firm_peer", persist_state="session", placeholder="输入或选择企业编号…",
                                          format_func=lambda c: f"{c}　{peers.at[c, 'quadrant']}")
                    st.button("取消对照", key="firm_unpair", on_click=state.update,
                              args=(dict(firm_peer=None),), disabled=choice is None)
            peer = peers.loc[choice] if choice is not None else None
            st.download_button("下载简报", report_markdown(row, peer), file_name=f"{firm}_{year}_诊断简报.md",
                               mime="text/markdown", on_click="ignore")
            st.button("指标自测", key="firm_sim_start",
                      on_click=state.update, args=(dict(firm_mode="指标自测"),))
        else:
            title.html('<h1 class="firm-heading">企业指标自测</h1>')
            st.button("返回样本档案", key="firm_sim_back",
                      on_click=state.update, args=(dict(firm_mode="样本档案"),))
    if mode == "指标自测":
        for key in ("firm_code", "firm_year", "firm_sector", "firm_quad", "firm_peer"):
            if key in state:
                state[key] = state[key]
        st.caption("输入八项经营和研发指标，估算行业分位及与行业前 20% 的差距。")
        render_simulator(df)
        return
    filters = [f for f in (state.firm_sector, state.firm_quad) if f != "全部"]
    if filters:
        with st.container(horizontal=True, key="firm_filter_summary", vertical_alignment="center"):
            st.caption("已筛选　" + " / ".join(filters) + "　仅展示符合条件的年份。")
            if len(history) < int(df.anon_code.eq(firm).sum()):
                st.button("查看该企业完整历史", key="firm_restore_history", type="tertiary",
                          on_click=state.update, args=(dict(firm_sector="全部", firm_quad="全部",
                                                           firm_code=firm, firm_year=int(year)),))

    location = html.escape(f"{row.province}　{row.sector_name}（{row.ind_fe_code}）　{row.ownership}")
    st.html(f'<div class="firm-place">{location}</div>')
    years_axis = list(range(int(history.year.min()), int(history.year.max())+1))
    shown = history.set_index("year").reindex(years_axis)
    keys = {"nqi_pct":"新质生产力","pci_z_pct":"耐心资本","tfp_pct":"全要素生产率",
            "rd_pct":"研发投入强度","text_display_pct":"长期表述","beh_display_pct":"长期持股", **DIMS}
    def series_of(frame):
        return [[int(bucket_mid(v)) if pd.notna(v) else None for v in frame[key]] for key in keys]
    payload = {"year":int(year), "code":firm, "labels":list(keys.values()),"years":years_axis, "available":years,
               "own":series_of(shown),"peer":choice,
               "holds":[int(x) if pd.notna(x) else None for x in shown.has_long_active_fund]}
    if choice:
        other = df[df.anon_code.eq(choice)].set_index("year").reindex(years_axis)
        payload["other"]=series_of(other.where(other.ind_sector.eq(shown.ind_sector)))
    current_result(f"{firm} 在 {year} 年的新质生产力处于{pct_to_plain(row['nqi_pct'])}。"
                   "这里显示的是该企业在同年同行业中的位置。选择其他年份或同业对照，可以继续比较。")
    with st.container(key="firm_report", gap=None):
        firm_explorer(data=payload, key="firm_history_view", width="stretch",
                      on_select_year_change=lambda: choose_chart_year("firm_history_view", "firm_year", years))
        buckets = {name:bucket_mid(row[k]) for k,name in DIMS.items() if pd.notna(row[k])}
        if len(buckets)==4:
            highest=max(buckets.values())
            lowest=min(buckets.values())
            if highest>lowest:
                high="、".join(k for k,v in buckets.items() if v==highest)
                low="、".join(k for k,v in buckets.items() if v==lowest)
                st.html(f'<p class="firm-finding">{year} 年诊断显示，新质生产力四个维度中，<b>{high}</b>的行业分位最高（{pct_to_interval(highest).rstrip("%")}），<b>{low}</b>相对较低（{pct_to_interval(lowest).rstrip("%")}）。</p>')
        with st.container(key="firm_next", horizontal=True, vertical_alignment="center", gap="small"):
            st.html('<span class="next-context">同年参照</span>')
            if row.province in mainland_provinces():
                st.button(f"查看{row.province}整体表现", key="firm_province", type="tertiary", on_click=open_view,
                          args=("宏观数据",), kwargs=dict(macro_tab="单省分析", profile_province=row.province, macro_year=int(year)))
            st.button("比较同行业企业的言行", key="firm_quadrants", type="tertiary", on_click=open_view,
                      args=("言行象限",), kwargs=dict(quad_sector=row.sector_name, quad_owner="全部", quad_year=int(year),
                                               quad_focus="全部", quad_view="散点图", quad_firm=firm))
    with st.expander("多项走势、六维对照与企业档案", key="firm_more"):
        # Switch between already rendered panels in the browser. No Python run on a tab click.
        trend, radar, detail = st.tabs(["多项走势", "六维对照", "档案与口径"], key="firm_view")
        with trend:
            render_firm_trends(history, row)
        with radar:
            render_firm_six(row, peer, sector_year)
        with detail:
            st.markdown("**企业属性**")
            st.write(diagnosis(row).split("\n\n")[0].replace(" · ", "　"))
            st.write(f"言行象限为{row.quadrant}。研究分位评级为 {research_grade(row)}。")
            st.caption("评级仅为学术分位映射。年报由企业披露，持股来自基金记录，两者无法单独证明企业动机或承诺兑现情况。")
            st.markdown("**投入持续性**")
            capex = pct_to_plain(row.capex_pers_pct, "暂无足够的滚动数据")
            smooth = pct_to_plain(row.rd_smooth_pct, "暂无足够的滚动数据")
            st.write(f"资本开支持续性为{capex}，研发平滑度为{smooth}。")
            st.markdown("**数据口径**")
            st.write("年报长期表述使用全量正式 FinBERT 评分，长期持股依据主动权益基金连续持股至少 12 个季度的记录。"
                     "综合指标采用双维 Z 等权。档案仅展示脱敏编号与分位区间，按区间中点绘图。")


PERCENTILES = (5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95)


def estimate_percentile(val, bench_row):
    cutoffs = [bench_row[f"q{p:02d}"] for p in PERCENTILES]
    low, high = cutoffs[0], cutoffs[-1]
    if val < low:
        width = max(cutoffs[1] - low, abs(low) * .05, .0001)
        return float(np.interp(val, [low - width, low], [1, 5]))
    if val > high:
        width = max(high - cutoffs[-2], abs(high) * .05, .0001)
        return float(np.interp(val, [high, high + width], [95, 99]))
    # At a tied threshold the rightmost quantile is the attainable rank.
    return float(np.interp(val, cutoffs, PERCENTILES))


def simulator_comparison(records):
    """Desktop keeps sorting and export. Compact rows keep all seven values in view."""
    with st.container(key="sim_gap_grid"):
        widths = {"维度": 94, "指标": 190, "输入值": 133, "行业 P50": 133,
                  "标杆 P80": 133, "估计分位": 92, "距 P80 差额": 174}
        data_grid(pd.DataFrame(records), column_config={
            k: st.column_config.TextColumn(width=w, alignment="left" if k in ("维度", "指标") else "right")
            for k, w in widths.items()})
    items = []
    for row in records:
        values = {k: html.escape(v) for k, v in row.items()}
        measures = "".join(f"<div><dt>{label}</dt><dd>{values[label]}</dd></div>"
                           for label in ("输入值", "估计分位", "行业 P50", "标杆 P80"))
        items.append(f'<li><div class="sim-gap-title"><span>{values["指标"]}　<small>{values["维度"]}</small></span>'
                     f'<strong><small>距 P80 差额</small> {values["距 P80 差额"]}</strong></div>'
                     f'<dl>{measures}</dl></li>')
    st.html('<ul class="sim-gap-list" aria-label="八项指标追赶表">' + "".join(items) + '</ul>')


def render_simulator(df):
    bench = need_data("industry_indicator_benchmarks.csv")
    if bench.empty:
        return
    with st.container(key="controls_sim_sector"):
        a, b = st.columns(2)
        sectors = bench.sector_name.unique().tolist()
        sector = a.selectbox("所属行业门类", sectors, index=sectors.index("制造业"))
        name = b.text_input("企业名称（仅本地展示用）", "我的诊断企业", max_chars=72)
        rows = bench[bench.sector_name == sector]
    with st.container(key="band_sim_inputs"):
        records, ranks = [], {}
        for dim, group in rows.groupby("dimension", sort=False):
            st.markdown(f"**{dim}**")
            scores = []
            for column, (_, row) in zip(st.columns(2), group.iterrows()):
                unit = row.unit
                value = column.number_input(
                    f"{row.indicator_label}（{unit}）", min_value=0., value=float(row.q50),
                    step=.01, format="%.4f", key=f"metric_{row.indicator_key}_{row.ind_sector}",
                    help=f"{row.benchmark_basis} · 本行业有效观测 {row.n_obs:,}。中位数 {row.q50:.4f}{unit}，前 20% 标杆 {row.q80:.4f}{unit}。")
                score = estimate_percentile(value, row)
                scores.append(score)
                gap = row.q80 - value
                gap_unit = "pp" if unit == "%" else unit
                records.append({"维度": dim, "指标": row.indicator_label, "输入值": f"{value:,.4f}{unit}",
                                "行业 P50": f"{row.q50:,.4f}{unit}", "标杆 P80": f"{row.q80:,.4f}{unit}",
                                "估计分位": f"P{score:.1f}", "距 P80 差额": f"+{gap:,.4f} {gap_unit}" if gap > 0 else "已达标杆"})
            ranks[dim] = float(np.mean(scores))

        left, right = st.columns(2)
        holding = left.checkbox("是否获得主动型长期机构连续持股 ≥3 年（12 季度）")
        with right.expander("可选：粘贴企业年报/战略段落，联动识别文本长期承诺"):
            body = st.text_area("年报或战略段落", max_chars=30000).strip()
    behavior = "有连续长期持股" if holding else "无连续长期持股"
    semantic = "仅测算新质生产力 8 项指标与行为维"
    if body:
        previous = st.session_state.get("benchmark_text_result")
        if previous is None or previous[0] != body:
            st.session_state.benchmark_text_result = (body, analyze_text(body))
        result = st.session_state.benchmark_text_result[1]
        probs = [r["FinBERT 概率"] for r in result["rows"] if pd.notna(r["FinBERT 概率"])]
        semantic = (f"实质性长期表述 {sum(p >= FROZEN_THRESHOLD for p in probs)} / {len(probs)} 句"
                    if probs else "文本暂无可评分句段 · " + result["message"])
    else:
        st.session_state.pop("benchmark_text_result", None)
    with st.container(key="band_sim_summary"):
        st.caption(f"{behavior} · {semantic}")
        overall = np.mean(list(ranks.values()))
        best, weak = max(ranks, key=ranks.get), min(ranks, key=ranks.get)
        equal = np.isclose(max(ranks.values()), min(ranks.values()))
        basis = f"{sector} 2022–2024 · 各指标有效观测 n={rows.n_obs.min():,}–{rows.n_obs.max():,}"
        method = "各项原值按实证门槛分段插值，同值取最高对应分位。每维两项等权，四维再等权，综合定位为描述性估计。"
        fallback = rows.loc[rows.benchmark_basis.str.contains("回退"), "indicator_label"].tolist()
        if fallback:
            method += "以下指标行业有效观测少于 30，采用全市场标尺：" + "、".join(fallback) + "。"
        st.text(name or "我的诊断企业")
        render_stat_strip([card("综合 NQI 自动定位", pct_to_plain(overall), f"估计第 {overall:.1f} 百分位"),
                           card("最强优势维度", "四维持平" if equal else best, f"第 {ranks[best]:.1f} 百分位"),
                           card("首要补短板维度", "四维持平" if equal else weak, f"第 {ranks[weak]:.1f} 百分位"),
                           card("对标基准口径", SECTOR_SHORT.get(sector, sector).replace("全市场（非金融A股）", "全市场"), basis)])
        st.caption(method)
    with st.container(key="band_sim_table"):
        table = pd.DataFrame(records)
        st.subheader("八项指标追赶表")
        st.caption("P50 为行业中位数，P80 为前 20% 门槛。百分比指标的差额以 pp（百分点）表示。")
        simulator_comparison(records)
    with st.container(key="band_sim_radar", gap="small"):
        st.subheader("企业与标杆的四维轮廓")
        profiles = [("您的企业", list(ranks.values())), ("行业中位数（50%）", [50] * 4)]
        peers = df[(df.year == df.year.max()) & (df.quadrant == QUADRANTS[0])]
        if rows.ind_sector.iloc[0] != "ALL":
            peers = peers[peers.ind_sector == rows.ind_sector.iloc[0]]
        if not peers.empty:
            label = "全市场双高样本均值" if rows.ind_sector.iloc[0] == "ALL" else "同行业双高样本均值"
            profiles.append((label, peers[list(DIMS)].mean().tolist()))
        else:
            st.caption("最新年度该行业暂无双高样本。")
        firm_radar(list(ranks), profiles, "sim_four_plot")
        targets = [r["指标"] for r in records if r["维度"] == weak and r["距 P80 差额"] != "已达标杆"]
        advice = ("优先跟踪" + "、".join(targets) + "，以上表差额设定下一期目标。" if targets
                  else "当前较弱维度的两项指标均已达前 20% 门槛，建议持续跟踪其变化。")
        st.write(advice)
        md_table = [" | ".join(table.columns), " | ".join(["---"] * len(table.columns))]
        md_table.extend(" | ".join(r.values()) for r in records)
        dimension_summary = " · ".join(f"{dim} {score:.1f}" for dim, score in ranks.items())
        report = "\n\n".join(["# 真实指标对标诊断简报", basis, method, f"综合定位：估计第 {overall:.1f} 百分位。",
                               f"四维分位：{dimension_summary}",
                               f"{behavior} · {semantic}", "\n".join(md_table), advice])
        st.download_button("导出真实指标对标诊断简报（Markdown）", report, "真实指标对标诊断简报.md", "text/markdown")


def set_example():
    st.session_state.pop("live_pair", None)
    st.session_state.pop("upload_note", None)
    choice = st.session_state.get("live_example")
    if choice in EXAMPLES:
        st.session_state["live_text"] = EXAMPLES[choice]
    st.session_state.pop("live_result", None)


def import_text():
    upload = st.session_state.live_upload
    st.session_state.pop("live_pair", None)
    st.session_state.pop("upload_note", None)
    if upload is None:
        return
    for encoding in ("utf-8-sig", "gb18030", "gbk"):
        try:
            decoded = upload.getvalue().decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        st.session_state.upload_note = "无法解码文件，请以 UTF-8 或 GB18030 保存后重试。"
        return
    st.session_state.live_text = decoded[:30000]
    st.session_state.pop("live_result", None)
    st.session_state.upload_note = "已截取前 30,000 字。" if len(decoded) > 30000 else "文件已载入，可在下方编辑。"


def disclosure_advice(hits, probs, threshold):
    advice = []
    if sum(hits.values()) >= 5 and len(probs) and probs.mean() < threshold:
        advice.append("存在宏观修辞堆砌风险。选取一句长期承诺，列出对应项目、投入金额和完成期限。")
    directions = {"战略具体性": "列明项目负责人、阶段目标和验收日期。",
                  "逆周期承诺": "说明需求下降时仍将维持的研发预算及调整条件。",
                  "风险容忍度": "说明愿意承担什么短期代价，以及希望换取什么长期收益。",
                  "绿色转型路线": "为绿色项目列出基准年、减排目标及年度测量方法。",
                  "长期价值描述": "列出受益对象、预期回报周期与后续跟踪指标。"}
    for dim, action in directions.items():
        if not hits[dim]:
            advice.append(f"{dim}未命中词典。{action}")
    if len(advice) < 2:
        supplements = ["为关键承诺附上可查证的预算或进度记录。", "下期披露实际结果与原定目标的差异。"]
        advice.extend(supplements[:2 - len(advice)])
    return advice[:4]


def _live_score_mark(probability, threshold, unlocked):
    """All positions use unrounded probabilities, including the threshold markers."""
    if pd.isna(probability):
        return ""
    tone = "above" if probability >= threshold else "below"
    trial = (f'<i class="sv-trial" style="left:{threshold:.8%}"></i>' if unlocked else "")
    detail = f"FinBERT 概率 {probability:.8f}，固定阈值 {FROZEN_THRESHOLD:.10f}"
    if unlocked:
        detail += f"，试测阈值 {threshold:.4f}"
    return (
        f'<span class="sv-reading {tone}" title="{detail}">'
        f'<span class="sv-rail" aria-hidden="true">'
        f'<i class="sv-fixed" style="left:{FROZEN_THRESHOLD:.8%}"></i>{trial}'
        f'<i class="sv-mark" style="left:{probability:.8%}"></i></span>'
        f'<span class="sv-value">{probability:.4f}</span></span>'
    )


def _live_sentence_html(row, threshold, unlocked, reading=None, single=False):
    sequence = int(row["序号"])
    source = str(row["句段文本"])
    text = f'<p class="sv-source">{html.escape(source)}</p>'
    if len(source) > 180:
        text = (
            '<details class="sv-long"><summary>'
            f'<span class="sv-preview">{html.escape(source[:112])}…</span>'
            f'<span class="sv-open">展开原句（{len(source):,} 字）</span>'
            '<span class="sv-close">收起原句</span></summary>' + text + '</details>'
        )
    p = row["FinBERT 概率"]
    tone = "none" if pd.isna(p) else ("above" if p >= threshold else "below")
    verdict = html.escape(str(row["真伪判定"])) if pd.isna(p) else ("偏真耐心" if p >= threshold else "偏假耐心")
    hint = ""
    if reading and reading.flag:
        verdict = SHORT[reading.flag]
        tone = "review"
        if not single:
            hint = f'<div class="sv-reason">{html.escape(reading.reason)}</div>'
    dimensions = html.escape(str(row["词典命中维度"])) if row["词典命中次数"] else ""
    return (
        f'<li class="sv-item"><span class="sv-index">{sequence:02d}</span>'
        f'<div class="sv-body">{text}'
        f'<div class="sv-meta"><span class="sv-note"><span class="{tone}">{verdict}</span>'
        f'<span class="sv-dims">{" · " if dimensions else ""}{dimensions}</span></span>'
        f'{_live_score_mark(p, threshold, unlocked)}</div>{hint}</div></li>'
    )


def _live_dictionary_html(hits):
    largest = max(1, *hits.values())
    lines = []
    for name, count in hits.items():
        point = f'<i class="sv-mark" style="left:{count/largest:.6%}"></i>' if count else ""
        lines.append(
            f'<li><span>{html.escape(str(name))}</span>'
            f'<span class="sv-rail" aria-hidden="true">{point}</span><span>{int(count):,} 次</span></li>'
        )
    return '<ul class="sv-dictionary">' + "".join(lines) + '</ul>'


def reading_results(sources, probs, threshold):
    """Use the same sentence indices for headlines, evidence, exports and examples."""
    readings = {i: review_sentence(sources[i], p, threshold) for i, p in probs.items()}
    flags = pd.Series([readings[i].flag for i in probs.index], index=probs.index, dtype=str)
    return readings, flags


def passage_verdict(probs, threshold, flags):
    """Reader-facing summary. A flag does not re-label a scored observation."""
    if probs.empty:
        return "未能判断", "neutral"
    if len(probs)==1 and flags.iloc[0]:
        return HEADLINES[flags.iloc[0]], "review"
    n = int(((probs >= threshold) & flags.eq("")).sum())
    negative = int(((probs < threshold) & flags.eq("")).sum())
    if len(probs)==n+negative and n==negative:
        return "两类表述各占一半", "neutral"
    if n*2 > len(probs):
        return "偏「真耐心」", "positive"
    if negative*2 > len(probs):
        return "偏「假耐心」", "negative"
    return "暂难判断，需复核", "review"


def threshold_note():
    with st.expander("判定线为什么是 0.1478？"):
        st.write(METHOD)
        st.write(TRADEOFF)
        st.caption("验证样本来自 232 家企业的 294 份年报。按公司划分训练、验证和测试集。"
                   "这一数值只适用于本项目的模型和样本，不能当作行业标准。")
        st.caption("“待核”是页面的辅助提示。模型结合前后文评分，页面另用文字规则检查原句是否只有意愿、是否缺少行动依据，"
                   "并提示研究线与 0.5 对照线的分歧。提示可能漏判或误判，复核时只参考同一事项的相邻原文。原始分类和年度均分不变。")


def single_sentence_hint(source, positive):
    """Reading prompts, independent of the classifier. Never reinterpret them as model features."""
    term = re.search(r"(?:未来|今后|接下来|连续|至少|为期|到|截至|至)?[零一二三四五六七八九十百两\d]{1,5}(?:个)?(?:年|季度|月)",source)
    amount = re.search(r"(?:[零一二三四五六七八九十百两\d.]+)[万亿千百]*元|[\d.]+\s*[%％]",source)
    project = re.search(r"研发|生产线|试验线|[厂车]房|车间|产线|项目|实验室|基地|设备|系统|技术改造|工程",source)
    if not positive:
        return "这句话没有被识别为实质性的长期承诺。可以再查年报里是否写明了具体项目、投入期限和预算。"
    if term and not amount and not project:
        return f"原文明确了“{term.group()}”这个期限，但具体目标还不清楚。可结合相邻原文再看准备投向哪些项目、达到什么目标。"
    if term and amount:
        return f"原文同时出现了“{term.group()}”和“{amount.group()}”。可在后续年报中核对相应的投入和进度。"
    if amount:
        return f"原文提到了“{amount.group()}”。建议核实这项数字对应的项目、执行期限和实际支出。"
    if term:
        return f"原文提到了“{term.group()}”。可以进一步核对项目预算和后续实施进度。"
    return "模型把这句话归入实质性长期表述。还需查阅具体项目、预算和执行记录，核实投入是否持续。"


def show_text_result(result, threshold, unlocked):
    if not result["rows"]:
        st.warning("过滤少于 6 字的残片后，无可分析句段。")
        return
    table = pd.DataFrame(result["rows"])
    table["FinBERT 概率"] = pd.to_numeric(table["FinBERT 概率"], errors="coerce")
    probs = table["FinBERT 概率"].dropna()
    hits = sum(result["hits"].values())
    readings, flags = reading_results(table["句段文本"], probs, threshold)
    conclusion, tone = passage_verdict(probs, threshold, flags)
    single = len(table)==1 and not probs.empty
    label = "试测判定线" if unlocked else "固定判定线"
    scores = ""
    caution = "判定只针对文字。分数不代表企业兑现承诺的概率，也不能据此认定企业造假。"
    if not probs.empty:
        reached = probs >= threshold
        table.loc[probs.index, "真伪判定"] = np.where(
            reached, "实质性长期表述", "常规 / 未充分呈现长期表述")
        positive, negative = int((reached & flags.eq("")).sum()), int((~reached & flags.eq("")).sum())
        review = int(flags.ne("").sum())
        if single:
            p = float(probs.iloc[0])
            reading = readings[probs.index[0]]
            explanation = reading.reason or single_sentence_hint(str(table.iloc[0]["句段文本"]), bool(positive))
            if reading.flag and p >= .5:
                caution = "高分只代表模型倾向。请结合同一事项的前后文复核，不能据此认定企业已兑现承诺。"
            scores = score_message(p, threshold, unlocked)
        else:
            explanation = f"已评分的 {len(probs):,} 句中，{positive:,} 句偏真耐心，{negative:,} 句偏假耐心"
            explanation += f"，{review:,} 句待核。" if review else "。"
            if hits >= 5 and probs.mean() < threshold:
                explanation += "关键词出现较多，但平均得分低于判定线，存在口号化倾向。"
            if len(probs) != len(table):
                explanation += f'另有 {len(table)-len(probs):,} 句过长，未计入统计。'
            scores = f"FinBERT 平均得分 {probs.mean():.4f}　·　逐句{label} {threshold:.4f}"
        current_result(f"这段文字{conclusion}。{explanation}{scores}。{caution}")
    else:
        caution = ""
        explanation = (f"去重后共 {len(table):,} 句，均超过模型长度限制。请拆分长句后重试。"
                       if result["mode"] == "finbert" else
                       "本次仅完成本地词典扫描，无法判断真伪。请检查模型文件或稍后重试。")
        current_result(explanation)

    with st.container(key="live_results", gap=None):
        st.html(f'<header class="sv-heading" aria-live="polite"><div class="reading-kicker">文本解读</div>'
                f'<h2 class="verdict {tone}">{conclusion}</h2>'
                f'<p class="verdict-hint">{html.escape(explanation)}</p>'
                f'<div class="verdict-score">{scores}</div>'
                f'<div class="verdict-limit">{caution}</div></header>')


        if single and reading.example:
            with st.expander("怎样写才更具体？"):
                st.caption("以下是虚构示例，仅用于对照。")
                st.write(reading.example)
                st.caption("只采用有事实依据的安排。请勿把示例里的预算、期限或承诺当作企业已披露的信息。")
        if not probs.empty:
            threshold_note()
        panel = st.expander("查看原句和判定依据") if single else st.container(gap=None)
        with panel:
            per_page = 8
            page = 1
            if len(table) > per_page:
                # Reset for a new document. Keep the selected page on threshold changes.
                identity = hashlib.sha256("\0".join(table["句段文本"]).encode("utf-8")).digest()
                if st.session_state.get("_live_review_source") != identity:
                    st.session_state["_live_review_source"] = identity
                    st.session_state.pop("live_review_page", None)
                pages = (len(table) + per_page - 1) // per_page
                page = st.pagination(pages, max_visible_pages=5, key="live_review_page")
            first = (page - 1) * per_page
            rows = table.iloc[first:first + per_page].to_dict("records")
            items = "".join(_live_sentence_html(row, threshold, unlocked, readings.get(i), single)
                            for i, row in enumerate(rows, start=first))
            st.html(f'<ol class="sv-lines" start="{first+1}" aria-label="逐句判定">{items}</ol>')

            if single:
                st.caption(f"按{label} {threshold:.4f}，模型将原句归为「{table.iloc[0]['真伪判定']}」。这项二分类结果可能误判。")
                st.caption("圆点代表模型得分，竖线为判定线。模型把达到判定线的句子归为实质性长期表述。")
        with st.expander(f"词典命中 · {hits:,} 次"):
            if hits:
                st.html(_live_dictionary_html(result["hits"]))
                st.caption("按全文累计，包括重复句。每条线从 0 到本次最高命中数，未命中时不显示圆点。")
            else:
                st.caption("没有匹配到词典里的固定用语。FinBERT 会结合上下文独立评分，词典命中次数不决定模型分类。")
                st.html('<details class="sv-zero"><summary>查看五个维度</summary>'+_live_dictionary_html(result["hits"])+'</details>')
        with st.expander("披露建议与明细下载"):
            tips = disclosure_advice(result["hits"], probs, threshold)
            if single and reading.flag:
                tips = [reading.reason, "先核对上下文是否在谈同一事项，再确认有无具体承诺。"]
            st.html('<ul class="sv-advice">' + "".join(f"<li>{html.escape(t)}</li>" for t in tips) + "</ul>")
            if not probs.empty:
                st.caption("真耐心指实质性长期表述。假耐心指口号或没有充分体现长期投入的表述。句段按未舍入的分数与阈值比较。")
                st.caption(f"{len(probs)} 个有效句段有 {int(reached.sum())} 句达到{label}。真伪判定列记录模型分类，页面解读和复核原因另列。")
                if len(probs)>1:
                    st.caption("页面按已评分句子中超过一半的倾向概括，待核句单列。段落解读不参与年度得分计算。")
                if unlocked:
                    st.caption(f"本次试测阈值为 {threshold:.4f}，原模型固定阈值为 {FROZEN_THRESHOLD:.10f}。")
            summary = table[["序号", "FinBERT 概率", "真伪判定", "词典命中维度", "词典命中次数"]].copy()
            summary["阅读提示"] = "未评分"
            summary["复核原因"] = ""
            for i, item in readings.items():
                summary.at[i,"阅读提示"] = SHORT[item.flag] if item.flag else ("偏真耐心" if reached.at[i] else "偏假耐心")
                if item.flag:
                    summary.at[i,"复核原因"] = item.reason
            summary = summary[["序号", "阅读提示", "FinBERT 概率", "真伪判定", "复核原因", "词典命中维度", "词典命中次数"]]
            if unlocked:
                summary["固定线原始分类"] = [row["真伪判定"] for row in result["rows"]]
                summary["试测判定线"] = threshold
            summary["FinBERT 概率"] = summary["FinBERT 概率"].round(4)
            csv_download("导出逐句诊断明细（CSV）", "逐句诊断.csv", summary)
            data_grid(summary, column_config={
                "FinBERT 概率": st.column_config.NumberColumn(format="%.4f")})


def intro_reading(body, examples):
    hints = (
        ("未来五年", "20亿元", "投入期限和预算都能核对", "可以查下一份年报，看研发支出是否跟上计划。"),
        ("长期主义", "长期价值", "提到长期，也要看怎么做", "这句话还没交代具体项目、期限或预算。词典能找到关键词，模型还会判断语境。"),
        ("未来三年", "15亿元", "同一段话，具体程度也会不同", "对比这句和开头的原则表态，看看模型如何分别判断。"),
    )
    for source, (first, second, lead, note) in zip(examples.values(), hints):
        if body.strip() != source:
            continue
        excerpt = next(s for s in source.split("。") if first in s and second in s)
        quote = html.escape(excerpt).replace(first, f"<mark>{first}</mark>").replace(second, f"<mark>{second}</mark>")
        st.html(f'<section class="reading-example"><div class="reading-kicker">示例导读</div>'
                f'<h2>{lead}</h2><blockquote>“{quote}。”</blockquote><p>{note}</p></section>')
        break
    else:
        st.html('<section class="reading-example"><div class="reading-kicker">读一段年报</div>'
                '<h2>这段话有没有写清长期投入？</h2>'
                '<p>粘贴或导入年报原文，点击「逐句分析」。系统会跳过重复句和不足 6 字的短句。</p></section>')
    st.html('<div class="reading-tip">点击「逐句分析」查看得分和承诺依据。即使得分较高，也请核对企业具体承诺了什么。</div>')


def compare_examples(results, threshold):
    samples = list(results.values())
    names = ["具体投入", "原则表态"]
    lines = []
    for item in samples:
        values = pd.Series([row["FinBERT 概率"] for row in item["rows"]], dtype=float).dropna()
        _, flags = reading_results([row["句段文本"] for row in item["rows"]], values, threshold)
        lines.append([passage_verdict(values,threshold,flags)[0], f"{values.mean():.4f}" if len(values) else "未评分",
                      f"{int((values >= threshold).sum())} / {len(values)}" if len(values) else "未评分",
                      f'{sum(item["hits"].values())} 次'])
    rows = "".join(f'<tr><th scope="row">{kind}</th><td>{lines[0][i]}</td><td>{lines[1][i]}</td></tr>'
                   for i,kind in enumerate(["页面解读","FinBERT 平均得分","模型过线 / 已评分","词典命中"]))
    current_result(f"具体投入示例的判定为{lines[0][0]}，原则表态示例的判定为{lines[1][0]}。"
                   "判定只针对文字。词典只统计关键词，模型会结合上下文判断每一句。")
    st.html(f'<div class="reading-example"><div class="reading-kicker">两段示例对照</div>'
            f'<h2>具体投入与原则表态的识别结果</h2>'
            f'<table class="pair-scores"><thead><tr><th>指标</th><th>{names[0]}</th><th>{names[1]}</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div>')
    if any(item["mode"] != "finbert" for item in samples):
        st.caption("没有获得模型评分的示例仅显示词典命中次数。")
    else:
        st.caption(f"模型按 {threshold:.4f} 计算过线句数。页面解读将需要复核的句子单列，词典命中次数不参与分类。")
    with st.expander("核对两段示例原文"):
        for title, text in zip(names, EXAMPLES.values()):
            st.markdown(f"**{title}**")
            st.write(text)


def render_live():
    example_run = st.session_state.pop("_verdict_demo",False)
    with st.container(key="reading_desk", gap=None):
        editor, output = st.columns([.448,.552], gap=None)
    with editor, st.container(key="controls_live_text", gap="small"):
        st.session_state.setdefault("live_text", next(iter(EXAMPLES.values())))
        if st.session_state.get("live_example") not in EXAMPLES or EXAMPLES[st.session_state.live_example] != st.session_state.live_text:
            st.session_state.live_example=next((name for name,body in EXAMPLES.items() if st.session_state.live_text==body), None)
        with st.container(horizontal=True, vertical_alignment="center", key="text_menu", gap=None):
            names = dict(zip(EXAMPLES, ["具体投入", "原则表态", "混合表述"]))
            st.segmented_control("示例", list(EXAMPLES), default=None, required=False,
                format_func=lambda n:names[n], key="live_example", persist_state="session",
                on_change=set_example, label_visibility="collapsed")
            with st.popover("导入文件", key="text_import"):
                st.file_uploader("选择 TXT 或 Markdown 文件", type=["txt","md"], key="live_upload", on_change=import_text)
        if st.session_state.get("upload_note"):
            st.caption(st.session_state.upload_note)
        body = st.text_area("年报或战略文本", label_visibility="collapsed", key="live_text",
                            persist_state="session", height=234, placeholder="粘贴要分析的年报段落…", max_chars=30000)
        with st.container(horizontal=True,vertical_alignment="center",key="text_actions",gap="small"):
            run = st.button("逐句分析",type="primary",key="live_run")
            compare = st.button("对比两段示例",key="live_compare")
            with st.popover("判定阈值",key="threshold_options"):
                st.caption(f"模型固定阈值为 {FROZEN_THRESHOLD:.4f}。修改后仅影响本页的判定。")
                unlocked = st.checkbox("试用其他阈值（0.05–0.50）",key="live_trial",persist_state="session")
                threshold = st.slider("试测阈值",0.05,0.50,round(FROZEN_THRESHOLD,4),0.0001,
                                      format="%.4f",key="live_limit",persist_state="session") if unlocked else FROZEN_THRESHOLD
        if unlocked:
            st.caption(f"当前使用试测阈值 {threshold:.4f}。")
        st.html('<p class="live-disclaimer">可粘贴年报原文。示例为演示编写，FinBERT 仅在本机运行。</p>')
    with output, st.container(key="reading_result", gap="small"):
        if (run or compare) and not example_run and st.query_params.get("example") in TEXT_SAMPLES:
            del st.query_params["example"]
        if run or example_run:
            st.session_state.pop("live_pair",None)
            if not body.strip():
                st.session_state.pop("live_result",None)
                st.warning("请输入至少一个 6 字及以上的句段。")
                return
            with st.spinner("正在逐句分析，首次载入模型需要一些时间…"):
                st.session_state.live_result = (body, analyze_text(body))
        if compare:
            st.session_state.pop("live_result",None)
            with st.spinner("正在比较两段示例…"):
                st.session_state.live_pair = {name: analyze_text(EXAMPLES[name]) for name in list(EXAMPLES)[:2]}
        if "live_pair" in st.session_state:
            compare_examples(st.session_state.live_pair,threshold)
            return
        saved = st.session_state.get("live_result")
        if not saved:
            intro_reading(body,EXAMPLES)
        elif saved[0] != body:
            st.info("文本已修改，请重新运行以更新诊断。")
        else:
            show_text_result(saved[1],threshold,unlocked)


def scatter_fraction(code, axis):
    digest = hashlib.sha256(f"{axis}/{code}".encode()).digest()
    return int.from_bytes(digest[:4], "big") / (2**32 - 1)


quadrant_chart = st.components.v2.component(
    "research_quadrant_chart",
    html='<div id="quadrant-chart"></div>',
    css=(APP_DIR / "quadrant_chart.css").read_text(encoding="utf-8-sig"),
    js=(APP_DIR / "quadrant_chart.js").read_text(encoding="utf-8-sig"),
)


def quadrant_scatter(sub, shares, focused):
    points = sub[["anon_code", "sector_name", "province", "quadrant"]].copy()
    # Position each dot inside its disclosed decile and holding category only.
    points["decile"] = sub.text_display_pct.map(bucket_mid)
    points["held"] = sub.has_long_active_fund.eq(1)
    points["holding"] = "未见连续 12 季持股"
    held = points.held
    if held.any():
        points.loc[held,"holding"] = sub.loc[held,"beh_display_pct"].map(
            lambda value: f"连续持股至少 12 季（展示分位 {pct_to_interval(value)}）")
    for (centre, positive), block in points.groupby(["decile","held"]):
        order=block.sort_values("anon_code").index
        # Each row holds five businesses, read outward from the centre line.
        for k, idx in enumerate(order):
            r,c=divmod(k,5)
            size=min(len(order)-r*5,5)
            points.loc[idx,"x"]=centre+(c-(size-1)*.5)*1.4+(r%2-.5)*.64
            points.loc[idx,"y"]=54+(1 if positive else -1)*(4.5+r*3.14)


    for field in ("text_display_pct", "nqi_pct", "tfp_pct"):
        points[field] = sub[field].map(pct_to_plain)

    points["group"] = points.quadrant.map({name: i for i,name in enumerate(QUADRANTS)})
    fields = ["anon_code", "sector_name", "province", "text_display_pct", "holding",
              "nqi_pct", "tfp_pct", "x", "y", "group"]
    return {
        "points": points[fields].sort_values(["y","x"], ascending=[False,True]).to_dict("records"),
        "groups": [dict(label=QUAD_SHORT[i], color=QUAD_COLORS[q],
                        count=int((points.quadrant == q).sum()), share=f"{shares[q]:.1f}%",
                        muted=focused is not None and q != focused)
                   for i, q in enumerate(QUADRANTS)],
    }


QUAD_SHORT = ["高表述，有长期持股", "高表述，未见长期持股", "低表述，有长期持股", "低表述，未见长期持股"]


def open_quadrant_firm():
    st.session_state.diagnosis_target = st.session_state.quad_firm, int(st.session_state.quad_year)
    go_page("企业诊断")


def render_quadrants():
    df = need_data("real_desensitized_firms.csv")
    if df.empty:
        return
    with st.container(key="atlas",gap="small"):
        with st.container(horizontal=True, key="toolbar", vertical_alignment="center", gap="small"):
            title = st.empty()
            year = st.selectbox("年份", sorted(df.year.unique(), reverse=True), key="quad_year", persist_state="session",
                                format_func=lambda y:f"{y} 年", width=112, label_visibility="collapsed")
            sub = df[df.year == year]
            with st.popover("筛选", key="quad_more"):
                sub = choose_filter(st, "行业门类", sub, "sector_name", "quad_sector")
                sub = choose_filter(st, "产权性质", sub, "ownership", "quad_owner")
                view = st.radio("图形", ["散点图", "密度图"], horizontal=True, key="quad_view", persist_state="session")
                if view == "散点图":
                    focus = st.selectbox("突出显示", ["全部", *QUAD_SHORT], key="quad_focus", persist_state="session")
                else:
                    focus = "全部"
                st.button("恢复默认条件", on_click=st.session_state.update, args=(
                    dict(quad_sector="全部",quad_owner="全部",quad_view="散点图",quad_focus="全部"),), key="quad_reset")
            find_firm = st.popover("查找企业", key="quad_find")
            with st.popover("读图说明", key="quad_legend"):
                st.html('<span class="legend-popover-marker" hidden></span>')
                st.markdown("**横向看年报表述**")
                st.write("FinBERT 对年报长期表述评分。达到同年同行第 60 百分位的企业归入高分组。")
                st.markdown("**纵向看持股记录**")
                st.write("上方代表观察到主动权益基金连续持股至少 12 个季度，下方代表未观察到这一记录。图中各组占比均以当年筛选后可定位的企业为分母。")
                st.write("每列对应一个十分位区间，组内点位仅用于避让重叠，不代表具体得分。密度图按两个维度的展示分位统计数量。")
                st.caption("基金持股与企业表述来自不同主体。两者的组合无法单独证明承诺是否兑现。")
        filters = [v for v in (st.session_state.quad_sector,st.session_state.quad_owner,focus) if v != "全部"]
        if filters:
            st.caption("当前筛选　" + "　/　".join(filters))
        located = sub.quadrant.isin(QUADRANTS) & sub.text_display_pct.notna()
        excluded = int((~located).sum())
        sub = sub[located]
        if sub.empty:
            st.info("当前范围没有能同时定位两项指标的企业。请更换年份或放宽筛选。")
            return
        summary = sub.groupby("quadrant").agg(企业数=("anon_code","nunique"),
            平均NQI分位=("nqi_pct","mean"), 平均TFP分位=("tfp_pct","mean")).reindex(QUADRANTS)
        summary["企业数"] = summary["企业数"].fillna(0).astype(int)
        total = int(summary["企业数"].sum())
        summary["企业占比"] = summary["企业数"] / total * 100
        title.html('<h1 class="atlas-title">年报长期表述与基金持股</h1>')
        with st.container(key="quadrant_panel", gap=None):
            strong = int(summary["企业数"].iloc[:2].sum())
            matched = int(summary["企业数"].iloc[0])
            if strong:
                current_result(f"{year} 年当前样本有 {total:,} 家企业。年报长期表述高分组有 {strong:,} 家，其中 {matched:,} 家有主动基金连续持股满三年。"
                               f"它们占高分组的 {matched/strong:.1%}，占全部展示样本的 {matched/total:.1%}。")
                st.html(f'<div class="atlas-stat">样本 {total:,} 家　<span>长期表述高分组 {strong:,} 家，其中 <b>{matched:,} 家</b>有基金连续持股满 12 个季度，占高分组的 <b>{matched/strong:.1%}</b>。</span></div>')
            else:
                st.caption(f"样本 {total} 家，当前范围内没有长期表述高分企业。")
            if view == "密度图":
                chart(density(sub.text_display_pct.map(pct_to_interval), sub.beh_display_pct.map(pct_to_interval),
                              "年报长期表述分位", "持股维度展示分位"),361,dict(t=10,l=2,b=16,r=2))
                st.caption("每格数字为企业数，颜色越深，企业越集中。")
            else:
                focused = None if focus=="全部" else QUADRANTS[QUAD_SHORT.index(focus)]
                plot = quadrant_scatter(sub, summary["企业占比"], focused)
                widget = f"scatter_{year}_{hashlib.sha256(repr(filters).encode()).hexdigest()[:12]}"
                event = quadrant_chart(data=plot, key=widget, width="stretch", on_firm_change=lambda: None)
                if isinstance(event.firm, str) and event.firm in sub.anon_code.values:
                    st.session_state.quad_firm = event.firm
                    open_quadrant_firm()
                    st.rerun()
                st.html(f'<div class="plot-note"><span>每点一家企业，每列一个十分位区间。占比以 {total:,} 家为基数。</span><b>点击圆点查看企业诊断，也可用上方「查找企业」定位。</b></div>')
    if excluded:
        st.caption(f"另有 {excluded} 家企业缺少完整评分。")
    with find_firm:
        choices = sub.set_index("anon_code").sort_index()
        if st.session_state.get("quad_firm") not in choices.index:
            st.session_state.quad_firm = choices.index[0]
        st.selectbox("输入脱敏编号或行业", choices.index, key="quad_firm", persist_state="session",
            format_func=lambda c:f"{c}　{choices.at[c,'sector_name']}　{choices.at[c,'province']}")
        st.button("查看诊断",width="stretch",type="primary", on_click=open_quadrant_firm)


    with st.expander("四组企业的生产力对比"):
        one,two = st.columns(2)
        with one:
            render_quadrant_outcome(summary.reset_index(), "NQI", "新质生产力平均分位")
        with two:
            render_quadrant_outcome(summary.reset_index(), "TFP", "全要素生产率平均分位")
        table = summary.rename(columns={"企业占比":"企业占比（%）","平均NQI分位":"NQI 平均分位","平均TFP分位":"TFP 平均分位"})
        table.index = pd.Index(QUAD_SHORT,name="分组")
        data_grid(table.round(1).reset_index(), column_config={
            name: st.column_config.NumberColumn(format="%.1f")
            for name in ["NQI 平均分位","TFP 平均分位","企业占比（%）"]})
        st.caption("各组分位按可用观测取平均，组间差异仅供描述性比较。")


def render_quadrant_outcome(summary, metric, title):
    field = f"平均{metric}分位"
    means = summary.set_index("quadrant")[field]
    leaders, baseline = QUADRANTS[0], QUADRANTS[3]
    pair = means.loc[[leaders, baseline]].round(1)
    missing = [q.partition("（")[0] for q in pair.index[pair.isna()]]
    st.subheader(title)
    if missing:
        st.caption(f"{'、'.join(missing)}缺少有效 {metric} 观测，暂无法比较两组平均分位。")
    else:
        high, regular = pair[leaders], pair[baseline]
        gap = high - regular
        if gap == 0:
            st.caption(f"实质性耐心型与常规均衡型的平均分位均为 {high:.1f}。")
        else:
            direction = "高" if gap > 0 else "低"
            st.caption(f"实质性耐心型平均分位 {high:.1f}，比常规均衡型（{regular:.1f}）{direction} {abs(gap):.1f} 个分位。")

    names = [q.partition("（")[0] for q in means.index]
    slim_rows(names, means.round(1), [QUAD_COLORS[q] for q in means.index],
              display=lambda v: f"{v:.1f}", hover=lambda v: f"平均分位 {v:.1f}",
              percentile=True, right=52, key=f"quad_outcome_{metric}")


def weighted_macro_mean(frame, metric, groups):
    weight = "finbert_n" if metric == "finbert_text_mean" else "n_firms"
    valid = frame.loc[frame[metric].notna() & frame[weight].gt(0)]
    sums = valid.assign(total=valid[metric] * valid[weight]).groupby(groups)[["total", weight]].sum()
    return sums.total.div(sums[weight]).rename(metric)


MACRO_COLUMNS = {"year": "年份", "province": "省份", "region": "区域", "sector_name": "行业",
                 "n_firms": "样本数", "nqi_mean": "NQI 均值", "tfp_mean": "LP-TFP",
                 "rd_mean": "研发强度", "long_fund_rate": "长期基金覆盖", "iur_rate": "产学研覆盖",
                 "finbert_text_mean": "FinBERT 耐心文本均值", "finbert_n": "FinBERT 有效公司年数"}
RATE_FIELDS = ["rd_mean", "long_fund_rate", "iur_rate"]
PROFILE_METRICS = {"nqi_mean": "NQI 均值", "tfp_mean": "LP-TFP 均值", "rd_mean": "研发投入强度",
                   "long_fund_rate": "长期主动资金覆盖率", "iur_rate": "产学研合作覆盖率",
                   "finbert_text_mean": "FinBERT 耐心文本均值"}


def macro_frames(df):
    df = df.copy()
    df[RATE_FIELDS] *= 100
    mainland = df[(df.level == "province") & df.region.isin(["东部", "中部", "西部", "东北"])]
    fields = ["n_firms", "nqi_mean", "tfp_mean", *RATE_FIELDS, "finbert_text_mean", "finbert_n"]
    sectors = df.loc[df.level == "sector"].dropna(subset=["sector_name"])
    return mainland[["year", "province", "region", *fields]], sectors[["year", "sector_name", *fields]]


def csv_download(label, filename, frame):
    payload = frame.to_csv(index=False, float_format="%.4f").encode("utf-8-sig")
    st.download_button(label, payload, filename, "text/csv", on_click="ignore")


def separate_bar_labels(fig, gap=12):
    """Keep a fixed pixel gap when labels or the chart width change."""
    if hasattr(fig.layout.yaxis, "ticklabelstandoff"):
        fig.update_yaxes(ticklabelstandoff=gap)
    else:  # Compatibility with Plotly 5.22.
        fig.update_yaxes(ticks="outside", ticklen=gap, tickcolor="rgba(0,0,0,0)")


def macro_year_ticks(fig, years):
    first, last = int(years.min()), int(years.max())
    # Both endpoints must remain visible, including on phone-width plots.
    ticks = sorted(set(range(first, last - 1, 3)) | {first, last})
    fig.update_xaxes(tickmode="array", tickvals=ticks, tickformat="d", tickangle=0,
                     range=[first-.3, last+.3], automargin=True)


def render_comparison(mainland, sectors, metric, title):
    with st.container(key="controls_macro_comparison"):
        by_province = st.radio("比较范围", ["按省市对比", "按行业门类对比"], horizontal=True) == "按省市对比"
        frame, group, limit = (mainland, "province", 5) if by_province else (sectors, "sector_name", 4)
        defaults = ["福建省", "广东省", "浙江省", "上海市"] if by_province else ["制造业", "信息传输、软件和信息技术服务业", "科学研究和技术服务业"]
        choices = sorted(frame[group].unique())
        selected = st.multiselect(f"选择 2–{limit} 个{MACRO_COLUMNS[group]}", choices,
                                  default=[item for item in defaults if item in choices], max_selections=limit)
    if len(selected) < 2:
        st.caption("请选择至少两项以比较走势。")
        return
    series = frame.loc[frame[group].isin(selected), ["year", group, metric]].sort_values([group, "year"])
    series = series.rename(columns={"year": "年份", group: MACRO_COLUMNS[group], metric: title})
    with st.container(key="band_macro_comparison"):
        st.subheader("十年趋势自由对比")
        fig = px.line(series, x="年份", y=title, color=MACRO_COLUMNS[group], markers=True)
        macro_year_ticks(fig, series["年份"])
        valid = series[title].dropna()
        if not valid.empty:
            low, high = float(valid.min()), float(valid.max())
            pad = (high-low)*.1 if high > low else max(abs(low)*.05, .001)
            fig.update_yaxes(range=[low-pad, high+pad], automargin=True)
        chart(fig, 350)
        csv_download("下载对比曲线数据（CSV）", "十年对比曲线.csv", series)


def national_macro_means(mainland):
    return pd.concat([weighted_macro_mean(mainland, field, ["year"]) for field in PROFILE_METRICS], axis=1)


def province_value(field, value, change=False):
    if pd.isna(value):
        return "暂无数据"
    if field in RATE_FIELDS:
        return f"{value:+.2f} 个百分点" if change else f"{value:.2f}%"
    return f"{value:+.4f}" if change else f"{value:.4f}"


@st.cache_data(show_spinner=False)
def mainland_provinces():
    raw = load_csv("real_macro_landscape.csv")
    return set(macro_frames(raw)[0].province) if not raw.empty else set()


def render_province_profile(mainland, national, year, metric, title):
    snapshot = mainland[mainland.year == year].set_index("province")
    choices = sorted(snapshot.index)
    with st.container(key="controls_macro_profile"):
        if st.session_state.get("profile_province") not in choices:
            st.session_state.profile_province = "福建省" if "福建省" in choices else choices[0]
        province = st.selectbox("选择省市", choices,
                                key="profile_province", width=300, persist_state="session")
    history = mainland[mainland.province == province].set_index("year").sort_index()
    current = history.loc[year]
    current_result(f"{year} 年，{province}展示样本中有 {int(current.n_firms):,} 家企业。"
                   f"{title}为 {province_value(metric,current[metric])}，同期内地加权均值为 "
                   f"{province_value(metric,national.at[year,metric])}。")
    fields = list(PROFILE_METRICS)
    ranks = snapshot[fields].rank(ascending=False, method="min").loc[province]
    rank_labels = {f: f"第 {int(ranks[f])} / {len(choices)} 名" if pd.notna(ranks[f]) else "暂无排名"
                   for f in fields}
    with st.container(key="band_macro_profile_summary"):
        st.subheader(f"{province} · {year} 年省情")
        cards = [card("上市公司覆盖数", f"{int(current.n_firms):,} 家", f"所属区域 · {current.region}")]
        featured = list(dict.fromkeys([metric, "nqi_mean", "long_fund_rate", "iur_rate"]))[:3]
        cards.extend(card(PROFILE_METRICS[f], province_value(f, current[f]), rank_labels[f]) for f in featured)
        render_stat_strip(cards)

    benchmark = national.loc[year]
    deviations = (current[fields] - benchmark).div(benchmark.where(benchmark != 0)).mul(100).dropna()
    with st.container(key="band_macro_profile_charts"):
        left, right = st.columns(2)
        with left:
            st.subheader("相对全国均值偏离（%）")
            slim_rows([PROFILE_METRICS[f] for f in deviations.index], deviations,
                      [COLORS[1] if v >= 0 else "#708DA0" for v in deviations],
                      display=lambda v: f"{v:+.1f}%", hover=lambda v: f"相对全国均值 {v:+.2f}%",
                      row_px=44, signed=True, right=78)
        with right:
            st.subheader(f"{province} vs 全国均值走势")
            fig = go.Figure()
            for name, series, color in [(province, history[metric], "#172F49"), ("全国均值", national[metric], "#00776F")]:
                fig.add_scatter(x=series.index, y=series, mode="lines+markers", name=name, line_color=color)
            fig.update_xaxes(dtick=1)
            fig.update_yaxes(title=title, automargin=True)
            chart(fig, 320)

    table = pd.DataFrame([{"核心指标": label, "本省数值": province_value(f, current[f]),
                           "全国均值": province_value(f, benchmark[f]), "全国排名": rank_labels[f],
                           "较 2015 年变化": province_value(f, current[f] - history[f].get(2015, np.nan), change=True)}
                          for f, label in PROFILE_METRICS.items()])
    if year == 2015:
        table = table.drop(columns="较 2015 年变化")
    note = "全国均值覆盖内地 31 省市。FinBERT 均值按当年有效评分数加权，其余指标按覆盖公司数加权。NQI、LP-TFP 与研发投入强度为近似均值。各指标按省值降序排名，同值并列。"
    with st.container(key="band_macro_profile_details"):
        st.subheader("省情对标明细")
        data_grid(table, column_config={
            name: st.column_config.TextColumn(alignment="right") for name in table.columns[1:]})
        st.caption(note)
        lines = [f"# {province}省情诊断简报（{year} 年）", "",
                 f"所属区域：{current.region}。上市公司覆盖数：{int(current.n_firms):,} 家。", "",
                 "| " + " | ".join(table.columns) + " |", "| " + " | ".join(["---"] * len(table.columns)) + " |"]
        lines.extend("| " + " | ".join(row) + " |" for row in table.itertuples(index=False, name=None))
        lines.extend(["", note])
        st.download_button("导出省情诊断简报（Markdown）", "\n".join(lines), f"{province}_{year}_省情诊断简报.md",
                           "text/markdown", key="export_profile", on_click="ignore")


SECTOR_SHORT = {"电力、热力、燃气及水生产和供应业": "电力热力燃气及水", "信息传输、软件和信息技术服务业": "信息软件与IT服务",
         "水利、环境和公共设施管理业": "水利环境公共设施", "科学研究和技术服务业": "科研与技术服务",
         "交通运输、仓储和邮政业": "交通仓储邮政", "居民服务、修理和其他服务业": "居民服务与修理"}


def render_macro():
    df = need_data("real_macro_landscape.csv")
    if df.empty:
        return
    options = {"NQI 均值": "nqi_mean", "LP-TFP 均值": "tfp_mean", "研发投入强度": "rd_mean",
               "连续 12 季主动基金覆盖率": "long_fund_rate", "产学研合作覆盖率": "iur_rate",
               "FinBERT 耐心文本均值": "finbert_text_mean"}
    with st.container(key="controls_macro", horizontal=True, vertical_alignment="center"):
        st.html('<h1 class="page-title">宏观数据</h1>')
        title = st.selectbox("指标", list(options), width=262, label_visibility="collapsed",
                             key="macro_metric", persist_state="session")
        year = st.selectbox("年份", sorted(df.year.unique(), reverse=True), width=116,
                            format_func=lambda y:f"{y} 年", label_visibility="collapsed", key="macro_year", persist_state="session")
    metric = options[title]
    mainland, sectors = macro_frames(df)
    suffix = "%" if metric in RATE_FIELDS else ""
    if suffix:
        title += "（%）"
    sector = sectors[sectors.year == year].dropna(subset=[metric]).sort_values(metric).copy()
    provinces = mainland[mainland.year == year].sort_values(metric, ascending=False)
    trends = weighted_macro_mean(mainland, metric, ["year", "region"]).reset_index()
    national = national_macro_means(mainland)
    mean = national.at[year, metric]
    precision = 2 if suffix else 4
    weight = "finbert_n" if metric == "finbert_text_mean" else "n_firms"
    coverage = int(provinces[weight].sum())
    weight_label = "份有效评分" if weight == "finbert_n" else "家样本企业"
    change = ""
    if year != 2015 and pd.notna(mean) and pd.notna(national.at[2015, metric]):
        delta = mean - national.at[2015, metric]
        value = f"{abs(delta):.{precision}f}" + (" 个百分点" if suffix else "")
        direction = "持平" if not delta else ("上升 " if delta > 0 else "下降 ") + value
        change = f"　较 2015 年{direction}"
    st.html(f'<div class="plot-note macro-insight"><span>内地加权均值 '
            f'<b>{province_value(metric, mean)}</b>{change}</span>'
            f'<span>{year} 年　{coverage:,} {weight_label}</span></div>')
    current_result(f"{year} 年，内地样本的{title}加权均值为 {province_value(metric,mean)}。"
                   f"这项统计覆盖 {coverage:,} {weight_label}，不能直接代表当地所有企业。")
    sector_tab, region_tab, ranking, comparison, profile = st.tabs(
        ["行业排名", "区域走势", "省市排名", "十年对比", "单省分析"], key="macro_tab", on_change="rerun")
    if sector_tab.open or region_tab.open:
        with (sector_tab if sector_tab.open else region_tab), st.container(key="band_macro_landscape", gap="small"):
            val_fmt = "%{x:." + str(precision) + "f}" + suffix
            if sector_tab.open:
                if sector.empty:
                    st.info("该年度缺少行业数据，请更换年份或指标。")
                    return
                # Short axis labels keep the data legible on phones. Hover retains the full industry name.
                limited = len(sector) > 8
                with st.container(key="industry_scope",horizontal=True, vertical_alignment="center"):
                    label_area = st.empty()
                    full = st.toggle("全部行业", key="macro_all_sectors", persist_state="session") if limited else True
                    label_area.html('<div class="industry-lead">'+str(year)+' 年'+
                                    ('行业排名' if full else '排名前八的行业')+'</div>')
                shown = sector if full else sector.tail(8)
                names = shown.sector_name.replace(SECTOR_SHORT)
                best = sector[metric].max()
                leaders = sector.loc[sector[metric].eq(best)]
                if len(leaders) == 1:
                    leader = leaders.iloc[0]
                    n_best = int(leader[weight])
                    warning = "，仅一条记录，请谨慎解读" if n_best == 1 else ""
                    top_note = f"{leader.sector_name}排名首位，覆盖 {n_best:,} {weight_label}{warning}。"
                else:
                    top_note = f"有 {len(leaders)} 个行业并列首位。"
                st.caption(top_note + "　悬停在各行业横条上可查看样本量。")
                current_result(f"{year} 年，{title}行业排名中，{top_note}最高值为 {province_value(metric,best)}。")
                colors = [COLORS[1] if v == best else "#8eabb9" for v in shown[metric]]
                fig = go.Figure(go.Bar(
                    x=shown[metric], y=names, orientation="h", marker_color=colors,
                    customdata=shown[["sector_name", weight]].to_numpy(),
                    hovertemplate=("<b>%{customdata[0]}</b><br>" + title.removesuffix("（%）") +
                                   "　" + val_fmt + "<br>%{customdata[1]:,.0f} " + weight_label + "<extra></extra>")))
                # Right-align values independently from bar length, including zero-valued industries.
                for name, value in zip(names, shown[metric]):
                    fig.add_annotation(xref="paper", x=1, xanchor="left", xshift=8, y=name, showarrow=False,
                                       text=province_value(metric, value),
                                       font=dict(size=12, color=COLORS[1] if value == best else COLORS[0]))
                if pd.notna(mean) and 0 < mean <= best:
                    fig.add_vline(x=mean, line_width=1, line_dash="dot", line_color="#3D6172")
                    fig.add_annotation(x=mean, y=1, yref="paper", yanchor="bottom", showarrow=False,
                                       text="内地均值", font=dict(size=11, color="#466271"))
                fig.update_layout(bargap=.61, showlegend=False)
                fig.update_xaxes(visible=False, range=[0, max(best * 1.015, .001)])
                fig.update_yaxes(automargin=True, tickfont_size=13, showgrid=False,
                                 categoryorder="array", categoryarray=names.tolist())
                separate_bar_labels(fig)
                chart(fig, (27 if full else 37) * len(shown) + 32, dict(t=25, l=4, b=7, r=68))
            else:
                fig = go.Figure()
                styles = [("东部", COLORS[1], "solid"), ("中部", COLORS[0], "solid"),
                          ("西部", "#467FA2", "dash"), ("东北", "#697A87", "dot")]
                for region, color, dash in styles:
                    series = trends.loc[trends.region == region].set_index("year")[metric].reindex(sorted(df.year.unique()))
                    fig.add_scatter(x=series.index, y=series, mode="lines+markers", name=region,
                                    line=dict(width=2, color=color, dash=dash), connectgaps=False,
                                    marker=dict(size=[8 if y == year else 4 for y in series.index], color=color),
                                    hovertemplate=region + "　" + val_fmt.replace("%{x:", "%{y:") + "<extra></extra>")
                fig.add_vline(x=int(year), line_width=1, line_dash="dot", line_color="#B6C9D1", layer="below")
                macro_year_ticks(fig, df.year)
                fig.update_yaxes(ticksuffix=suffix, tickformat=".4~f", nticks=6, automargin=True,
                                 gridcolor="#E8EFF2", zerolinecolor="#D6E1E6")
                fig.update_layout(hovermode="x unified", legend=dict(font_size=12, itemwidth=30))
                chart(fig, 395, dict(t=45, l=10, b=28, r=20))
            with st.expander("行业与省市首位、加权口径"):
                for frame, column, kind in [(sector, "sector_name", "行业"), (provinces, "province", "省市")]:
                    best = frame[metric].max()
                    if pd.notna(best):
                        names = "、".join(frame.loc[frame[metric].eq(best), column])
                        st.write(f"{year} 年{kind}最高值　{names}　{province_value(metric, best)}")
                st.caption("内地及区域均值由省市汇总值加权计算。FinBERT 按有效评分数加权，其余按覆盖企业数加权。"
                           "NQI、LP-TFP 和研发强度为近似均值。行业排名仅列指标有值的行业。")
    if ranking.open:
        with ranking:
            tab_lead("查看所选年份内地 31 省市的指标排名，并下载省市明细。")
            with st.container(key="controls_macro_ranking"):
                scope = st.radio("省份显示范围", ["Top 15", "全部"], horizontal=True)
            with st.container(key="band_macro_ranking"):
                st.subheader("31 省市当年度排名")
                visible = provinces.head(15) if scope == "Top 15" else provinces
                slim_rows(visible.province, visible[metric],
                          [COLORS[1] if v == visible[metric].max() else "#87A9BA" for v in visible[metric]],
                          display=lambda v: province_value(metric, v),
                          hover=lambda v: f"{title.removesuffix('（%）')}　{province_value(metric, v)}",
                          row_px=25, right=68, label_gap=12)
            with st.container(key="band_macro_table"):
                st.subheader("31 省市指标明细")
                table = provinces.drop(columns="year").rename(columns=MACRO_COLUMNS)
                data_grid(table, column_config={
                    **{MACRO_COLUMNS[k]: st.column_config.NumberColumn(format="%.2f%%") for k in RATE_FIELDS},
                    **{k: st.column_config.NumberColumn(format="%.4f") for k in ["NQI 均值", "LP-TFP", "FinBERT 耐心文本均值"]}})
                csv_download("下载当年 31 省市汇总（CSV）", f"{year}_省市汇总.csv", provinces.rename(columns=MACRO_COLUMNS))
    if comparison.open:
        with comparison:
            tab_lead("选择多个省市或行业，对比同一指标的十年走势并下载曲线数据。")
            render_comparison(mainland, sectors, metric, title)
    if profile.open:
        with profile:
            tab_lead("选择一个省份，查看六项指标的全国排名、相对偏离及历年变化。")
            render_province_profile(mainland, national, year, metric, title)


def pooled_summary(cells, groups):
    """Pool public cell counts, sums and sums of squares across the selected strata."""
    pooled = cells.groupby(groups)[["count", "total", "squares"]].sum()
    count = pooled["count"]
    pooled["mean"] = pooled.total / count
    scatter = (pooled.squares - pooled.total * pooled["mean"]).clip(lower=0)
    pooled["std"] = np.sqrt(scatter / (count - 1).where(count > 1))
    pooled["se"] = pooled["std"] / np.sqrt(count)
    return pooled


def backtest_test(high, low, label):
    """Welch comparison from the pooled public moments, without reconstructing firms."""
    diff = high["mean"] - low["mean"]
    t = p = np.nan
    if min(high["count"], low["count"]) >= 2 and high["std"] + low["std"] > 0:
        t, p = stats.ttest_ind_from_stats(high["mean"], high["std"], high["count"],
                                         low["mean"], low["std"], low["count"], equal_var=False)
    return label, diff, t, p, int(high["count"]), int(low["count"])


def welch_detail_table(title, headers, rows):
    """The public tables contain display strings only. Keep raw moments for inference."""
    columns = "".join(f'<th scope="col">{html.escape(name)}</th>' for name in headers)
    body = []
    for label, *values in rows:
        cells = "".join(f"<td>{html.escape(value)}</td>" for value in values)
        body.append(f'<tr><th scope="row">{html.escape(label)}</th>{cells}</tr>')
    st.html(f'<div class="welch-scroll" role="region" tabindex="0" aria-label="{html.escape(title)}">'
            f'<table class="welch-table"><caption>{html.escape(title)}</caption>'
            f'<thead><tr>{columns}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def render_welch_details(summary, cells, behavior, is_rate, unit, filename):
    # The source values for rates have already been multiplied by 100 before pooling.
    def fixed(value, suffix="", signed=False):
        if not np.isfinite(value):
            return "样本不足"
        return (f"{value:+.4f}" if signed else f"{value:.4f}") + suffix

    percent = "%" if is_rate else ""
    headers = ["分组", "有效观测数", "均值", "标准误"]
    values = summary[["分组","count","mean","se"]].itertuples(index=False, name=None)
    records = [(name, f"{n:,}", fixed(mean,percent), fixed(se,percent)) for name,n,mean,se in values]
    welch_detail_table("分组明细", headers, records)

    comparisons = [backtest_test(summary.iloc[-1], summary.iloc[0],
                                 "高档 T3 − 无长期持股" if behavior else "Q5 − Q1")]
    if behavior:
        binary = pooled_summary(cells, "L1_has_long_fund").reindex([0, 1])
        binary["count"] = binary["count"].fillna(0).astype(int)
        comparisons.append(backtest_test(binary.iloc[1], binary.iloc[0], "有长期持股 − 无长期持股"))
    test_headers = ["组间比较", "均值差", "t 值", "p 值", "前组观测数", "后组观测数"]
    tests = [(label, fixed(diff,unit,signed=True), fixed(t), "< 0.0001" if p < 0.0001 else fixed(p),
              f"{n_a:,}", f"{n_b:,}") for label,diff,t,p,n_a,n_b in comparisons]
    welch_detail_table("Welch 检验", test_headers, tests)

    # Export numeric values with units in column headers, without thousands separators.
    detail = summary[["分组","count","mean","se"]].copy()
    detail.columns = [*headers[:2], "均值（%）", "标准误（%）"] if is_rate else headers
    if unit:
        test_headers[1] += "（" + unit.strip().removeprefix("个") + "）"
    results = pd.DataFrame(comparisons, columns=test_headers)
    results["p 值"] = [row[3] for row in tests]
    with st.container(horizontal=True, gap="medium", key="welch_exports"):
        for name, frame in (("分组明细",detail), ("Welch 检验",results)):
            st.download_button(f"下载{name}（CSV）", frame.to_csv(index=False, float_format="%.4f").encode("utf-8-sig"),
                               file_name=f"{filename}_{name}.csv", mime="text/csv", on_click="ignore", type="tertiary")


def subgroup_differences(cells, field, levels, unit):
    means = pooled_summary(cells, [field, "L1_has_long_fund"])["mean"].unstack().reindex(index=levels, columns=[0, 1])
    delta = means[1] - means[0]
    if delta.isna().all():
        st.caption("当前样本缺少可比较的持股组，扩大筛选范围后再试。")
        return
    slim_rows(levels.values(), delta, [COLORS[0], COLORS[1]], signed=True, row_px=42, right=86,
              display=lambda v: f"{v:+.4f}", hover=lambda v: f"均值差 {v:+.4f}{unit}",
              caption="有长期持股 − 无长期持股" + unit, key=f"holding_delta_{field}")
    if delta.isna().any():
        st.caption("缺少任一持股组时显示“暂无”。")


factor_chart = st.components.v2.component(
    "research_factor_chart",
    html='<div id="factor-figure"></div>',
    css=(APP_DIR/"factor_chart.css").read_text(encoding="utf-8-sig"),
    js=(APP_DIR/"factor_chart.js").read_text(encoding="utf-8-sig"),
)


def factor_payload(cells, years, group, order, labels, summary, is_rate, axis):
    """All figures use the same public moments and the same outcome-year window."""
    dates = list(range(years[0], years[1] + 1))
    def finite(x):
        return float(x) if np.isfinite(x) else None

    def describe(code, label, row, annual):
        return dict(code=code, label=label, n=int(row["count"]), mean=finite(row["mean"]),
                    se=finite(row["se"]), series=[finite(x) for x in annual.reindex(dates)])
    annual = pooled_summary(cells, ["year", group])["mean"].unstack().reindex(columns=order)
    behavior = group == "beh_tier"
    names = ["无长期持股", "低持股组", "中持股组", "高持股组"] if behavior else ["得分后 20% 组", "次低分组", "中间组", "次高分组", "得分前 20% 组"]
    codes = ["", "T1", "T2", "T3"] if behavior else labels
    payload = dict(years=dates, rate=is_rate, axis=axis, groups=[
        describe(code, name, summary.loc[key], annual[key])
        for code, name, key in zip(codes, names, order)])
    if behavior:
        held = cells.loc[cells.L1_has_long_fund.eq(1)]
        combined = pooled_summary(held, "L1_has_long_fund").reindex([1]).fillna({"count": 0})
        payload["grouped"] = describe("", "有长期持股", combined.iloc[0],
                                       pooled_summary(held, "year")["mean"])
    return payload


def factor_measure(target):
    return {
        "capex_intensity_w": "资本开支强度",
        "ln_pat_inv": "发明专利指标",
        "ln_pat_green": "绿色专利指标",
        "ln_pat_digital": "数字化专利指标",
        "rd_intensity_v2_w": "研发投入强度",
        "NQI8_exland_strict_entropy": "新质生产力指数",
        "tfp_lp_w": "全要素生产率",
        "NQI8_scale_equal": "新质生产力指数",
        "NQI8_exland_growth": "新质生产力增长率",
        "tfp_growth": "全要素生产率增长率",
        "pat_iur_share": "产学研合作专利占比",
        "capex_persistence": "三年平均资本开支强度",
    }[target]


# Keep identifiers, aggregation and downloads independent of the visitor-facing labels.
FACTOR_NAMES = {
    "text_quintile": ("年报长期表述得分", "年报得分", "按年报中长期投入表述的 FinBERT 得分，每年将企业分成五组。"),
    "pci_z_quintile": ("耐心资本综合得分", "综合得分", "年报长期表述得分与主动基金长期持股强度各占一半，每年按综合得分分成五组。"),
    "beh_tier": ("主动基金长期持股", "持股强度", "主动基金连续持股满三年算长期持股。未达到的企业单列，其余按持股强度分三档。"),
}

FACTOR_EXAMPLES = {
    "fund": ("主动基金长期持股", "数字化专利（对数）"),
    "digital": ("双维 PCI（Z 等权）", "数字化专利（对数）"),
    "green": ("双维 PCI（Z 等权）", "绿色专利（对数）"),
}


def factor_choice(target):
    return {
        "ln_pat_green": "绿色专利申请量（对数）",
        "ln_pat_inv": "发明专利申请量（对数）",
        "ln_pat_digital": "数字化专利申请量（对数）",
        "NQI8_exland_strict_entropy": "新质生产力指数（严格八项）",
        "NQI8_scale_equal": "新质生产力指数（规模等权）",
        "tfp_lp_w": "全要素生产率（LP 法）",
        "capex_persistence": "资本开支强度（三年平均）",
    }.get(target, factor_measure(target))


def factor_reading(target):
    if target.startswith("ln_pat_"):
        return "每家企业的申请量加 1 后取对数，再求组内平均。图上数值越高，整体申请水平越高。"
    return {
        "capex_intensity_w": "资本开支占总资产的比例，反映企业在厂房、设备等长期资产上的投入强度。",
        "rd_intensity_v2_w": "研发投入占营业收入的比例。比例越高，企业每百元营收对应的研发投入越多。",
        "NQI8_exland_strict_entropy": "用严格八项指标按熵权法合成。指数越高，企业在这套指标下的新质生产力水平越高。",
        "NQI8_scale_equal": "将规模口径的八项指标等权合成。指数越高，企业在这套指标下的新质生产力水平越高。",
        "NQI8_exland_growth": "衡量企业新质生产力指数较上一年的变化。正值表示增长，负值表示下降。",
        "tfp_lp_w": "用 LP 法衡量企业的生产效率。数值越高，表示在给定投入下产出水平越高。",
        "tfp_growth": "衡量企业全要素生产率较上一年的变化。正值表示增长，负值表示下降。",
        "pat_iur_share": "数值越高，代表企业专利中与高校或科研机构合作的比例越高。",
        "capex_persistence": "取目标年份及前两年资本开支占总资产比例的平均值，反映一段时间内的投入强度。",
    }[target]


def factor_intro(group, target, cells, years):
    if cells.empty:
        return "先按上一年的耐心资本特征给企业分组，再比较各组第二年的平均表现。"
    year = int(cells.year.max())
    example = "例如，" if years[0] != years[1] else ""
    mode = FACTOR_NAMES[group][0] + ("情况" if group == "beh_tier" else "")
    grouping = "给企业分组" if group == "beh_tier" else "把企业分成五组"
    outcome = {
        "capex_intensity_w": "资本开支占总资产的比例",
        "rd_intensity_v2_w": "研发投入占营收的比例",
        "ln_pat_inv": "发明专利申请情况",
        "ln_pat_green": "绿色专利申请情况",
        "ln_pat_digital": "数字化专利申请情况",
        "capex_persistence": "近三年平均资本开支强度",
    }.get(target, factor_measure(target))
    return (f'{example}按 <b>{year-1} 年</b>的{mode}{grouping}，再比较各组在 <b>{year} 年</b>的{outcome}。'
            '<span>切换下方选项，结果自动更新。</span>')


def annual_comparison(payload):
    """Compare the original endpoint groups only in years with both means."""
    lo, hi = payload["groups"][0], payload["groups"][-1]
    pairs = [(a, b) for a, b in zip(hi["series"], lo["series"]) if a is not None and b is not None]
    n, total = len(pairs), len(payload["years"])
    if not n:
        return "没有同一年同时涵盖这两组的记录。请放宽样本筛选。"
    first, last = ("高持股组", "无长期持股组") if "grouped" in payload else ("前 20% 组", "后 20% 组")
    above = sum(a > b for a, b in pairs)
    below = sum(a < b for a, b in pairs)
    if n == 1 and total == 1:
        return ""
    if n == total and (above == n or below == n):
        return f"{first}的均值连续 {n} 年{'高于' if above else '低于'}{last}。"
    if n == total and not above and not below:
        return f"这 {n} 年里，两组均值每年都相同。"
    counts = [(above, "更高"), (below, "更低"), (n - above - below, "持平")]
    pattern = "、".join(f"{count} 年{direction}" for count, direction in counts if count)
    return f"与{last}相比，{first}在 {n} 个可比年份中有 {pattern}。"


def factor_finding(group, measure, summary, precision, unit, yearly, period):
    """Check the whole sequence before reporting a pattern, even if the endpoints differ."""
    behavior = group == "beh_tier"
    groups = (["无长期持股组", "低持股组", "中持股组", "高持股组"] if behavior
              else ["最低分组", "较低分组", "中间组", "较高分组", "最高分组"])
    values = summary["mean"].to_numpy()
    delta = values[-1] - values[0]
    headline = "样本不足，暂时无法比较所有组"
    complete = np.isfinite(values).all()
    uneven = False
    if complete:
        diff = np.diff(values)
        uneven = (diff > 0).any() and (diff < 0).any()
        if (diff > 0).all() or (diff < 0).all():
            prefix = "上年持股强度越大的组" if behavior else f"上年{FACTOR_NAMES[group][1]}越高的组"
            headline = f"{prefix}，<br>次年{measure}" + ("越高" if delta > 0 else "越低")
        elif np.ptp(values) == 0:
            headline = f"各组的次年{measure}均值相同"
        else:
            best = np.flatnonzero(values == values.max())
            if len(best) == 1:
                rank = ("最低", "次低", "居中", "次高", "最高")[best[0]]
                subject = groups[best[0]] + "的企业" if behavior else FACTOR_NAMES[group][1] + rank + "的组"
                headline = f"上年{subject}，<br>次年{measure}最高"
            else:
                headline = f"次年{measure}有多组并列最高"
    high, low = (groups[-1], groups[0]) if behavior else ("得分前 20% 组", "后 20% 组")
    if not np.isfinite(delta):
        sentence = f"{high}或{low}缺少观测，请扩大筛选范围。"
    elif delta == 0:
        sentence = f"{high}和{low}的均值相同。"
    else:
        value = f"{abs(delta):.{precision}f}" if abs(delta) >= 10**(-precision) else f"{abs(delta):.2g}"
        direction = "平均高" if delta > 0 else "平均低"
        number = f'<span class="bt-delta"><strong>{value}</strong>{unit}。</span>'
        subject = high if behavior else "前 20% 组"
        sentence = f'{subject}比{low}{direction} {number}'
        if uneven:
            sentence = "单看两端，" + sentence
    check = (f'<div class="bt-yearly"><span>逐年比较</span><p>{yearly}</p></div>' if yearly else "")
    kind = "合并结果" if "–" in period else "分组结果"
    return (f'<section class="bt-story" aria-live="polite"><div class="bt-basis">{period} 年{kind}</div>'
            f'<h2>{headline}</h2><p class="bt-answer">{sentence}</p>{check}</section>')


def render_backtest():
    df = need_data("real_backtest_panel.csv")
    if df.empty:
        return
    modes = {"FinBERT 文本得分": "text_quintile", "双维 PCI（Z 等权）": "pci_z_quintile",
             "主动基金长期持股": "beh_tier"}
    targets = TARGETS
    st.html('<h1 class="research-view">耐心资本与企业次年表现</h1>')
    intro = st.empty()
    controls = st.container(key="factor_tools", horizontal=True, vertical_alignment="center", gap="small")
    with controls:
        mode = st.selectbox("上年分组依据", list(modes), key="bt_mode", persist_state="session",
                            format_func=lambda m: FACTOR_NAMES[modes[m]][0], width=318)
        label = st.selectbox("次年比较指标", list(targets), key="bt_target", persist_state="session",
                             format_func=lambda t: factor_choice(targets[t]), width=362)
    group, target = modes[mode], targets[label]
    chosen_example = next((key for key, pair in FACTOR_EXAMPLES.items() if pair == (mode, label)), None)
    if st.query_params.get("example")!=chosen_example:
        if chosen_example:
            st.query_params["example"]=chosen_example
        else:
            del st.query_params["example"]
    measure = factor_measure(target)
    behavior = group == "beh_tier"
    order = TIERS if behavior else ["Q1（最低20%）", "Q2", "Q3", "Q4", "Q5（最高20%）"]
    labels = ["无长期持股", "低档 T1", "中档 T2", "高档 T3"] if behavior else ["Q1", "Q2", "Q3", "Q4", "Q5"]
    df = df[df[group].isin(order)]
    if df.empty:
        st.info("此分组暂无有效观测，请更换分组依据。")
        return
    first, last = int(df.year.min()), int(df.year.max())
    with controls.popover("筛选样本", key="bt_more"):
        st.session_state.setdefault("bt_years", (first, last))
        years = st.slider("表现年份（次年）", first, last, key="bt_years", persist_state="session") if last > first else (first, last)
        sub = df[df.year.between(*years)]
        sub = choose_filter(st, "行业门类", sub, "sector_name", "bt_sector")
        owner = st.selectbox("产权性质", ["全部", "国有企业", "非国有企业"], key="bt_owner", persist_state="session")
        zone = st.selectbox("绿色金改区", ["全部", "试点区", "非试点区"], key="bt_zone", persist_state="session")
        st.button("恢复全部样本", key="bt_reset", on_click=st.session_state.update,
                  args=({"bt_years": (first, last), "bt_sector": "全部", "bt_owner": "全部", "bt_zone": "全部"},))
    if owner != "全部":
        sub = sub[sub.ownership == owner]
    if zone != "全部":
        sub = sub[sub.green_fin_zone == (1 if zone == "试点区" else 0)]
    period = str(years[0]) if years[0] == years[1] else f"{years[0]}–{years[1]}"
    scope = "，".join([f"{period} 年"] + [v for v in (st.session_state.bt_sector, owner, zone) if v != "全部"])
    n_col = target + "_n"
    cells = sub.loc[sub[n_col].gt(0)].copy()
    intro.html(f'<p class="bt-heading">{factor_intro(group, target, cells, years)}</p>')
    if cells.empty:
        current_result(f"{scope}没有有效的{measure}观测。可以放宽样本筛选或选择其他指标。")
        st.info(f"{scope}没有有效的{measure}观测。请在「筛选样本」中扩大范围，或更换比较指标。")
        return
    is_rate = target in {"capex_intensity_w", "NQI8_exland_growth", "tfp_growth",
                         "rd_intensity_v2_w", "pat_iur_share", "capex_persistence"}
    scale, unit = (100, " 个百分点") if is_rate else (1, "")
    logarithmic = target.startswith("ln_pat_")
    if logarithmic:
        unit = " 个对数点"
    means = cells[target] * scale
    sd = cells[target + "_sd"].fillna(0) * scale
    cells["count"] = cells[n_col]
    cells["total"] = cells["count"] * means
    cells["squares"] = (cells["count"] - 1) * sd.pow(2) + cells["count"] * means.pow(2)
    summary = pooled_summary(cells, group).reindex(order)
    summary["count"] = summary["count"].fillna(0).astype(int)
    summary["分组"] = labels
    precision = 2 if is_rate else 4
    mode_name, short_name, method = FACTOR_NAMES[group]
    axis = "圆点越靠右，次年均值越高"
    payload = factor_payload(cells, years, group, order, labels, summary, is_rate, axis)
    payload["basis"] = "上年" + short_name + ("" if behavior else "排名")
    payload["outcome"] = "次年" + (measure.removesuffix("指标") + "申请量 · 对数均值" if logarithmic else measure + " · 均值")
    total = int(cells[n_col].sum())
    yearly = annual_comparison(payload)
    factor_result(payload, measure, mode_name, scope, total, unit, yearly)
    finding = factor_finding(group, measure, summary, precision, unit, yearly, period)
    reading = factor_reading(target)
    brief = build_factor_brief(payload=payload, mode=mode_name, metric=factor_choice(target), scope=scope,
                               total=total, unit=unit, finding=finding, method=method, reading=reading)
    controls.download_button("下载简报", data=brief, mime="text/html",
                             file_name=f"{mode_name}_{factor_choice(target)}_{period}_分组简报.html",
                             key="bt_brief", on_click="ignore", help="下载含图表与筛选条件的网页，离线打开后可打印或另存为 PDF。")
    with st.container(key="bt_spread", gap=None):
        left, right = st.columns([.39, .61], gap=None, vertical_alignment="top")
        with left, st.container(key="bt_intro", gap=None):
            st.html(finding)
        with right, st.container(key="bt_evidence", gap=None):
            factor_chart(data=payload, key="bt_chart", width="stretch")
        st.html(f'<div class="bt-notes"><p><b>分组方法</b>{method}</p>'
                f'<p><b>{"对数点不等于专利件数" if logarithmic else "指标读法"}</b>{reading}</p></div>')
        st.html(f'<div class="bt-context"><span>{html.escape(scope)}<i></i>{total:,} 个公司年度</span>'
                '<span>组间差异不代表因果关系</span></div>')
    with st.expander("分组口径、明细与 Welch 检验", key="bt_welch"):
        st.caption(("主动基金连续持股至少 12 季计为长期持股，有长期持股的样本按持股强度跨年分为低、中、高三档。"
                    "主结果比较 T3 与无长期持股组。年度图可另选合并 T1 至 T3，对照有无长期持股。"
                    if behavior else "按上年得分逐年分组，最低 20% 为 Q1，最高 20% 为 Q5。")
                   + "筛选不会重新划组。图中可显示均值上下各一个标准误，只有一条观测时不显示标准误。")
        if group == "pci_z_quintile":
            st.caption("双维 PCI 是耐心资本综合得分。文本维和行为维先分别标准化，再按相同权重合成。")
        if target == "capex_persistence":
            st.caption("资本开支持续性取目标年份与前两年资本开支强度的平均值。")
        if logarithmic:
            st.caption("专利申请量加 1 后取自然对数，再计算各组均值。差值以对数点表示，不能直接当作件数或百分比。")
        st.caption(f"上年可分组样本共 {int(df.n_obs.sum()):,} 个公司年度，筛选后保留 {int(sub.n_obs.sum()):,} 个，"
                   f"其中 {int(cells[n_col].sum()):,} 个具有有效的{label}。汇总均值按有效公司年度加权。")
        if is_rate:
            st.caption("原始比例乘以 100 后以 % 显示，两组均值之差以百分点表示。")
        render_welch_details(summary, cells, behavior, is_rate, unit, f"{mode}_{label}_{period}")
        st.caption("Welch 检验未调整同一公司跨年观测的相关性，也未作多重检验校正。")
    if behavior:
        with st.expander("按产权性质与绿色金改区比较持股组差异"):
            a, b = st.columns(2)
            axis_unit = "（百分点）" if is_rate else ("（对数点）" if logarithmic else "")
            with a:
                subgroup_differences(cells, "ownership", {v: v for v in ["国有企业", "非国有企业"]}, axis_unit)
            with b:
                subgroup_differences(cells, "green_fin_zone", {1: "绿色金改试点区", 0: "非试点区"}, axis_unit)


@st.cache_data(show_spinner=False)
def load_scores():
    keys = {"Stkcd": str}
    scores = pd.read_csv(REAL_TEXT_PATH, dtype=keys,
                         usecols=["Stkcd", "year", "report_year", "text_score", "n_sent", "使用状态"])
    scores = scores.loc[scores["使用状态"] == "正式接入"].copy()
    scores["Stkcd"] = scores.Stkcd.str.zfill(6)
    if DICT_BASE_PATH.is_file():
        baseline = pd.read_csv(DICT_BASE_PATH, dtype=keys, usecols=["Stkcd", "report_year", "dict_freq_per_10k_chars"])
        baseline["Stkcd"] = baseline.Stkcd.str.zfill(6)
        scores = scores.merge(baseline, on=["Stkcd", "report_year"], how="left", validate="many_to_one")
    else:
        scores["dict_freq_per_10k_chars"] = np.nan
    if UNIFIED_PANEL_PATH.is_file():
        panel = pd.read_csv(UNIFIED_PANEL_PATH, dtype=keys, usecols=["Stkcd", "year", "ind_sector"])
        panel["Stkcd"] = panel.Stkcd.str.zfill(6)
        scores = scores.merge(panel, on=["Stkcd", "year"], how="left", validate="many_to_one")
    else:
        scores["ind_sector"] = pd.NA
    codes = sorted(scores.Stkcd.unique())
    scores["核查编号"] = scores.Stkcd.map({code: f"ENT-PDF-{index:03d}" for index, code in enumerate(codes, 1)})
    return scores


def render_eval_benchmark():
    results = need_data("model_eval_comparison.csv")
    if results.empty:
        return
    methods = {"FinBERT事先固定验证阈值": "FinBERT 预设阈值", "FinBERT固定0.5对照": "FinBERT 阈值 0.5",
               "规则词典": "规则词典", "种子词典": "种子词典"}
    test = results.loc[results.eval_set.eq("independent_test")].set_index("method")
    if not all(name in test.index for name in methods):
        st.info("独立测试缺少部分方法的结果，暂时无法比较。")
        return
    test = test.loc[list(methods)].rename(index=methods)
    folds = results.loc[results.eval_set.eq("cv_3fold")]
    main, control, seed = test.iloc[0], test.iloc[1], test.iloc[-1]
    n = int(main.n_sentences)
    negatives = int(main.tn + main.fp)
    positives = int(main.tp + main.fn)
    metrics = {"fp":"误判句数", "auc":"AUC", "macro_f1":"宏平均 F1", "accuracy":"准确率",
               "neg_f1":"负类 F1", "pos_f1":"正类 F1", "precision":"精确率", "recall":"召回率"}
    hints = {
        "auc":"衡量区分两类表述的能力，越接近 1 越好。两套词典用 0 或 1 的判断结果计算 AUC。",
        "macro_f1":"将两类表述的 F1 分数等权平均，避免数量更多的一类主导比较。",
        "accuracy":f"在全部 {n} 句独立测试文本中，分类正确的句子所占的比例。",
        "neg_f1":"负类指口号等非实质性表述。F1 综合衡量这一类的精确率和召回率。",
        "pos_f1":"正类指实质性长期承诺。F1 综合衡量这一类的精确率和召回率。",
        "precision":"被判为实质性长期承诺的句子中，人工标注也属于这一类的比例。",
        "recall":f"人工标注的 {positives} 句实质性长期承诺中，被正确识别的比例。"}
    with st.container(key="eval_measure", horizontal=True, vertical_alignment="center", gap="small"):
        finding = st.empty()
        metric = st.selectbox("比较指标", list(metrics), format_func=metrics.get, key="eval_metric",
                              label_visibility="collapsed", width=175, persist_state="session")
    is_count = metric == "fp"
    if is_count:
        headline = f"{negatives} 句非实质性表述中，FinBERT 误判了 <strong>{int(main.fp)} 句</strong>"
        note = f"种子词典将其中 {int(seed.fp)} 句判为实质性长期承诺。"
        if seed.fp > main.fp:
            note += f"采用预设阈值的 FinBERT 比种子词典少误判 {int(seed.fp-main.fp)} 句，减少了 {1-main.fp/seed.fp:.1%}。"
    else:
        headline = f"独立测试中，FinBERT 的 {metrics[metric]} 为 <strong>{main[metric]:.4f}</strong>"
        note = hints[metric]
    current_result(headline.replace("<strong>","").replace("</strong>","")+"。"+note)
    finding.html(f'<h2 class="eval-title" aria-live="polite">{headline}</h2>')
    st.html(f'<p class="eval-note">{note}</p>')

    # Exact values stay in accessible table cells. Dots use one common linear scale.
    limit = negatives if is_count else 1
    ticks = ("0", f"{limit / 2:g}", f"{limit:g}")
    tick_html = "".join(f"<span>{v}</span>" for v in ticks)
    rows = []
    for idx, (name, row) in enumerate(test.iterrows()):
        value = row[metric]
        text = str(int(value)) if is_count else f"{value:.4f}"
        pos = 100 * value / max(1, limit)
        if not pd.notna(value):
            mark, text = "", "暂无"
        else:
            mark = f'<i style="left:{pos:.5f}%"></i>'
        correct = f'<td class="eval-correct">{int(row.tn)}</td>' if is_count else ""
        rows.append(f'<tr><th scope="row">{html.escape(name)}</th>'
                    f'<td aria-hidden="true"><span class="eval-track">{mark}</span></td>'
                    f'<td>{text}</td>{correct}</tr>')
    label = "误判" if is_count else metrics[metric]
    correct_heading = '<th scope="col" class="eval-correct">正确识别</th>' if is_count else ""
    st.html(f'<table class="eval-plot" aria-label="独立测试中四种方法的{metrics[metric]}对比">'
            f'<thead><tr><th scope="col">识别方法</th><th aria-hidden="true"><span class="eval-scale">{tick_html}</span></th>'
            f'<th scope="col">{label}</th>{correct_heading}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')
    st.caption(f"主结果采用验证集预先选定的阈值 {main.threshold:.4f}。改用 0.5 后，"
               f"误判由 {int(main.fp)} 句减至 {int(control.fp)} 句，漏掉的实质性承诺由 {int(main.fn)} 句增至 {int(control.fn)} 句。")

    threshold_note()
    score_names = {key: title for key, title in metrics.items() if key != "fp"}
    config = {k: st.column_config.NumberColumn(v, format="%.4f") for k, v in score_names.items()}
    config.update({k: st.column_config.NumberColumn(k.upper(), format="%d") for k in ("tp","tn","fp","fn")})
    config.update(method="方法", fold="折次", n_sentences="句数", note="评测说明",
                  threshold=st.column_config.NumberColumn("阈值", format="%.4f"))
    with st.expander(f"{n:,} 句独立测试与指标口径", key="eval_details"):
        st.write(f"独立测试含 {positives} 句实质性承诺和 {negatives} 句非实质性表述。"
                 f"主阈值 {main.threshold:.10f} 在另外 371 句验证文本上选定，测试句未参与选择。"
                 "所有方法使用相同的输入窗口，词典 AUC 按二元输出计算。")
        st.caption("TP 和 TN 分别表示判对的实质性与非实质性表述。FP 是把非实质性表述误判为承诺，FN 是漏掉实质性承诺。")
        order = ["method", "threshold", *score_names, "tp", "tn", "fp", "fn", "n_sentences", "note"]
        data_grid(test.reset_index()[order], column_config=config)
        st.download_button("下载独立测试与三折验证明细", data=results.to_csv(index=False).encode("utf-8-sig"),
                           file_name="model_eval_comparison.csv", mime="text/csv", key="eval_export",
                           on_click="ignore", type="tertiary")
    if not folds.empty:
        cv_count = int(folds.groupby("fold").n_sentences.first().sum())
        with st.expander(f"{cv_count:,} 句三折交叉验证", key="eval_folds"):
            auc = folds.loc[folds.method.eq("FinBERT"), "auc"].dropna()
            if not auc.empty:
                passed = "，各折均超过预设风险线 0.75" if auc.min() > .75 else "，预设风险线为 0.75"
                st.write(f"FinBERT 各折 AUC 为 {auc.min():.4f}–{auc.max():.4f}{passed}。")
            means = folds.groupby("method", as_index=False, sort=False)[list(score_names)].mean()
            st.caption("各方法三折均值")
            data_grid(means, column_config=config)
            st.caption("各折明细")
            data_grid(folds.drop(columns="eval_set"), column_config=config)


def render_scores():
    if not REAL_TEXT_PATH.is_file():
        st.caption("逐份 PDF 核查明细仅在本地研究环境提供。")
        return
    scores = load_scores()
    if scores.empty:
        st.info("原表中暂无正式接入的评分。")
        return
    with st.container(key="controls_score_review"):
        private = st.toggle("本地核查 · 显示句数、评分与词频", key="local_review",
                            disabled=os.environ.get("PCI_LOCAL_REVIEW") != "1",
                            help="仅在本机启动时设置 PCI_LOCAL_REVIEW=1 可启用。")
    private = private and os.environ.get("PCI_LOCAL_REVIEW") == "1"
    score, frequency = "text_score", "dict_freq_per_10k_chars"
    public = scores[["核查编号", "report_year", "year", "ind_sector"]].rename(
        columns={"report_year": "年报所属年", "year": "面板年", "ind_sector": "行业门类"}).copy()
    # Rank against scored peers across report years. Only interval labels leave the server.
    for field, label in [(score, "FinBERT 行业分位"), (frequency, "词典行业分位")]:
        ranks = scores.groupby("ind_sector")[field].rank(pct=True) * 100
        public[label] = ranks.map(pct_to_interval)
    pairs = scores[[score, frequency]].dropna()
    rho_text, p_text = "样本不足", ""
    if len(pairs) >= 3 and (pairs.nunique() > 1).all():
        rho, p = stats.spearmanr(pairs[score], pairs[frequency])
        rho_text, p_text = f"ρ = {rho:.3f}", f"p = {p:.2f} · {len(pairs)} 对"
    render_stat_strip([card("PDF 核查公司年度数", len(scores)), card("核查企业数", scores.Stkcd.nunique()),
                       card("FinBERT 均分", f"{scores[score].mean():.4f}"),
                       card("模型 vs 词典相关性 (ρ)", rho_text, p_text)])
    left, right = st.columns(2)
    with left:
        st.subheader("PDF 核查样本 FinBERT 得分分布")
        counts, edges = np.histogram(scores[score].dropna(), bins=np.linspace(0, min(1., max(.001, float(scores[score].max()) * 1.05)), 21))
        centers = (edges[:-1] + edges[1:]) / 2
        fig = go.Figure()
        fig.add_scatter(x=[u for x in centers for u in (x, x, None)],
                        y=[u for n in counts for u in (0, int(n), None)],
                        mode="lines", line=dict(color="#99BEBB", width=1.4), hoverinfo="skip")
        fig.add_scatter(x=centers, y=counts, mode="markers", marker=dict(size=6, color=COLORS[1]),
                        customdata=np.column_stack((edges[:-1], edges[1:])),
                        hovertemplate="区间 %{customdata[0]:.4f}–%{customdata[1]:.4f}<br>组中点 %{x:.3f}<br>%{y} 个公司年度<extra></extra>")
        fig.update_layout(showlegend=False, hovermode="closest")
        fig.update_xaxes(range=[0, edges[-1]], title="公司年度平均真长期概率", nticks=5, showgrid=False)
        fig.update_yaxes(title="公司年度数", rangemode="tozero", nticks=5, tickformat="d")
        chart(fig, 340, margin=dict(l=12, r=16, t=14, b=24))
    with right:
        st.subheader("核查样本模型评分与词典词频", help="按核查样本内同行业分位统计配对频数。上方 Spearman 检验使用原始配对得分。")
        st.caption("颜色越深，该格的年报越多。分布越分散，高词频越难对应高模型评分。")
        valid = public.loc[pairs.index].dropna(subset=["行业门类"])
        chart(density(valid["词典行业分位"], valid["FinBERT 行业分位"], "词典行业分位", "FinBERT 行业分位"))
    st.subheader("分年报所属年的平均得分")
    yearly = scores.groupby("report_year", as_index=False).agg(平均得分=(score, "mean"), 公司年度数=(score, "count"))
    chart(px.line(yearly, x="report_year", y="平均得分", markers=True, hover_data=["公司年度数"],
                  labels={"report_year": "年报所属年"}), 290)
    st.subheader(f"{len(scores)} 条评分核查明细" if private else f"{len(scores)} 条脱敏核查明细表")
    if private:
        public = public.join(scores[["n_sent", score, frequency]].rename(
            columns={"n_sent": "有效句数", score: "FinBERT 得分", frequency: "词典命中数 / 万字"}))
    data_grid(public.sort_values(["年报所属年", "核查编号"]), column_config={
        "核查编号": st.column_config.TextColumn(width="small"),
        "有效句数": st.column_config.NumberColumn(format="localized", step=1),
        "FinBERT 得分": st.column_config.NumberColumn(format="%.4f"),
        "FinBERT 行业分位": st.column_config.TextColumn(alignment="right"),
        "词典行业分位": st.column_config.TextColumn(alignment="right")})


def render_methods():
    def method_table(label, columns, rows):
        headers = "".join(f'<th scope="col">{html.escape(name)}</th>' for name in columns)
        body = "".join(
            f'<tr><th scope="row">{html.escape(name)}</th>'
            + "".join(f'<td>{html.escape(value)}</td>' for value in values) + '</tr>'
            for name, *values in rows
        )
        st.html(f'<table class="method-table" aria-label="{html.escape(label)}">'
                f'<thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table>')

    with st.container(key="methods_pci", gap=None):
        st.subheader("双维耐心资本（PCI）")
        text, behavior = st.columns(2)
        with text.container(border=False):
            st.markdown("**文本维 · 年报承诺**")
            st.write("FinBERT 对管理层讨论与分析逐句评分，以有效句的正类概率均值表示公司年度文本得分。独立测试 363 句，AUC 为 0.9269。")
        with behavior.container(border=False):
            st.markdown("**行为维 · 长期资金陪伴**")
            st.write("识别连续持股至少 12 个季度的主动权益基金，以长期持股强度形成行为得分。真实回测按上年行为维分组，观察次年产出。")
        st.write("企业诊断展示双维 Z 等权综合排名。文本维采用全量正式 FinBERT 语义得分，综合排名与文本维排名均以同年度、同行业为参照。")

    with st.container(key="methods_nqi", gap=None):
        st.subheader("严格八项新质生产力（NQI）")
        st.write("八项指标均有观测时才计算严格熵权指数。企业雷达图展示各维度两项可得指标的年度行业分位均值。")
        indicators = [
            ("劳动者", "研发人员占比", "本科及以上学历人员占比"),
            ("劳动资料", "人均固定资产净值", "扣除土地使用权的无形资产净额 / 总资产"),
            ("劳动对象", "绿色专利申请占比", "数字化相关专利占比"),
            ("绿色与质量", "剔除自引的绿色专利被引强度", "近三年移动加权发明专利授权率"),
        ]
        method_table("严格八项新质生产力（NQI）", ["维度", "指标一", "指标二"], indicators)

    with st.container(key="methods_validity", gap=None):
        st.subheader("三级效度验证")
        levels = [("校标效度", "与资本开支持续性、研发平滑度等外部校标对照。"),
                  ("言行一致性", "将文本承诺与连续持股交叉定位，筛出需要核查的公司年度。"),
                  ("因子预测效度", "用滞后分组比较下一期产出，报告均值差、标准误和 Welch 检验。")]
        method_table("三级效度验证", ["层次", "检验方式"], levels)
        st.write("企业以脱敏编号展示，单企指标仅披露行业分位区间。")


def render_disclosure_guide():
    examples = [
        ("战略具体性", "公司将加大创新力度，推进技术升级。",
         "未来三年为试验线安排 3 亿元研发预算。第一年完成样机测试，第二年接受客户验证，第三年按良率决定是否量产。",
         "找到项目、预算和期限，再查下一份年报是否报告里程碑。"),
        ("逆周期承诺", "面对行业波动，我们将保持战略定力。",
         "若明年订单同比下降超过 10%，仍为在研项目保留 2000 万元预算，按三年累计验收结果考核团队。",
         "核对触发条件、最低投入和考核周期，下行年份尤其值得回看。"),
        ("风险容忍度", RISK_STATEMENT, RISK_EXAMPLE,
         "先看企业愿意承受的短期代价，再找它希望换取的长期收益。预算和复核节点可以提供补充信息。"),
        ("绿色转型路线", "公司积极响应双碳目标，打造绿色工厂。",
         "以 2023 年每吨产品用电量为基准，计划到 2027 年降低 15%，每年披露同一生产线的单位电耗和改造进度。",
         "按相同基准年、产量单位和生产范围核对目标与实际进度。"),
        ("长期价值描述", "我们坚持长期主义，为客户创造价值。",
         "未来五年投入 5000 万元改善售后维修。每年披露产品平均停机时长，第三年复核客户续约率。",
         "识别受益人，再查投入何时见效、用什么指标衡量。"),
    ]
    with st.container(key="band_disclosure_examples", gap="small"):
        option, detail = st.columns([.30,.70],gap="medium")
        with option:
            name = st.radio("选择披露维度", [item[0] for item in examples],key="guide_dimension",
                            label_visibility="collapsed", persist_state="session")
        _,plain,specific,inspect = next(row for row in examples if row[0]==name)
        detail.html(f'<section class="disclosure-pair"><b>原则表态</b><p>{html.escape(plain)}</p>'
                    f'<b>有据可查的表述</b><p>{html.escape(specific)}</p>'
                    f'<b>怎样核对</b><p>{html.escape(inspect)}</p></section>')
    with st.expander("年报核查清单"):
        st.markdown(
            "1. **圈出期限与预算。** 在战略段落中找研发年限、研发预算或资本开支金额，再对照预算执行情况。\n"
            "2. **回看最近一次行业下行。** 核查盈利承压时保留了哪些项目、多少预算，以及团队按几年考核。\n"
            "3. **交叉核验资金陪伴与投入。** 对照基金季报和现金流量表，查主动长期机构是否连续持股、企业是否持续投入资本开支。\n"
            "4. **复核言行背离信号。** 若热词频繁出现，而研发投入平滑度与发明授权率均落在行业后列，回查项目进展及原因。")


def render_semantics():
    st.html('<h1 class="research-view">年报长期承诺识别</h1>')
    live, scores, guide = st.tabs(["逐句识别", "模型评测", "披露指南"],on_change="rerun",key="text_tab")
    if live.open:
        with live:
            render_live()
    if scores.open:
        with scores:
            with st.container(key="band_eval_bench"):
                render_eval_benchmark()
                with st.expander("2015–2024 年年报评分与 129 份官方 PDF 核验", key="eval_reports"):
                    st.write(CORPUS)
                    st.write("年度均分按每份报告所有有效句的模型分数计算。企业诊断和言行象限使用脱敏分位，"
                             "宏观数据按地区和行业汇总，因子回测用上年得分分组。全量均分与每万字词频的 Spearman 相关系数为 0.069。")
                    st.write("另用 129 份官方 PDF 交叉核验，Spearman 相关系数为 0.878，超过预设门槛 0.85，"
                             "Pearson 相关系数为 0.883。")
                    st.caption("同时纳入 FinBERT 均分和词典词频后，模型得分与次年资本开支强度仍呈显著正相关（p < 0.0001），"
                               "并对发明专利与数字化专利规模具有独立解释力。在 32,028 条主样本的先导回归中，"
                               "纯词典得分与全要素生产率（LP-TFP）的关联不显著（b = −0.0050，p = 0.437）。")
                    render_scores()
    if guide.open:
        with guide:
            tab_lead("选择一个维度，对照两种写法。以下句子均为教学示例。")
            render_disclosure_guide()


def catalog_card(key, category, title, description, metadata, filename, frame, json_data=None):
    formats = "CSV · JSON" if json_data is not None else "CSV"
    chips = "".join(f"<span>{html.escape(value)}</span>" for value in metadata)
    with st.container(key=f"catalog_card_{key}", gap=None):
        st.html(f'<div class="catalog-kicker"><span>{html.escape(category)}</span><small>{formats}</small></div>'
                f'<h3 class="catalog-name">{html.escape(title)}</h3>'
                f'<p class="catalog-description">{html.escape(description)}</p>')
        with st.container(key=f"catalog_foot_{key}", horizontal=True, vertical_alignment="center", gap=None):
            st.html(f'<div class="catalog-chips">{chips}</div>')
            with st.container(key=f"catalog_files_{key}", horizontal=True, width="content", gap=None):
                csv_download("下载 CSV", filename + ".csv", frame)
                if json_data is not None:
                    st.download_button("下载 JSON", json.dumps(json_data, ensure_ascii=False, indent=2),
                                       "五维词典.json", "application/json", on_click="ignore")


def catalog_dictionary():
    """Show internal field names only in the optional crosswalk to the CSV headers."""
    fields = [
        ("finbert_text_mean", "按省市或行业汇总的年报文本得分均值。"),
        ("finbert_n", "主样本中取得有效年报文本得分的公司年度数。"),
        ("n_firms", "该省市或行业当年的样本企业数。"),
        ("nqi_mean", "新质生产力指数的平均值。"),
        ("tfp_mean", "以 LP 法估计的全要素生产率均值。"),
        ("rd_mean", "研发投入强度，单位为百分比。"),
        ("long_fund_rate", "有长期主动基金持股的企业占比，单位为百分比。"),
        ("iur_rate", "开展产学研合作的企业占比，单位为百分比。"),
    ]
    rows = [(MACRO_COLUMNS[code], code, explanation) for code, explanation in fields]
    rows.extend([
        ("有效观测数", "n_obs", "计算该项指标分位标尺时使用的有效观测数。"),
        ("标尺口径", "benchmark_basis", "该项指标实际使用的行业或全市场参照范围。"),
        ("第5百分位至第95百分位", "q05 … q95", "各百分位对应的指标值，单位见标尺表的单位列。"),
    ])
    body = "".join(
        f'<tr><th scope="row">{html.escape(label)}</th><td>{html.escape(code)}</td>'
        f'<td>{html.escape(explanation)}</td></tr>' for label, code, explanation in rows)
    st.html('<table class="catalog-fields" aria-label="年度汇总表和分位标尺的字段字典">'
            '<thead><tr><th scope="col">下载列名</th><th scope="col">原始字段</th>'
            f'<th scope="col">含义与单位</th></tr></thead><tbody>{body}</tbody></table>')


copy_citation = st.components.v2.component(
    "research_citation",
    isolate_styles=False,
    html="""
    <div class="citation-box" dir="auto"></div>
    <div class="citation-actions">
      <button type="button" class="citation-copy">
        <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor"
             stroke-width="1.5" stroke-linejoin="round" aria-hidden="true">
          <rect x="7" y="7" width="10" height="10" rx="2"/>
          <path d="M13 5V4a1 1 0 0 0-1-1H4a1 1 0 0 0-1 1v8a1 1 0 0 0 1 1h1"/>
        </svg>
        复制引用
      </button>
      <span role="status" aria-live="polite"></span>
    </div>""",
    js=(APP_DIR / "citation.js").read_text(encoding="utf-8-sig"),
)


def render_downloads():
    with st.container(key="band_open_catalog", gap=None):
        st.html('<header class="catalog-intro"><h2>开放数据目录</h2>'
                '<p>按省市和行业汇总 A 股上市公司年度数据，单家企业仅展示脱敏分位。</p></header>')
        macro = need_data("real_macro_landscape.csv")
        bench = need_data("industry_indicator_benchmarks.csv")
        lexicon = pd.DataFrame([(d, w) for d, words in DIM_LEXICON.items() for w in words], columns=["维度", "关键词"])
        with st.container(key="catalog_grid", gap=None):
            if not macro.empty:
                provinces, sectors = macro_frames(macro)
                catalog_card("province", "省级宏观", "各省市新质生产力与长期资金年度数据",
                             "按年比较各省市的长期基金覆盖率、年报文本得分和新质生产力。",
                             ("2015–2024", f"{len(provinces):,} 条", f"内地 {provinces.province.nunique()} 省市"),
                             "省市年度景气", provinces.rename(columns=MACRO_COLUMNS))
                catalog_card("sector", "行业基准", "各行业新质生产力与耐心资本年度基准",
                             "对照各行业的年报文本得分、长期持股和新质生产力变化。",
                             ("2015–2024", f"{len(sectors):,} 条", f"{sectors.sector_name.nunique()} 行业门类"),
                             "行业年度基准", sectors.rename(columns=MACRO_COLUMNS))
            if not bench.empty:
                names = {"ind_sector": "行业代码", "sector_name": "行业门类", "dimension": "维度", "indicator_key": "指标标识",
                         "indicator_label": "指标名称", "unit": "单位", "n_obs": "有效观测数", "benchmark_basis": "标尺口径",
                         **{f"q{p:02d}": f"第{p}百分位" for p in PERCENTILES}}
                catalog_card("benchmark", "分位标尺", "新质生产力八项指标分行业分位表",
                             "查阅八项指标的行业分位值，判断企业在同行中的位置。",
                             ("2022–2024", f"{len(bench):,} 条", "18 行业及全市场"),
                             "分行业八项指标标尺", bench.rename(columns=names))
            catalog_card("lexicon", "开源词典", "耐心资本五维关键词词典",
                         "从战略具体性、逆周期承诺等维度查找年报中的长期投入表述。",
                         (f"{len(lexicon):,} 个词条", f"{len(DIM_LEXICON)} 个维度"), "五维词典", lexicon, DIM_LEXICON)
        with st.container(key="catalog_reference", gap=None):
            with st.expander("字段字典 · 年度汇总与分位标尺"):
                st.caption("CSV 文件采用 UTF-8 编码，下载后可按中文列名查找对应的原始字段。")
                catalog_dictionary()
            with st.expander(f"词典预览 · {len(lexicon)} 个关键词"):
                data_grid(lexicon)
            firms = need_data("real_desensitized_firms.csv")
            if not firms.empty:
                with st.expander("补充下载 · 脱敏行业与言行象限统计表"):
                    grouped = firms.groupby(["year", "sector_name", "quadrant"], as_index=False).agg(
                        企业数=("anon_code", "nunique"), NQI平均分位=("nqi_pct", "mean"), TFP平均分位=("tfp_pct", "mean"))
                    st.write(f"2015–2024 年共 {len(grouped):,} 条记录，按年度、行业和象限汇总企业数及 NQI、TFP 平均分位。")
                    csv_download("下载 CSV", "行业象限基准.csv",
                                 grouped.rename(columns={"year": "年份", "sector_name": "行业", "quadrant": "象限"}))
        credits = st.container(key="catalog_credits", gap=None)
    with credits.container(key="band_resource_citation", gap=None):
        st.subheader("规范引用")
        citations = {
            'GB/T 7714-2015': '华侨大学大学生创新训练项目组. 中国上市公司耐心资本与新质生产力开放基准数据集（2015—2024）[DS/OL]. 1.1 版. 泉州: 华侨大学, 2026.',
            'APA 7th': 'Huaqiao University Innovation Research Group. (2026). China A-Share Patient Capital and New Quality Productive Forces Open Benchmark Dataset (2015–2024) (Release 1.1) [Data set]. Huaqiao University.',
            'BibTeX': '@dataset{hqu_patient_capital_2026,\n  author    = {{华侨大学大学生创新训练项目组}},\n  title     = {中国上市公司耐心资本与新质生产力开放基准数据集（2015—2024）},\n  year      = {2026},\n  publisher = {华侨大学},\n  version   = {1.1}\n}',
        }
        fmt = st.radio("引用格式", list(citations), horizontal=True, label_visibility="collapsed")
        copy_citation(data={"text": citations[fmt], "format": fmt}, key="resource_citation", width="stretch")
    with credits.container(key="catalog_license", gap=None):
        st.subheader("开源许可")
        st.html("""<dl class="catalog-license">
        <div><dt>公开版本</dt><dd>Release 1.1（2015–2024）</dd></div>
        <div><dt>平台代码</dt><dd>MIT License</dd></div>
        <div><dt>数据与词典</dt><dd>CC BY-NC 4.0</dd></div>
        <div><dt>公开范围</dt><dd>不含原始个股底层表</dd></div>
        </dl>""")


def render_policy():
    capital, innovation, green = "耐心资本与中长期资金", "新质生产力与科创", "绿色金融"
    events = [
        (2017, green, "国务院常务会议", "在浙、赣、粤、黔、新五省区的部分地方设绿色金融改革创新试验区。",
         "企业可查询当地绿色融资试点。比较企业时，应区分试点城市与省内其他地区。",
         "https://www.mof.gov.cn/zhengwuxinxi/caizhengxinwen/201706/t20170615_2623473.htm"),
        (2020, green, "第七十五届联合国大会一般性辩论", "中国提出力争于 2030 年前实现碳达峰、努力争取 2060 年前实现碳中和。",
         "阅读减排计划时，可核查企业是否披露排放基准年、分期目标及改造预算。",
         "https://www.mfa.gov.cn/ziliao_674904/zyjh_674906/202009/t20200922_7946253.shtml"),
        (2021, green, "中国人民银行创设碳减排支持工具", "向金融机构提供低成本资金，支持清洁能源、节能环保与碳减排技术。",
         "企业可向银行咨询符合条件的项目贷款。公众可查阅贷款带动的减排量。",
         "https://jrj.sh.gov.cn/ZXYW178/20211109/c876ad624f48464cb92892bf4321cf59.html"),
        (2023, innovation, "黑龙江考察首次提出“新质生产力”", "提出整合科技创新资源，发展战略性新兴产业和未来产业。",
         "分析创新能力时，可一起看研发人才、技术成果及这些成果在生产中的应用。",
         "https://www.news.cn/politics/leaders/2023-09/10/c_1129855743.htm"),
        (2023, capital, "中央金融工作会议", "部署科技金融、绿色金融、普惠金融、养老金融、数字金融五篇大文章。",
         "科创和绿色项目可梳理融资需求，向金融机构说明研发周期、资金用途和回收期。",
         "https://www.miit.gov.cn/xwdt/szyw/art/2023/art_3eb8faebee584407b0d788880a0c1748.html"),
        (2024, innovation, "4 月 30 日中央政治局会议", "中央政治局会议首次明确提出发展风险投资、壮大耐心资本。",
         "科创企业选择投资人时，可比较基金存续期与技术从研发到量产所需的时间。",
         "https://www.12371.cn/2024/05/02/ARTI1714629965929580.shtml"),
        (2024, capital, "党的二十届三中全会《决定》", "部署发展天使投资、风险投资和私募股权投资，发挥政府投资基金作用。",
         "企业可按种子期、成长期匹配资金来源，重点了解投资期限与退出安排。",
         "https://www.miit.gov.cn/xwdt/szyw/art/2024/art_7ba61714bf074c29b0135ddfe4c1e7cd.html"),
        (2024, capital, "《关于推动中长期资金入市的指导意见》", "中央金融办、中国证监会部署打通社保、保险、理财等资金入市堵点。",
         "观察股东结构变化时，可按资金类型跟踪长期机构的权益配置和持股期限。",
         "https://www.csrc.gov.cn/csrc/c100028/c7508981/content.shtml"),
        (2025, capital, "六部门《关于推动中长期资金入市工作的实施方案》", "细化保险、社保等资金的长周期考核，推动公募基金提高权益配置。",
         "投资者可查看机构的业绩考核期限，例如全国社保基金采用五年以上的考核周期。",
         "https://www.mof.gov.cn/zhengwuxinxi/caizhengxinwen/202501/t20250122_3954850.htm")]
    st.subheader("权威公开政策脉络")
    with st.container(key="controls_policy"):
        selected = st.selectbox("政策主题", ["全部", capital, innovation, green], width=300)
    columns = ["年份", "主题", "政策或会议", "核心导向与对企业/投资者的影响", "来源"]
    header = "".join(f'<th scope="col">{label}</th>' for label in columns)
    rows = []
    for year, topic, title, direction, impact, url in events:
        if selected == "全部" or selected == topic:
            rows.append(
                f'<tr><td>{year}</td><td>{html.escape(topic)}</td><td>{html.escape(title)}</td>'
                f'<td>{html.escape(direction)} {html.escape(impact)}</td>'
                f'<td><a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener" '
                f'aria-label="查看来源 · {html.escape(title, quote=True)}">查看来源</a></td></tr>'
            )
    st.markdown(f'<table class="guide-table policy-table"><thead><tr>{header}</tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table>', unsafe_allow_html=True)


def render_public_faq():
    st.subheader("核心概念通俗科普 FAQ")
    questions = [
        ("什么是耐心资本？和短期资金有什么区别？",
         "一项技术可能需要几年试验才能形成收入。耐心资本愿意承担这段时间的风险，按研发里程碑和长期回报评价进展。短期资金对近期价格、业绩和退出时点更敏感。"),
        ("为什么用主动权益基金连续持股 ≥12 个季度（3 年）衡量行为维？",
         "连续十二季出现于持股记录，意味着同一主动投资者至少跨过三个年度观察期。这个门槛为比较公司的资金陪伴时长提供统一口径。季度记录只能观察持仓，无法直接判断投资动机。"),
        ("为什么只数关键词词频难以判断企业是否践行长期主义？",
         "“重视创新”重复十次也没有说明资金投向。先找项目、期限、预算和考核条件，再查后续年度的投入与进度。词频有助于定位相关段落，语义评分和行为数据可帮助交叉核验。"),
        ("新质生产力（NQI）为什么从四个维度选这八项指标？",
         "四个维度分别回答谁来创新、用什么生产、在哪些领域创新，以及成果质量如何。每个维度取两项可观测指标，兼顾人才、资产、绿色和数字技术及专利质量。下方口径表列出八项指标。"),
        ("学者、企业与普通公众如何免费、合规地复用平台的数据与工具？",
         "学者可下载聚合表复现比较，企业可用行业分位标尺自测，公众可使用文本诊断工坊。复用数据与词典须遵循 CC BY-NC 4.0，注明作者、版本、许可及所作修改，限非商业用途。复用 MIT 许可代码须保留版权及许可声明。引用格式见“开放数据与引用”。"),
    ]
    for question, answer in questions:
        with st.expander(question):
            st.write(answer)


def render_resources():
    data, methods, policy = st.tabs(["数据与引用", "指标口径", "政策与问答"], on_change="rerun", key="resources_view")
    if data.open:
        with data:
            render_downloads()
    if methods.open:
        with methods, st.container(key="methods_sheet", gap=None):
            render_methods()
            with st.expander("样本范围与更新记录"):
                st.write("2015–2024 年 A 股非金融企业主样本共 36,137 个公司年度，其中严格 NQI 有效观测 21,451 个。")
                st.write("Release 1.1 已完成 41,636 份年报的 FinBERT 推理，得到 41,628 份有效评分。129 份官方 PDF 核验的 Spearman 相关系数为 0.878。")
                st.write("后续计划更新年度面板并公开分析复现脚本。")
    if policy.open:
        with policy:
            with st.container(key="policy_sheet", gap="small"):
                render_policy()
            with st.container(key="policy_faq", gap=None):
                render_public_faq()


def go_page(name):
    open_view(name)


case_chart = st.components.v2.component(
    "patient_capital_example",
    html='<div id="case-history"></div>',
    js=(APP_DIR / "case_history.js").read_text(encoding="utf-8-sig"),
    css=(APP_DIR / "case_history.css").read_text(encoding="utf-8-sig"),
)


@st.cache_data(show_spinner=False)
def example_rows(frame):
    # Only publish decile midpoints for a fixed set of companies with complete annual data.
    eligible = frame[(frame.sector_name == "制造业") & frame.year.between(2015,2024)]
    summary = eligible.groupby("anon_code").agg(years=("year","nunique"), usable=("nqi_pct","count"),
                                                groups=("ind_fe_code","nunique"))
    codes = summary.query("years == 10 and usable == 10 and groups == 1").index
    panel = eligible[eligible.anon_code.isin(codes)]
    return {code: group.sort_values("year").nqi_pct.map(bucket_mid).astype(int).tolist()
            for code, group in panel.groupby("anon_code")}


def view_company(code, year):
    st.session_state.diagnosis_target = (code, year)
    go_page("企业诊断")


def next_example():
    st.session_state.example_number = st.session_state.get("example_number",0)+1
    st.session_state.case_year = 2024


def render_home():
    frame = need_data("real_desensitized_firms.csv")
    paths = example_rows(frame) if not frame.empty else {}
    examples = [c for c in ["ENT-C13-004", "ENT-C22-002", "ENT-C26-013", "ENT-C26-018"] if c in paths]
    code = examples[st.session_state.get("example_number",0)%len(examples)] if examples else None
    case_year = st.session_state.get("case_year", 2024)
    with st.container(key="research_home",gap=None):
        text, graphic = st.columns([.438,.562], gap=None, vertical_alignment="top")
        with text,st.container(key="home_text",gap=None):
            st.html('''<h1 class="research-question">耐心资本何以<br>驱动新质生产力？</h1>
            <p class="plain-question">耐心资本，是愿意陪伴企业长期发展的资金。</p>
            <p class="investigation">我们从 A 股非金融企业的年报中识别长期投入计划，对照主动基金是否连续持股三年，再比较企业次年的研发投入、专利申请和生产效率。</p>''')
            with st.container(key="home_actions",horizontal=True, vertical_alignment="center",gap="small"):
                if code:
                    st.button(f"查看 {case_year} 年企业诊断",type="primary",on_click=view_company,args=(code,case_year),key="open_case")
                else:
                    st.button("企业诊断",type="primary",on_click=go_page,args=("企业诊断",),key="open_case")
                st.button("比较次年表现",type="tertiary",on_click=go_page,args=("因子回测",),key="open_factor")
            with st.container(key="home_anchors",gap=None):
                st.html('''<dl class="sample-strip" aria-label="研究样本与覆盖年份">
                    <div><dt>公司年度</dt><dd>36,137</dd></div>
                    <div><dt>FinBERT 评分</dt><dd>41,628 <small>份</small></dd></div>
                    <div><dt>十年跨度</dt><dd>2015–2024</dd></div>
                </dl>''')
        with graphic, st.container(key="home_graphic",gap=None):
            if not code:
                st.info("暂无完整的企业年度记录。可通过企业诊断查阅已有年份。")
            else:
                sample=frame[frame.anon_code.eq(code)].sort_values("year")
                with st.container(key="case_toolbar",horizontal=True,vertical_alignment="center", gap=None):
                    st.html('<h2 class="case-title">一家制造业企业的十年</h2>')
                    st.button("换一家",key="next_case",on_click=next_example,type="tertiary")
                data = {"code":code,"province":str(sample.iloc[-1].province),"values":paths[code],"year":case_year,
                        "lines":[vals for name,vals in paths.items() if name!=code],
                        "held":[bool(v==1) for v in sample.has_long_active_fund],
                        "words":[bool(v>=60) if pd.notna(v) else None for v in sample.text_display_pct]}
                st.session_state["_guide_case"]=code
                current_result(f"深色线是 {code} 的新质生产力行业分位。它在 {case_year} 年处于{pct_to_plain(sample.loc[sample.year.eq(case_year),'nqi_pct'].iloc[0])}。"
                               "浅线代表其余展示企业。每个点取分位区间的中点，这张图只能说明个案。")
                case_chart(data=data,key="home_year_view",width="stretch",
                           on_select_year_change=lambda: choose_chart_year("home_year_view", "case_year", range(2015, 2025)))
    render_reader(frame, load_csv("real_backtest_panel.csv"), len(paths), QUADRANTS, FACTOR_EXAMPLES["green"])
    with st.expander("项目名称与研究方法", key="home_project"):
        st.write("华侨大学大学生创新训练项目《耐心资本何以驱动新质生产力？——基于 FinBERT“真伪”识别的测度与因果识别》")
        st.write("FinBERT 对年报逐句评分，帮助区分长期投入计划和原则表态。行为维度考察主动基金是否连续持股至少 12 个季度。")
        st.write("新质生产力指数综合研发人员占比、设备和无形资产、绿色与数字专利、创新质量等八项指标。行业分位反映相对位置，单家企业的轨迹和组间差异都不能单独证明因果关系。")


def main():
    st.html(APP_DIR / "design.css")
    st.html(APP_DIR / "research_guide.css")
    for stylesheet in ("macro_fixes.css", "firm_fixes.css", "welch_tables.css", "interface.css",
                       "surfaces.css", "actions.css", "table_readability.css", "hero_detail.css", "catalog.css", "discovery.css"):
        if (APP_DIR / stylesheet).exists():
            st.html(APP_DIR / stylesheet)
    routes = {
        "研究首页": render_home,
        "企业诊断": render_enterprise,
        "因子回测": render_backtest,
        "文本识别": render_semantics,
        "言行象限": render_quadrants,
        "宏观数据": render_macro,
        "开放资源": render_resources,
    }
    if "active_page" not in st.session_state:
        view = st.query_params.get("view")
        st.session_state.active_page = {"firm":"企业诊断", "backtest":"因子回测", "text":"文本识别", "macro":"宏观数据", "resources":"开放资源", "quadrants":"言行象限"}.get(view, "研究首页")
        if view=="text" and st.query_params.get("example") in TEXT_SAMPLES:
            st.session_state.update(live_text=TEXT_SAMPLES[st.query_params["example"]],_verdict_demo=True)
        if view == "backtest" and st.query_params.get("example") in FACTOR_EXAMPLES:
            mode, label = FACTOR_EXAMPLES[st.query_params["example"]]
            st.session_state.update(bt_mode=mode, bt_target=label)
    page = st.session_state.active_page
    # Keep refresh on the chosen page without putting questions or uploaded content in URLs.
    links = {"企业诊断":"firm", "因子回测":"backtest", "文本识别":"text", "宏观数据":"macro",
             "开放资源":"resources", "言行象限":"quadrants"}
    if st.query_params.get("view") != links.get(page):
        params = st.query_params.to_dict()
        params.pop("example",None)
        params.pop("view",None)
        if page in links:
            params["view"]=links[page]
        st.query_params.from_dict(params)
    if page not in routes:
        page = "研究首页"
    with st.container(key="mast", gap=None):
        mast, menu = st.columns([.30, .70], vertical_alignment="center", gap=None)
        with mast:
            st.html('''<div class="identity">
            <div class="mark" aria-hidden="true"><i></i><i></i><i></i></div>
            <div><strong>耐心资本</strong><span>新质生产力研究平台</span></div></div>''')
        with menu, st.container(key="navigation", horizontal=True, horizontal_alignment="right", gap=None):
            for idx, name in enumerate(["研究首页","企业诊断","因子回测","文本识别","数据探索","开放资源"]):
                if name=="数据探索":
                    inside=page in ("言行象限","宏观数据")
                    with st.popover("数据探索",key=f"explore_nav_{list(routes).index(page)}",type="primary" if inside else "secondary"):
                        st.html('<span class="explore-popover-marker" hidden></span>')
                        for view in ("言行象限","宏观数据"):
                            st.button(view,key="browse_"+view,on_click=go_page,args=(view,),width="stretch",type="tertiary")
                else:
                    st.button(name, key=f"navigate_{idx}", type="primary" if page == name else "secondary",
                              on_click=go_page, args=(name,))
            others = ("文本识别", "言行象限", "宏观数据", "开放资源")
            with st.popover(page if page in others else "更多", key=f"compact_menu_{list(routes).index(page)}",
                            type="primary" if page in others else "secondary"):
                for view in others:
                    st.button(view, key="compact_"+view, on_click=go_page, args=(view,),
                              type="tertiary", width="stretch")
        macro = load_csv("real_macro_landscape.csv")
        provinces = macro_frames(macro)[0] if not macro.empty else macro
        render_search(load_csv("real_desensitized_firms.csv"), provinces, {field: factor_choice(field) for field in TARGETS.values()})
    st.session_state.update(_guide_fact="", _guide_annual={}, _guide_case=None)
    with st.container(key=f"route_{list(routes).index(page)}", gap=None):
        if page=="开放资源":
            st.html(f'<h1 class="page-title">{page}</h1>')
        routes[page]()
    render_guide(page)
    st.html('<footer class="research-footer"><b>华侨大学大学生创新训练项目</b>'
            '<span>公开数据采用汇总统计与脱敏分位。研究结果仅供学术交流，不构成投资建议。</span></footer>')


if __name__ == "__main__":
    main()



