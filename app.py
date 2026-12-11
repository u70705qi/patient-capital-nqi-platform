"""耐心资本研究展示平台 v9 / Release 1.1，公开数据采用脱敏口径。"""
from __future__ import annotations

import hashlib
import html
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from scipy import stats
from finbert_live import DIM_LEXICON, EXAMPLES, FROZEN_THRESHOLD, analyze_text, model_available, sentence_card

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[2] if len(APP_DIR.parents) > 2 else APP_DIR
if APP_DIR.parent.name == "outputs":
    PROJECT_ROOT = APP_DIR.parent.parent
REAL_TEXT_PATH = PROJECT_ROOT / "outputs" / "文本推理" / "公司年文本得分_正式.csv"
DICT_BASE_PATH = PROJECT_ROOT / "outputs" / "全量文本批量推理" / "company_year_dict_baseline.csv"
UNIFIED_PANEL_PATH = PROJECT_ROOT / "outputs" / "基础面板状态与行业统一" / "基础面板_行业统一与状态补缺.csv"
COLORS = ["#0F2A4A", "#0D9488", "#D97706", "#DC2626", "#64748B"]
QUADRANTS = ["实质性耐心型（双高）", "高文本低行为（需防口号化）", "低调务实型（长期资金陪伴）", "常规均衡型"]
QUAD_COLORS = dict(zip(QUADRANTS, [COLORS[1], COLORS[3], COLORS[0], COLORS[4]]))
TIERS = ["无连续12季主动持股", "长期持股·低档(T1)", "长期持股·中档(T2)", "长期持股·高档(T3)"]
PAGE_LEADS = {
    "01 宏观数据": "查看 2015–2024 年 36,137 条 A 股非金融主样本的新质生产力与长期资金宏观分布，支持行业/区域格局、31 省市排行、多地区十年对比及单省深度画像。",
    "02 文本诊断": "在线识别年报 MD&A 或战略文本属于“实质性真长期”还是“口号式伪长期”，查阅 FinBERT 与传统词典法的实证评测对比及年报披露实操指南。",
    "03 言行象限": "将“年报文本长期承诺”与“主动权益基金连续 12 季持股”交叉分型，识别言行合一与疑似口号化企业群体，支持一键下钻至单企体检。",
    "04 企业体检": "深度查看脱敏样本企业的四维新质生产力画像与同业横向对标；也可切换至“真实指标对标自测仪”，输入自家经营研发原值自动换算真实行业排名。",
    "05 开放资源": "按上年耐心资本分组，比较企业次年的资本开支、专利、研发与生产力。可下载五项公开资源，并查阅相关政策、数据口径与引用格式。",
}
PAGES = list(PAGE_LEADS)
CORE = {"nqi_pct": "NQI", "tfp_pct": "TFP", "rd_pct": "研发", "text_display_pct": "文本", "beh_display_pct": "行为"}
DIMS = {"dim_labor_pct": "劳动者", "dim_capital_pct": "劳动资料", "dim_object_pct": "劳动对象", "dim_greenq_pct": "绿色与质量"}

st.set_page_config(page_title="耐心资本 · 新质生产力研究平台", page_icon="▪", layout="wide", initial_sidebar_state="collapsed")
pio.templates["research"] = go.layout.Template(layout=dict(
    colorway=COLORS, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
    font=dict(family="Arial, Microsoft YaHei, sans-serif", color="#1E293B"),
    xaxis=dict(showgrid=False, showline=True, linecolor="#CBD5E1", zeroline=False),
    yaxis=dict(showgrid=True, gridcolor="#EEF2F6", zerolinecolor="#EEF2F6"),
    polar=dict(bgcolor="#FFFFFF", radialaxis=dict(gridcolor="#EEF2F6"),
               angularaxis=dict(gridcolor="#EEF2F6"))))
pio.templates.default = "plotly_white+research"
px.defaults.color_discrete_sequence = COLORS


def tab_lead(text):
    st.markdown(f'<p class="tab-lead">{html.escape(text)}</p>', unsafe_allow_html=True)


def chart(fig, height=390, margin=None, bottom_legend=False):
    fig.update_layout(height=height, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                      margin=margin or dict(l=20, r=20, t=48, b=36),
                      legend=dict(title_text="", orientation="h", yanchor="top" if bottom_legend else "bottom", y=-.09 if bottom_legend else 1.02, xanchor="left", x=0))
    st.plotly_chart(fig, width="stretch", theme=None)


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
    choice = container.selectbox(label, ["全部"] + sorted(frame[column].dropna().unique().tolist()), key=key)
    return frame if choice == "全部" else frame[frame[column] == choice]


def diagnosis(row):
    suggestions = {
        QUADRANTS[0]: "文本承诺与长期资金陪伴同时处于较高展示区间，可继续核查研发项目里程碑及持续投入。",
        QUADRANTS[1]: "长期叙事较强，但缺少连续长期主动持股支持，需防口号化；建议核查资本开支持续性与研发平滑度。",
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


def render_enterprise():
    df = need_data("real_desensitized_firms.csv")
    if df.empty:
        return
    if "diagnosis_target" in st.session_state:
        st.session_state.firm_mode = "脱敏样本库诊断与同业对标"
    with st.container(key="controls_firm_mode"):
        mode = st.radio("体检模式", ["脱敏样本库诊断与同业对标", "企业真实指标对标自测仪"], horizontal=True, key="firm_mode")
    if mode == "企业真实指标对标自测仪":
        tab_lead("输入企业的八项经营与研发指标，估算行业分位并查看距前 20% 门槛的差额。")
        render_simulator(df)
        return
    tab_lead("选择脱敏企业和年份，查看四维画像，并与同年同行企业对照。")
    selection = st.session_state.pop("diagnosis_target", None)
    if selection is None and "firm_code" not in st.session_state:
        latest = df[df.year == df.year.max()]
        candidates = latest[latest.quadrant == QUADRANTS[0]]
        if not candidates.empty:
            best = candidates.sort_values(["nqi_pct", "anon_code"], ascending=[False, True]).iloc[0]
            selection = best.anon_code, int(best.year)
    if selection:
        st.session_state.update(firm_sector="全部", firm_quad="全部",
                                firm_code=selection[0], firm_year=selection[1])
    with st.container(key="controls_firm_selection"):
        cols = st.columns(4)
        sub = choose_filter(cols[0], "行业门类", df, "sector_name", "firm_sector")
        sub = choose_filter(cols[1], "四象限类型", sub, "quadrant", "firm_quad")
        if sub.empty:
            st.info("此筛选组合暂无企业。")
            return
        firm = cols[2].selectbox("脱敏企业编号", sorted(sub.anon_code.unique()), key="firm_code")
        selected = sub[sub.anon_code == firm]
        year = cols[3].selectbox("诊断年份", sorted(selected.year.unique(), reverse=True), key="firm_year")
        row = selected[selected.year == year].iloc[0]
        history = selected.sort_values("year")
        peers = df[(df.year == year) & (df.ind_sector == row.ind_sector) & (df.anon_code != firm)].set_index("anon_code", drop=False)
        choice = st.selectbox("同业对标企业（可选）", ["不开启对标", *sorted(peers.index)],
                              format_func=lambda code: f"{code} · {peers.at[code, 'quadrant']}" if code in peers.index else code)
        peer = peers.loc[choice] if choice in peers.index else None
    with st.container(key="band_firm_overview"):
        head_l, head_r = st.columns([3.9, 1.15], vertical_alignment="center")
        tags = [row.quadrant, row.sector_name, row.ind_fe_code, row.province, row.ownership,
                "高新企业" if row.high_tech == 1 else "非高新标记", "绿色金改试点" if row.green_fin_zone == 1 else "非绿色金改试点"]
        pills = "".join(f'<span class="tag">{html.escape(str(tag))}</span>' for tag in tags)
        head_l.markdown(f'<section class="profile"><div><b>{html.escape(firm)} · {year}</b> '
                        f'<span class="grade" title="学术分位定位映射，非商业投资评级">{research_grade(row)}</span></div>'
                        f'<div>{pills}</div></section>', unsafe_allow_html=True)
        head_r.download_button("导出诊断简报", data=report_markdown(row, peer),
                               file_name=f"{firm}_{year}_诊断简报.md", mime="text/markdown", width="stretch")
        source = "全量正式 FinBERT" if row.has_formal_finbert == 1 else "当年正式评分缺失"
        holding = "有" if row.has_long_active_fund == 1 else "无"
        render_stat_strip([card("NQI 新质生产力", pct_to_plain(row.nqi_pct), pct_to_sub(row.nqi_pct)),
                         card("TFP 全要素生产率", pct_to_plain(row.tfp_pct), pct_to_sub(row.tfp_pct), "teal"),
                         card("研发投入强度", pct_to_plain(row.rd_pct), pct_to_sub(row.rd_pct), "amber"),
                         card("耐心资本文本维", pct_to_plain(row.text_display_pct), pct_to_sub(row.text_display_pct), "slate")])
        overview = [f"文本来源：{source}", f"连续 12 季主动基金持股：{holding}"]
        if pd.notna(row.pci_z_pct):
            overview.append(f"双维 Z 等权综合排名：{pct_to_plain(row.pci_z_pct)}")
        st.caption(" · ".join(overview))
    with st.container(key="band_firm_charts"):
        left, right = st.columns(2)
        left.subheader("NQI 四维 × 耐心资本双维对标", help="雷达图展示区间中点。行为维按连续长期主动持股情况映射。")
        heading, control = right.columns([1, 1])
        heading.subheader("当期指标定位" if len(history) < 2 else "2015–2024 历年演变")
        view = control.selectbox("走势视角", ["核心指标走势", "NQI 四维度拆解演变"], label_visibility="collapsed")
        left, right = st.columns(2)
        with left:
            st.caption("文本维为全量正式 FinBERT 语义得分的同年度同行业分位。轮廓越靠外，排名越高，虚线标出行业中位数。")
            fields = RADAR
            labels = list(fields.values())
            values = [bucket_mid(row[k]) for k in fields]
            intervals = [pct_to_plain(row[k]) for k in fields]
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(r=values + values[:1], theta=labels + labels[:1], fill="toself", name=firm,
                                         customdata=intervals + intervals[:1], line_color=COLORS[0], fillcolor="rgba(15,42,74,.12)",
                                         hovertemplate="%{theta}：%{customdata}<extra>%{fullData.name}</extra>"))
            fig.add_trace(go.Scatterpolar(r=[50] * 7, theta=labels + labels[:1], name="行业中位数（50%）", line=dict(color=COLORS[4], dash="dash")))
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], tickvals=[20, 40, 60, 80])), showlegend=True)
            if peer is not None:
                mids = [bucket_mid(peer[k]) for k in fields]
                bins = [pct_to_plain(peer[k]) for k in fields]
                fig.add_trace(go.Scatterpolar(r=mids + mids[:1], theta=labels + labels[:1], name=choice,
                                              line_color=COLORS[1], fill="toself", fillcolor="rgba(13,148,136,.14)",
                                              customdata=bins + bins[:1], hovertemplate="%{theta}：%{customdata}<extra>%{fullData.name}</extra>"))
            chart(fig, 420, dict(l=64, r=64, t=38, b=68), bottom_legend=True)
        with right:
            fields = CORE if view == "核心指标走势" else DIMS
            fig = go.Figure()
            if len(history) < 2:
                values = {label: bucket_mid(row[key]) for key, label in fields.items() if pd.notna(row[key])}
                fig.add_bar(x=list(values.values()), y=list(values), orientation="h")
                fig.update_xaxes(range=[0, 100], title="分位区间中点")
                st.caption("该脱敏样本当前仅含 1 个有效年度，改以当期分位定位展示")
            else:
                for field, title in fields.items():
                    fig.add_trace(go.Scatter(x=history.year, y=history[field].map(bucket_mid), mode="lines+markers", name=title,
                                             customdata=history[field].map(pct_to_plain),
                                             hovertemplate="%{x} 年：%{customdata}<extra>%{fullData.name}</extra>"))
                fig.update_layout(yaxis=dict(range=[0, 100], title="分位区间中点"), xaxis_title="年份")
            chart(fig, 420)
    with st.container(key="band_firm_gap"):
        left_gap, right_bench = st.columns([1.3, 1], gap="large")
        with left_gap:
            st.subheader("NQI 四维强弱分布")
            for field, name in DIMS.items():
                mid = bucket_mid(row[field])
                note = pct_to_plain(mid)
                if pd.notna(mid):
                    note += f"（距行业中位数 {mid - 50:+.0f}）"
                st.progress(0 if pd.isna(mid) else int(mid), text=f"{name} · {note}")
            st.write(gap_summary(row))
        with right_bench:
            st.subheader("外部校标核验")
            st.caption("核验企业长期资本开支与研发投入的真实持续性")
            render_stat_strip([card(label, pct_to_plain(row[field], "早期滚动窗口暂无"), tone="slate")
                               for field, label in [("capex_pers_pct", "资本开支持续性"), ("rd_smooth_pct", "研发平滑度")]])
        if peer is not None:
            st.divider()
            st.subheader("同业双企六维分位对照")
            st.dataframe(pd.DataFrame({"对标维度": list(RADAR.values()),
                                       firm: [pct_to_plain(row[k]) for k in RADAR],
                                       choice: [pct_to_plain(peer[k]) for k in RADAR]}), hide_index=True, width="stretch",
                         column_config={"对标维度": st.column_config.TextColumn(width="medium")})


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
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "维度": st.column_config.TextColumn(width=80), "指标": st.column_config.TextColumn(width=180),
            "输入值": st.column_config.TextColumn(width=105), "行业 P50": st.column_config.TextColumn(width=105),
            "标杆 P80": st.column_config.TextColumn(width=105), "估计分位": st.column_config.TextColumn(width=75),
            "距 P80 差额": st.column_config.TextColumn(width=125)})
    with st.container(key="band_sim_radar"):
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
        fig = go.Figure()
        axes = list(ranks)
        for label, values in profiles:
            fig.add_scatterpolar(r=values + values[:1], theta=axes + axes[:1], name=label, mode="lines+markers")
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], tickvals=[20, 40, 60, 80])))
        chart(fig, 410, dict(l=64, r=64, t=54, b=46), bottom_legend=True)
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
    st.session_state.pop("upload_note", None)
    st.session_state["live_text"] = EXAMPLES[st.session_state["live_example"]]
    st.session_state.pop("live_result", None)


def import_text():
    upload = st.session_state.live_upload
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
                  "风险容忍度": "披露允许试错的预算、复核节点与退出标准。",
                  "绿色转型路线": "为绿色项目列出基准年、减排目标及年度测量方法。",
                  "长期价值描述": "列出受益对象、预期回报周期与后续跟踪指标。"}
    for dim, action in directions.items():
        if not hits[dim]:
            advice.append(f"{dim}未命中词典。{action}")
    if len(advice) < 2:
        supplements = ["为关键承诺附上可查证的预算或进度记录。", "下期披露实际结果与原定目标的差异。"]
        advice.extend(supplements[:2 - len(advice)])
    return advice[:4]


def render_live():
    with st.container(key="controls_live_text"):
        st.radio("一键对比示例（均为演示编写）", list(EXAMPLES), horizontal=True, key="live_example", on_change=set_example)
        if "live_text" not in st.session_state:
            st.session_state["live_text"] = EXAMPLES[next(iter(EXAMPLES))]
        st.file_uploader("上传 .txt / .md 文本文件（支持年报 MD&A、ESG 报告或战略草稿）",
                         type=["txt", "md"], key="live_upload", on_change=import_text)
        if st.session_state.get("upload_note"):
            st.caption(st.session_state.upload_note)
        body = st.text_area("粘贴 MD&A 段落", key="live_text", height=180, max_chars=30000)
        run, compare = st.columns(2)
        if run.button("运行真伪语义诊断", width="stretch", type="primary"):
            if not body.strip():
                st.session_state.pop("live_result", None)
                st.warning("请输入至少一个 6 字及以上的句段。")
            else:
                with st.spinner("正在分析句段；首次本地加载可能需要片刻…"):
                    st.session_state["live_result"] = (body, analyze_text(body))
        with st.expander("判定阈值稳健性试测"):
            unlocked = st.checkbox("解锁阈值做敏感性试测（0.05–0.50）")
            threshold = FROZEN_THRESHOLD
            if unlocked:
                threshold = st.slider("试测阈值", 0.05, 0.50, round(FROZEN_THRESHOLD, 4), 0.0001, format="%.4f")
            if unlocked:
                st.caption(f"试测按 {threshold:.4f} 判定。")
        if compare.button("一键对照：真长期 vs 伪口号", width="stretch"):
            with st.spinner("正在分析两段示例…"):
                st.session_state["live_pair"] = {name: analyze_text(EXAMPLES[name]) for name in list(EXAMPLES)[:2]}
    saved = st.session_state.get("live_result")
    results = list(st.session_state.get("live_pair", {}).values())
    if saved and saved[0] == body:
        results.append(saved[1])
    if results:
        messages = dict.fromkeys(
            f"正式 FinBERT 本地推理 · 冻结阈值 {FROZEN_THRESHOLD:.4f}" if r["mode"] == "finbert" else r["message"]
            for r in results)
        st.caption(" / ".join(messages))
    if "live_pair" in st.session_state:
        for col, (name, sample) in zip(st.container(key="band_live_pair").columns(2), st.session_state["live_pair"].items()):
            with col:
                st.subheader(name)
                values = pd.Series([r["FinBERT 概率"] for r in sample["rows"]], dtype=float).dropna()
                render_stat_strip([card("FinBERT 真长期均分", f"{values.mean():.4f}" if len(values) else "未提供"),
                                 card("实质句 / 已评分句", f"{int((values >= threshold).sum())} / {len(values)}" if len(values) else "未提供", f"阈值 {threshold:.4f}", "teal"),
                                 card("五维词典命中", sum(sample["hits"].values()), "全文累计次数", "amber")])

    if not saved:
        return
    if saved[0] != body:
        st.info("文本已修改，请重新运行以更新诊断。")
        return
    result = saved[1]

    if not result["rows"]:
        st.warning("过滤少于 6 字的残片后，无可分析句段。")
        return
    table = pd.DataFrame(result["rows"])
    probs = pd.to_numeric(table["FinBERT 概率"], errors="coerce").dropna()
    hits = sum(result["hits"].values())
    if probs.empty:
        conclusion = "无可评分句段" if result["mode"] == "finbert" else "仅词典扫描"
    elif hits >= 5 and probs.mean() < threshold:
        conclusion = "疑似口号化"
    elif (probs >= threshold).mean() >= 0.5:
        conclusion = "以实质性长期表述为主"
    else:
        conclusion = "长期证据有限"
    with st.container(key="band_live_summary"):
        render_stat_strip([card("FinBERT 真长期概率均值", f"{probs.mean():.4f}" if len(probs) else "未提供"),
                         card("实质性长期句占比", f"{(probs >= threshold).mean():.1%}" if len(probs) else "未提供", f"p ≥ {threshold:.4f}", "teal"),
                         card("五维词典总命中次数", hits, "全文累计", "amber"),
                         card("真伪识别结论", conclusion, "阈值敏感性试测" if unlocked else "正式冻结口径", "slate")])
        st.caption(f"去重后 {len(table)} 个有效句段，已评分 {len(probs)} 句。均值与占比仅使用已评分句。")
    with st.container(key="band_live_charts"):
        left, right = st.columns(2)
        with left:
            st.subheader("逐句 FinBERT 概率")
            if probs.empty:
                st.info("暂无模型概率。")
            else:
                fig = go.Figure(go.Bar(x=table.loc[probs.index, "序号"], y=probs,
                                       marker_color=np.where(probs >= threshold, COLORS[1], COLORS[2])))
                fig.add_hline(y=FROZEN_THRESHOLD, line_dash="dash", line_color=COLORS[3], annotation_text="冻结 0.1478")
                if unlocked and abs(threshold - FROZEN_THRESHOLD) > .00005:
                    fig.add_hline(y=threshold, line_dash="dot", line_color=COLORS[0], annotation_text=f"试测 {threshold:.4f}")
                fig.update_layout(yaxis_range=[0, 1], xaxis_title="句段序号", xaxis_dtick=1)
                chart(fig, 330)
        with right:
            st.subheader("五大维度词典命中")
            fig = go.Figure(go.Bar(x=list(result["hits"].values()), y=list(result["hits"]), orientation="h", marker_color=COLORS[1]))
            fig.update_xaxes(dtick=1, title="命中次数")
            chart(fig, 330)
    with st.container(key="band_live_detail"):
        st.subheader("去口号化披露改进建议")
        for tip in disclosure_advice(result["hits"], probs, threshold):
            st.markdown(f'<div class="advice">{tip}</div>', unsafe_allow_html=True)
        for i, probability in probs.items():
            table.at[i, "真伪判定"] = "实质性长期表述" if probability >= threshold else "常规 / 未充分呈现长期表述"
        st.subheader("逐句明细")
        summary = table[["序号", "FinBERT 概率", "真伪判定", "词典命中维度", "词典命中次数"]].copy()
        summary["FinBERT 概率"] = pd.to_numeric(summary["FinBERT 概率"], errors="coerce").round(4)
        csv_download("导出逐句诊断明细（CSV）", "逐句诊断.csv", summary)
        st.dataframe(summary, width="stretch", hide_index=True, column_config={
            "FinBERT 概率": st.column_config.ProgressColumn(min_value=0., max_value=1., format="%.4f")})
        st.subheader("逐句语义诊断")
        for record in table.to_dict("records"):
            st.markdown(sentence_card(record, threshold), unsafe_allow_html=True)


def scatter_fraction(code, axis):
    digest = hashlib.sha256(f"{axis}/{code}".encode()).digest()
    return int.from_bytes(digest[:4], "big") / (2**32 - 1)


def quadrant_scatter(sub, shares, focused):
    points = sub[["anon_code", "sector_name", "province", "quadrant"]].copy()
    text_low = sub.text_display_pct.map(bucket_mid) - 5
    y_fraction = points.anon_code.map(lambda code: scatter_fraction(code, "y"))
    points["x"] = text_low + .8 + 8.4 * points.anon_code.map(lambda code: scatter_fraction(code, "x"))
    points["y"] = 12 + 26 * y_fraction
    points["holding"] = "暂无连续 12 季持股"
    held = sub.has_long_active_fund.eq(1)
    if held.any():
        # The four positive display deciles (60–100) share the upper band in rank order.
        holding_rank = sub.loc[held, "beh_display_pct"]
        held_low = holding_rank.map(bucket_mid) - 5
        points.loc[held, "y"] = 56 + (held_low - 60 + 10 * y_fraction[held]) * 42 / 40
        points.loc[held, "holding"] = "有连续 ≥12 季持股（展示分位 " + holding_rank.map(pct_to_interval) + "）"
    points["diameter"] = 6 + sub.nqi_pct.map(bucket_mid).fillna(0) * .075
    for field in ("text_display_pct", "nqi_pct", "tfp_pct"):
        points[field] = sub[field].map(pct_to_plain)

    fig = go.Figure()
    hover_fields = ["sector_name", "province", "text_display_pct", "holding", "nqi_pct", "tfp_pct"]
    for quadrant in sorted(QUADRANTS, key=lambda name: name == focused):
        rows = points[points.quadrant == quadrant]
        selected = quadrant == focused
        muted = focused is not None and not selected
        fig.add_scatter(
            x=rows.x, y=rows.y, mode="markers", name=quadrant,
            marker=dict(size=rows.diameter * (1.15 if selected else 1),
                        color="#CBD5E1" if muted else QUAD_COLORS[quadrant],
                        opacity=.20 if muted else .90 if selected else .72,
                        line=dict(width=.6, color="#FFFFFF")),
            hovertext=rows.anon_code, customdata=rows[hover_fields],
            hovertemplate=("%{hovertext}<br>%{customdata[0]} · %{customdata[1]}<br>"
                           "文本承诺：%{customdata[2]}<br>连续持股：%{customdata[3]}<br>"
                           "NQI：%{customdata[4]} · TFP：%{customdata[5]}<extra></extra>"))

    corners = [
        (60, 100, 50, 108, "rgba(13, 148, 136, 0.055)", "实质性耐心型（双高）"),
        (60, 100, 0, 50, "rgba(220, 38, 38, 0.045)", "高文本低行为（需防口号化）"),
        (0, 60, 50, 108, "rgba(15, 42, 74, 0.045)", "低调务实型（资金陪伴）"),
        (0, 60, 0, 50, "rgba(148, 163, 184, 0.05)", "常规均衡型"),
    ]
    for quadrant, (x0, x1, y0, y1, tint, label) in zip(QUADRANTS, corners):
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1,
                      fillcolor=tint, layer="below", line_width=0)
        fig.add_annotation(x=1.5 if x0 == 0 else 98.5, y=104 if y0 == 50 else 3.5,
                           xanchor="left" if x0 == 0 else "right", showarrow=False,
                           font=dict(size=12, color="#334155"),
                           text=f"{label} · {shares[quadrant]:.1f}%")
    fig.add_vline(x=60, line_dash="dash", line_width=1, line_color=COLORS[4])
    fig.add_hline(y=50, line_dash="dash", line_width=1, line_color=COLORS[4])
    for y, label in [(52.8, "↑ 有连续 ≥12 季主动持股"), (47.0, "↓ 暂无连续 12 季主动持股")]:
        fig.add_annotation(x=1.5, y=y, text=label, xanchor="left", showarrow=False,
                           font=dict(size=11, color="#475569"))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="正式 FinBERT 语义得分（同年度同行业百分位）", range=[0, 100])
    fig.update_yaxes(title="长期主动资金连续持股（≥12 季）", range=[0, 108], showgrid=False,
                     tickvals=[25, 76], ticktext=["暂无连续持股", "有连续 ≥12 季持股"], automargin=True)
    return fig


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
    fig = go.Figure(go.Bar(
        y=names, x=means.round(1), orientation="h", marker_color=[QUAD_COLORS[q] for q in means.index],
        texttemplate="%{x:.1f}", textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>平均分位 %{x:.1f}<extra></extra>"))
    for name, value in zip(names, means):
        if pd.isna(value):
            fig.add_annotation(x=1, y=name, text="暂无观测", xanchor="left", showarrow=False,
                               font=dict(size=11, color="#64748B"))
    fig.add_vline(x=50, line_dash="dash", line_width=1, line_color="#94A3B8",
                  annotation_text="行业中位数 50", annotation_position="top",
                  annotation_yanchor="bottom", annotation_font_color="#475569")
    fig.update_yaxes(categoryorder="array", categoryarray=names, autorange="reversed", automargin=True)
    fig.update_xaxes(range=[0, 100], dtick=25)
    fig.update_layout(bargap=.45, showlegend=False)
    chart(fig, 240, dict(l=8, r=38, t=28, b=32))


def open_quadrant_firm():
    st.session_state.diagnosis_target = st.session_state.quad_firm, int(st.session_state.quad_year)
    st.session_state.active_page = PAGES[3]


def render_quadrants():
    df = need_data("real_desensitized_firms.csv")
    if df.empty:
        return
    cols = st.container(key="controls_quadrants").columns(4)
    year = cols[0].selectbox("定位年份", sorted(df.year.unique(), reverse=True), key="quad_year")
    sub = df[df.year == year]
    sub = choose_filter(cols[1], "行业门类", sub, "sector_name", "quad_sector")
    sub = choose_filter(cols[2], "产权性质", sub, "ownership", "quad_owner")
    located = sub.quadrant.isin(QUADRANTS) & sub.text_display_pct.notna()
    if not located.all():
        st.caption(f"当前筛选有 {int((~located).sum())} 家缺少正式文本评分。象限占比仅计入可定位企业。")
    sub = sub[located]
    if sub.empty:
        st.info("当前筛选无可定位象限的观测。")
        return
    view = cols[3].selectbox("视图模式", ["防重叠微抖动散点", "10×10 密度热力图"])
    summary = sub.groupby("quadrant").agg(
        企业数=("anon_code", "nunique"), 平均NQI分位=("nqi_pct", "mean"),
        平均TFP分位=("tfp_pct", "mean")).reindex(QUADRANTS)
    summary["企业数"] = summary["企业数"].fillna(0).astype(int)
    summary["企业占比"] = summary["企业数"] / summary["企业数"].sum() * 100
    summary = summary.reset_index()
    with st.container(key="band_quadrant_stats"):
        cards = []
        for row, descriptor, tone in zip(summary.itertuples(), ["双高", "需防口号", "资金陪伴", "双维常规"],
                                         ["teal", "red", "navy", "slate"]):
            label = row.quadrant.partition("（")[0]
            mean_rank = f"{row.平均NQI分位:.1f}" if pd.notna(row.平均NQI分位) else "暂无"
            note = f"{row.企业数:,} 家 · {descriptor} · NQI 均分位 {mean_rank}"
            cards.append(card(label, f"{row.企业占比:.1f}%", note, tone, dot=QUAD_COLORS[row.quadrant]))
        render_stat_strip(cards)
    with st.container(key="band_quad_chart"):
        if view.startswith("10"):
            st.subheader("年报文本承诺与长期资金持股密度")
            st.caption("横轴为全量正式 FinBERT 语义得分的同年度同行业分位。颜色越深，落入对应分位格的企业越多。")
            chart(density(sub.text_display_pct.map(pct_to_interval), sub.beh_display_pct.map(pct_to_interval),
                          "正式 FinBERT 同行业分位", "行为维展示分位"), 520)
        else:
            st.subheader("企业“年报文本承诺 × 长期资金持股”四象限定位图")
            st.caption("横轴为全量正式 FinBERT 语义得分的同年度同行业分位。第 60 百分位及以上为高文本组。纵轴虚线上方为主动基金连续持股至少 12 季的企业，点越大，NQI 分位越高。")
            focus_options = {"全部展示": None, "聚焦：实质性耐心型（双高）": QUADRANTS[0],
                             "聚焦：高文本低行为（需防口号化）": QUADRANTS[1], "聚焦：低调务实型": QUADRANTS[2]}
            focus = st.radio("重点聚焦", list(focus_options), horizontal=True, key="quad_focus")
            shares = summary.set_index("quadrant")["企业占比"]
            chart(quadrant_scatter(sub, shares, focus_options[focus]), 520, dict(l=20, r=16, t=12, b=46))
    with st.container(key="band_quad_compare"):
        left, right = st.columns(2)
        with left:
            render_quadrant_outcome(summary, "NQI", "各象限 NQI 新质生产力平均分位")
        with right:
            render_quadrant_outcome(summary, "TFP", "各象限 TFP 全要素生产率平均分位")
    with st.container(key="band_quadrant_detail"):
        st.subheader("下钻至微观企业诊断")
        choices = sub.set_index("anon_code").sort_index().sort_values(
            "quadrant", key=lambda q: q.map(QUADRANTS.index), kind="stable")
        picker, action = st.columns([3, 2], vertical_alignment="bottom")
        picker.selectbox("代表企业", choices.index, key="quad_firm",
                         format_func=lambda c: f"{c} · {choices.at[c, 'quadrant']} · {choices.at[c, 'sector_name']}")
        action.button("前往「04 企业体检」查看深度画像 →", width="stretch", on_click=open_quadrant_firm)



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
        chart(px.line(series, x="年份", y=title, color=MACRO_COLUMNS[group], markers=True), 350)
        csv_download("下载对比曲线数据（CSV）", "十年对比曲线.csv", series)


def national_macro_means(mainland):
    return pd.concat([weighted_macro_mean(mainland, field, ["year"]) for field in PROFILE_METRICS], axis=1)


def province_value(field, value, change=False):
    if pd.isna(value):
        return "暂无数据"
    if field in RATE_FIELDS:
        return f"{value:+.2f} 个百分点" if change else f"{value:.2f}%"
    return f"{value:+.4f}" if change else f"{value:.4f}"


def render_province_profile(mainland, national, year, metric, title):
    snapshot = mainland[mainland.year == year].set_index("province")
    choices = sorted(snapshot.index)
    with st.container(key="controls_macro_profile"):
        province = st.selectbox("选择省市", choices, index=choices.index("福建省") if "福建省" in choices else 0,
                                key="profile_province", width=300)
    history = mainland[mainland.province == province].set_index("year").sort_index()
    current = history.loc[year]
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
            bars = go.Figure(go.Bar(x=deviations.to_numpy(dtype=float), y=[PROFILE_METRICS[f] for f in deviations.index],
                                    orientation="h", marker_color=["#0D9488" if v >= 0 else "#94A3B8" for v in deviations],
                                    hovertemplate="%{y}：%{x:+.1f}%<extra></extra>"))
            bars.add_vline(x=0, line_dash="dash", line_color="#64748B", line_width=1)
            bars.update_xaxes(ticksuffix="%")
            bars.update_yaxes(autorange="reversed", automargin=True)
            chart(bars, 320)
        with right:
            st.subheader(f"{province} vs 全国均值走势")
            fig = go.Figure()
            for name, series, color in [(province, history[metric], "#0F2A4A"), ("全国均值", national[metric], "#0D9488")]:
                fig.add_scatter(x=series.index, y=series, mode="lines+markers", name=name, line_color=color)
            fig.update_xaxes(dtick=1)
            fig.update_yaxes(title=title, automargin=True)
            chart(fig, 320)

    table = pd.DataFrame([{"核心指标": label, "本省数值": province_value(f, current[f]),
                           "全国均值": province_value(f, benchmark[f]), "全国排名": rank_labels[f],
                           "较 2015 年变化": province_value(f, current[f] - history[f].get(2015, np.nan), change=True)}
                          for f, label in PROFILE_METRICS.items()])
    note = "全国均值覆盖内地 31 省市。FinBERT 均值按当年有效评分数加权，其余指标按覆盖公司数加权。NQI、LP-TFP 与研发投入强度为近似均值。各指标按省值降序排名，同值并列。"
    with st.container(key="band_macro_profile_details"):
        st.subheader("省情对标明细")
        st.dataframe(table, width="stretch", hide_index=True)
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
    with st.container(key="controls_macro"):
        a, b = st.columns(2)
        title = a.selectbox("宏观指标", list(options))
        year = b.selectbox("截面年份", sorted(df.year.unique(), reverse=True))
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
    delta = mean - national.at[2015, metric]
    precision = 2 if suffix else 4
    change = f"{delta:+.2f} 个百分点" if suffix else f"{delta:+.4f}"
    coverage = provinces.finbert_n.sum() if metric == "finbert_text_mean" else provinces.n_firms.sum()
    weight_label = "有效评分数" if metric == "finbert_text_mean" else "企业数"

    def leader(frame, name):
        valid = frame.dropna(subset=[metric])
        if valid.empty:
            return "暂无", "缺少有效观测"
        row = valid.loc[valid[metric].idxmax()]
        return SECTOR_SHORT.get(row[name], row[name]), f"{row[metric]:.{precision}f}{suffix}"
    with st.container(key="band_macro_summary"):
        render_stat_strip([
            card(f"全国均值（{year}）", f"{mean:.{precision}f}{suffix}", f"较 2015 年 {change}"),
            card("领先行业", *leader(sector, "sector_name")),
            card("领先省市", *leader(provinces, "province"), tone="teal"),
            card("有效覆盖", f"{coverage:,} 家", f"内地 31 省市 · 按{weight_label}加权"),
        ])
    landscape, ranking, comparison, profile = st.tabs(["行业与区域格局", "31 省市排行与明细", "自定义十年对比", "单省深度画像"])
    with landscape:
        tab_lead("比较各行业当年的指标水平，查看东部、中部、西部与东北地区的十年走势。")
    with landscape, st.container(key="band_macro_landscape"):
        left, right = st.columns(2)
        with left:
            st.subheader("行业门类排名")
            st.caption("横条越长，该行业在所选年份的指标排名越靠前。")
            sector["行业"] = sector.sector_name.replace(SECTOR_SHORT)
            chart(px.bar(sector, x=metric, y="行业", hover_name="sector_name", orientation="h", labels={metric: title}).update_yaxes(automargin=True), 490)
        with right:
            st.subheader("四大区域十年演变（2015–2024）", help="FinBERT 按有效评分数加权。NQI、TFP 和研发强度按覆盖公司数近似加权。")
            st.caption(f"比较东部、中部、西部与东北四区按{weight_label}加权的指标走势。")
            chart(px.line(trends, x="year", y=metric, color="region", markers=True,
                          category_orders={"region": ["东部", "中部", "西部", "东北"]}, labels={metric: title, "year": "年份"}), 490)
    with ranking:
        tab_lead("查看所选年份内地 31 省市的指标排名，并下载省市明细。")
        with st.container(key="controls_macro_ranking"):
            scope = st.radio("省份显示范围", ["Top 15", "全部"], horizontal=True)
        with st.container(key="band_macro_ranking"):
            st.subheader("31 省市当年度排名")
            visible = provinces.head(15) if scope == "Top 15" else provinces
            chart(px.bar(visible.sort_values(metric), x=metric, y="province", orientation="h", labels={metric: title, "province": "省份"}), max(420, len(visible) * 22))
        with st.container(key="band_macro_table"):
            st.subheader("31 省市指标明细")
            table = provinces.drop(columns="year").rename(columns=MACRO_COLUMNS)
            st.dataframe(table, width="stretch", hide_index=True, column_config={
                **{MACRO_COLUMNS[k]: st.column_config.NumberColumn(format="%.2f%%") for k in RATE_FIELDS},
                **{k: st.column_config.NumberColumn(format="%.4f") for k in ["NQI 均值", "LP-TFP", "FinBERT 耐心文本均值"]}})
            csv_download("下载当年 31 省市汇总（CSV）", f"{year}_省市汇总.csv", provinces.rename(columns=MACRO_COLUMNS))
    with comparison:
        tab_lead("选择多个省市或行业，对比同一指标的十年走势并下载曲线数据。")
        render_comparison(mainland, sectors, metric, title)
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


def format_number(value, signed=False):
    if not np.isfinite(value):
        return "样本不足"
    return f"{value:+.4f}" if signed else f"{value:.4g}"


def comparison_cards(high, low, label, is_rate=False):
    diff = high["mean"] - low["mean"]
    t = p = np.nan
    if min(high["count"], low["count"]) >= 2 and high["std"] + low["std"] > 0:
        t, p = stats.ttest_ind_from_stats(high["mean"], high["std"], high["count"],
                                         low["mean"], low["std"], low["count"], equal_var=False)
    note = f"t = {format_number(t)}" + (" · 单位为百分点" if is_rate else "")
    return [card(label + " · 均值差", format_number(diff, True), note),
            card(label + " · Welch p 值", format_number(p),
                 f"有效观测 {int(high['count']):,} / {int(low['count']):,}", "teal")]


def subgroup_differences(cells, field, levels, unit):
    means = pooled_summary(cells, [field, "L1_has_long_fund"])["mean"].unstack().reindex(index=levels, columns=[0, 1])
    delta = means[1] - means[0]
    fig = go.Figure(go.Bar(
        x=delta.tolist(), y=list(levels.values()), orientation="h",
        marker_color=["#0F2A4A", "#0D9488"], texttemplate="%{x:.4f}",
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>均值差 %{x:.4f}<extra></extra>"))
    fig.update_layout(bargap=0.52, xaxis_title="有持股 − 无持股" + unit)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    chart(fig, height=190, margin=dict(l=100, r=68, t=16, b=46))
    if delta.isna().any():
        st.caption("缺少任一持股组有效观测的切片留空。")


def render_backtest():
    df = need_data("real_backtest_panel.csv")
    if df.empty:
        return
    controls = st.container(key="controls_backtest")
    modes = {"真实 FinBERT 文本五分位（Q1–Q5）": "text_quintile",
             "真实双维 Z 等权 PCI 五分位（Q1–Q5）": "pci_z_quintile",
             "长期主动持股四档（无持股 / T1–T3）": "beh_tier"}
    mode = controls.radio("分组口径", list(modes), horizontal=True, key="bt_mode")
    group = modes[mode]
    behavior = group == "beh_tier"
    order = TIERS if behavior else ["Q1（最低20%）", "Q2", "Q3", "Q4", "Q5（最高20%）"]
    labels = ["无长期持股", "低档 T1", "中档 T2", "高档 T3"] if behavior else ["Q1", "Q2", "Q3", "Q4", "Q5"]
    df = df[df[group].isin(order)]
    targets = {"资本开支强度（投资于物）": "capex_intensity_w", "发明专利数量（对数）": "ln_pat_inv",
               "绿色专利（对数）": "ln_pat_green", "数字化专利（对数）": "ln_pat_digital",
               "研发投入强度": "rd_intensity_v2_w", "当期严格八项 NQI 水平": "NQI8_exland_strict_entropy",
               "LP-TFP 水平": "tfp_lp_w", "规模等权 NQI": "NQI8_scale_equal",
               "NQI 增长率": "NQI8_exland_growth", "TFP 增长率": "tfp_growth",
               "产学研合作占比": "pat_iur_share", "资本开支持续性": "capex_persistence"}
    cols = controls.columns([2, 2, 2, 1.5, 1.5])
    label = cols[0].selectbox("目标指标", list(targets), key="bt_target")
    target = targets[label]
    first, last = int(df.year.min()), int(df.year.max())
    years = cols[1].slider("年份范围", first, last, (first, last))
    sub = df[df.year.between(*years)]
    sub = choose_filter(cols[2], "行业门类", sub, "sector_name", "bt_sector")
    owner = cols[3].selectbox("产权性质", ["全部", "国有企业", "非国有企业"], key="bt_owner")
    zone = cols[4].selectbox("绿色金改区", ["全部", "试点区", "非试点区"])
    if owner != "全部":
        sub = sub[sub.ownership == owner]
    if zone != "全部":
        sub = sub[sub.green_fin_zone == (1 if zone == "试点区" else 0)]
    n_col = target + "_n"
    cells = sub.loc[sub[n_col].gt(0)].copy()
    controls.caption(f"全样本有效滞后分组 {df.n_obs.sum():,} 个公司年度。当前筛选 {sub.n_obs.sum():,} 个，其中目标指标有效 {cells[n_col].sum():,} 个。")
    if cells.empty:
        st.info("当前筛选无有效目标指标，请调整条件。")
        return
    is_rate = target in {"capex_intensity_w", "NQI8_exland_growth", "tfp_growth", "rd_intensity_v2_w", "pat_iur_share", "capex_persistence"}
    scale = 100 if is_rate else 1
    if is_rate:
        label += "（%）"
    means = cells[target] * scale
    sd = cells[target + "_sd"].fillna(0) * scale
    cells["count"] = cells[n_col]
    cells["total"] = cells["count"] * means
    cells["squares"] = (cells["count"] - 1) * sd.pow(2) + cells["count"] * means.pow(2)
    summary = pooled_summary(cells, group).reindex(order)
    summary["count"] = summary["count"].fillna(0).astype(int)
    low, high = summary.iloc[0], summary.iloc[-1]
    if behavior:
        binary = pooled_summary(cells, "L1_has_long_fund").reindex([0, 1])
        binary["count"] = binary["count"].fillna(0).astype(int)
        cards = comparison_cards(binary.iloc[1], binary.iloc[0], "有 vs 无长期持股", is_rate)
        cards += comparison_cards(high, low, "高档 T3 vs 无持股", is_rate)
    else:
        cards = [card(label + " · Q5 均值", format_number(high["mean"]), "上年最高 20%"),
                 card(label + " · Q1 均值", format_number(low["mean"]), "上年最低 20%"),
                 *comparison_cards(high, low, "Q5 − Q1", is_rate)]
    with st.container(key="band_backtest_stats"):
        render_stat_strip(cards)
    charts = st.container(key="band_backtest_charts")
    left, right = charts.columns(2)
    summary["分组"] = labels
    colors = dict(zip(labels, ["#94A3B8", "#7696B5", "#4E7BA3", "#26547C", "#0F2A4A"]))
    with left:
        st.subheader("四档行为维分组对比" if behavior else "五分位均值对比")
        st.caption("按上年档位比较次年指标均值，误差棒为一倍标准误。")
        chart(category_bar(summary, "分组", "mean", colors, {"mean": label}, "se").update_layout(bargap=0.46))
    with right:
        st.subheader("年度走势对比")
        st.caption("逐年比较上年各组在目标年份的平均水平。")
        trend_group = "L1_has_long_fund" if behavior else group
        trend_names = {0: "无连续长期持股", 1: "有连续长期持股"} if behavior else dict(zip(order, labels))
        annual = pooled_summary(cells, ["year", trend_group]).reset_index()
        annual["分组"] = annual[trend_group].map(trend_names)
        fig = px.line(annual, x="year", y="mean", color="分组", markers=True, color_discrete_map={} if behavior else colors,
                      category_orders={"分组": list(trend_names.values())}, labels={"year": "目标年份", "mean": label})
        chart(fig.update_xaxes(dtick=1))
    if behavior:
        with charts.expander("异质性分组快览（产权性质 & 绿色金改区）"):
            a, b = st.columns(2)
            unit = "（百分点）" if is_rate else ""
            with a:
                subgroup_differences(cells, "ownership", {v: v for v in ["国有企业", "非国有企业"]}, unit)
            with b:
                subgroup_differences(cells, "green_fin_zone", {1: "绿色金改试点区", 0: "非试点区"}, unit)
    details = st.container(key="band_backtest_summary")
    details.subheader("四档分组统计摘要" if behavior else "五分位分组统计摘要")
    details.caption("分组使用滞后一期的因子，目标指标取当年。均值按指标有效的公司年度加权。组间差异仅作描述性比较，Welch 检验未调整公司内相关或多重检验，不能据此推断因果效应。")
    details.dataframe(summary[["分组", "count", "mean", "se"]].rename(columns={"count": "有效观测数", "mean": "均值", "se": "标准误"}), width="stretch", hide_index=True,
                      column_config={"有效观测数": st.column_config.NumberColumn(format="localized", step=1),
                                     "均值": st.column_config.NumberColumn(format="%.4f%%" if is_rate else "%.4f"),
                                     "标准误": st.column_config.NumberColumn(format="%.4f%%" if is_rate else "%.4f")})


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
    methods = {"FinBERT事先固定验证阈值": "FinBERT 冻结阈值", "FinBERT固定0.5对照": "FinBERT 0.5 对照",
               "规则词典": "规则词典", "种子词典": "种子词典"}
    test = results.loc[results.eval_set.eq("independent_test")].set_index("method").loc[list(methods)].rename(index=methods)
    folds = results.loc[results.eval_set.eq("cv_3fold")]
    frozen, rule, seed = (test.loc[name] for name in ["FinBERT 冻结阈值", "规则词典", "种子词典"])
    st.subheader("363 句独立测试与 1,713 句三折交叉验证")
    st.caption("FinBERT 主结果使用事先在验证集选定的阈值。两套词典在同一输入窗口下判别，AUC 按词典的 0/1 输出计算。")
    cards = [card(title, f"{frozen[field]:.4f}", f"规则词典 {rule[field]:.4f} · 种子词典 {seed[field]:.4f}")
             for field, title in [("auc", "独立测试 AUC"), ("macro_f1", "宏观 F1"), ("neg_f1", "负类 F1（识破口号能力）")]]
    reduction = 1 - frozen.fp / seed.fp
    cards.append(card("口号误判（FP）压降", f"{frozen.fp} 句", f"较种子词典 {seed.fp} 句压降 {reduction:.1%}", "teal"))
    render_stat_strip(cards)

    metrics = {"auc": "AUC", "macro_f1": "宏观 F1", "accuracy": "准确率", "neg_f1": "负类 F1"}
    left, right = st.columns(2, vertical_alignment="top")
    with left:
        fig = go.Figure()
        for (method, row), color in zip(test.iterrows(), ["#0F2A4A", "#376782", "#0F766E", "#698985"]):
            fig.add_bar(name=method, y=list(metrics.values()), x=row[list(metrics)].tolist(), marker_color=color,
                        orientation="h", texttemplate="%{x:.4f}", textposition="outside", cliponaxis=False)
        fig.update_layout(title=dict(text="363 句独立测试核心指标对比", font_size=15),
                          barmode="group", bargap=0.35, bargroupgap=0.05)
        fig.update_xaxes(range=[0, 1.12], showgrid=False, dtick=0.25)
        fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
        chart(fig, 465, margin=dict(l=55, r=12, t=48, b=87), bottom_legend=True)
    with right:
        fig = go.Figure()
        for field, label, color, ink in [("tn", "正确拦下（TN）", "#0F766E", "#FFFFFF"),
                                         ("fp", "误放行口号（FP）", "#E8B69F", "#442D24")]:
            fig.add_bar(name=label, y=test.index.tolist(), x=test[field].tolist(), orientation="h",
                        marker_color=color, texttemplate="%{x:d}", textposition="inside", insidetextanchor="middle",
                        textfont_color=ink, constraintext="none")
        fig.update_layout(title=dict(text="154 句非实质/口号句识破对比（TN vs FP）", font_size=15),
                          barmode="stack", bargap=0.45)
        fig.update_xaxes(range=[0, int(frozen.tn + frozen.fp)], showgrid=False)
        fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
        chart(fig, 465, margin=dict(l=105, r=12, t=48, b=87), bottom_legend=True)

    with st.expander("查看 363 句独立测试完整明细与 1,713 句三折交叉验证结果"):
        scores = {"auc": "AUC", "accuracy": "准确率", "pos_f1": "正类 F1", "neg_f1": "负类 F1",
                  "macro_f1": "宏观 F1", "precision": "精确率", "recall": "召回率"}
        config = {k: st.column_config.NumberColumn(label, format="%.4f")
                  for k, label in {"threshold": "阈值", **scores}.items()}
        config.update({k: st.column_config.NumberColumn(k.upper(), format="%d") for k in ["tp", "tn", "fp", "fn"]})
        config.update(method="方法", fold="折次", n_sentences="句数", note="评测说明")
        st.markdown("**363 句独立测试**")
        detail_fields = {"method": "模型", "threshold": "阈值", "auc": "AUC", "macro_f1": "宏观 F1",
                         "pos_f1": "正类 F1", "neg_f1": "负类 F1", "accuracy": "准确率"}
        detail = test.reset_index()[list(detail_fields)].rename(columns=detail_fields)
        counts_label = "TP / TN / FP / FN"
        detail[counts_label] = test[["tp", "tn", "fp", "fn"]].astype(int).astype(str).agg(" / ".join, axis=1).tolist()
        st.dataframe(detail, width="stretch", hide_index=True, column_config={
            "模型": st.column_config.TextColumn(width=150),
            **{label: st.column_config.NumberColumn(format="%.4f", width=75) for label in list(detail_fields.values())[1:]},
            counts_label: st.column_config.TextColumn(width=165, help="真阳性 / 真阴性 / 假阳性 / 假阴性"),
        })
        st.markdown("**三折交叉验证 · 各方法均值**")
        means = folds.groupby("method", as_index=False, sort=False)[list(scores)].mean()
        st.dataframe(means, column_config=config, width="stretch", hide_index=True)
        auc = folds.loc[folds.method.eq("FinBERT"), "auc"]
        st.caption(f"FinBERT 三折 AUC 为 {auc.min():.4f}–{auc.max():.4f}，三折均高于 0.75 风险线。")
        st.markdown("**三折交叉验证 · 各折明细**")
        st.dataframe(folds.drop(columns="eval_set"), column_config=config, width="stretch", hide_index=True)
        st.caption("注：在 32,028 条主样本先导回归中，纯词典法得分对全要素生产率（LP-TFP）亦不显著（b = -0.0050，p = 0.437），与独立测试及 129 条年报验证结论一致。")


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
        fig = go.Figure(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, width=np.diff(edges) * .96,
                               hovertemplate="组中点 %{x:.3f}<br>%{y} 个公司年度<extra></extra>"))
        fig.update_layout(xaxis_range=[0, edges[-1]], xaxis_title="公司年度平均真长期概率", yaxis_title="公司年度数")
        chart(fig)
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
    st.dataframe(public.sort_values(["年报所属年", "核查编号"]), hide_index=True, width="stretch",
                 column_config={"核查编号": st.column_config.TextColumn(width="small"),
                                "有效句数": st.column_config.NumberColumn(format="localized", step=1),
                                "FinBERT 得分": st.column_config.NumberColumn(format="%.4f")})


def render_methods():
    st.subheader("双维耐心资本（PCI）")
    text, behavior = st.columns(2)
    with text.container(border=False):
        st.markdown("**文本维 · 年报承诺**")
        st.write("FinBERT 对管理层讨论与分析逐句评分，以有效句的正类概率均值表示公司年度文本得分。独立测试 363 句，AUC 为 0.9269。")
    with behavior.container(border=False):
        st.markdown("**行为维 · 长期资金陪伴**")
        st.write("识别连续持股至少 12 个季度的主动权益基金，以长期持股强度形成行为得分。真实回测按上年行为维分组，观察次年产出。")
    st.write("企业体检展示双维 Z 等权综合排名。文本维采用全量正式 FinBERT 语义得分，综合排名与文本维排名均以同年度、同行业为参照。")
    st.subheader("严格八项新质生产力（NQI）")
    st.write("八项指标均有观测时才计算严格熵权指数。企业雷达图展示各维度两项可得指标的年度行业分位均值。")
    indicators = [
        ("劳动者", "研发人员占比", "本科及以上学历人员占比"),
        ("劳动资料", "人均固定资产净值", "扣除土地使用权的无形资产净额 / 总资产"),
        ("劳动对象", "绿色专利申请占比", "数字化相关专利占比"),
        ("绿色与质量", "剔除自引的绿色专利被引强度", "近三年移动加权发明专利授权率"),
    ]
    st.dataframe(pd.DataFrame(indicators, columns=["维度", "指标一", "指标二"]), hide_index=True, width="stretch")
    st.subheader("三级效度验证")
    levels = [("校标效度", "与资本开支持续性、研发平滑度等外部校标对照。"),
              ("言行一致性", "将文本承诺与连续持股交叉定位，筛出需要核查的公司年度。"),
              ("因子预测效度", "用滞后分组比较下一期产出，报告均值差、标准误和 Welch 检验。")]
    st.dataframe(pd.DataFrame(levels, columns=["层次", "检验方式"]), width="stretch", hide_index=True, column_config={"检验方式": st.column_config.TextColumn(width="large")})
    st.write("企业以脱敏编号展示，单企指标仅披露行业分位区间。")


def render_disclosure_guide():
    examples = [
        ("战略具体性", "公司将加大创新力度，推进技术升级。",
         "未来三年为试验线安排 3 亿元研发预算。第一年完成样机测试，第二年接受客户验证，第三年按良率决定是否量产。",
         "找到项目、预算和期限，再查下一份年报是否报告里程碑。"),
        ("逆周期承诺", "面对行业波动，我们将保持战略定力。",
         "若明年订单同比下降超过 10%，仍为在研项目保留 2000 万元预算，按三年累计验收结果考核团队。",
         "核对触发条件、最低投入和考核周期，下行年份尤其值得回看。"),
        ("风险容忍度", "我们鼓励试错，支持科研攻关。",
         "中试项目每年可动用 300 万元试错预算。连续两次未达安全指标时暂停试验，由技术委员会复核。",
         "确认可以承受多大损失、谁负责复核，以及何时暂停或退出。"),
        ("绿色转型路线", "公司积极响应双碳目标，打造绿色工厂。",
         "以 2023 年每吨产品用电量为基准，计划到 2027 年降低 15%，每年披露同一生产线的单位电耗和改造进度。",
         "按相同基准年、产量单位和生产范围核对目标与实际进度。"),
        ("长期价值描述", "我们坚持长期主义，为客户创造价值。",
         "未来五年投入 5000 万元改善售后维修。每年披露产品平均停机时长，第三年复核客户续约率。",
         "识别受益人，再查投入何时见效、用什么指标衡量。"),
    ]
    with st.container(key="band_disclosure_examples"):
        st.subheader("五维披露对照表")
        st.caption("以下为编写的披露示例。阅读真实年报时，可用最后一列逐项寻找佐证。")
        headings = ["维度", "常见空泛口号（低分特征）", "实质性长期表述（高分特征）", "核心识别要点"]
        header = "".join(f'<th scope="col">{h}</th>' for h in headings)
        rows = []
        for dimension, *entries in examples:
            cells = "".join(f"<td>{html.escape(entry)}</td>" for entry in entries)
            rows.append(f'<tr><th scope="row">{dimension}</th>{cells}</tr>')
        st.markdown(f'<table class="guide-table"><thead><tr>{header}</tr></thead>'
                    f'<tbody>{"".join(rows)}</tbody></table>', unsafe_allow_html=True)
    with st.container(key="band_disclosure_checks"):
        st.subheader("年报 30 秒防口号化扫雷清单")
        st.markdown(
            "1. **圈出期限与预算。** 在战略段落中找研发年限、研发预算或资本开支金额，再对照预算执行情况。\n"
            "2. **回看最近一次行业下行。** 核查盈利承压时保留了哪些项目、多少预算，以及团队按几年考核。\n"
            "3. **交叉核验资金陪伴与投入。** 对照基金季报和现金流量表，查主动长期机构是否连续持股、企业是否持续投入资本开支。\n"
            "4. **复核言行背离信号。** 若热词频繁出现，而研发投入平滑度与发明授权率均落在行业后列，回查项目进展及原因。")


def render_semantics():
    live, scores, guide = st.tabs(["公共文本自测工坊", "模型评测与词典法对比", "披露实操与扫雷指南"])
    with live:
        tab_lead("输入年报或战略文本，逐句查看长期承诺的判别结果与披露建议。")
        render_live()
    with scores:
        tab_lead("比较 FinBERT 与两套词典的口号识别能力，并核查真实年报的公司年度评分。")
        with st.container(key="band_eval_bench"):
            render_eval_benchmark()
        with st.container(key="band_eval_full"):
            st.subheader("全量 41,636 份年报落地核验（2015–2024）")
            render_stat_strip([
                card("有效年报", "41,628 份", "每份至少 20 句 · 合格率 99.98%"),
                card("覆盖 A 股公司", "5,600 家", "2015–2024 年报"),
                card("129 份官方 PDF 交叉验证", "Spearman ρ = 0.878", "Pearson r = 0.883 · 超过 0.85 冻结门槛", "teal"),
                card("与每万字词频的相关性", "Spearman ρ = 0.069", "41,628 份有效年报", "slate"),
            ])
            st.write("在同时纳入 FinBERT 均分与词典词频的回归中，FinBERT 得分与企业次年资本开支强度（“投资于物”）仍呈显著正相关（p < 0.0001），并对发明专利与数字化专利规模具有独立解释力。")
        with st.container(key="band_eval_129"):
            st.subheader("129 份官方 PDF 核查样本明细")
            render_scores()
    with guide:
        tab_lead("用五维披露示例和核查清单，找出年报中可以核实的长期承诺。")
        render_disclosure_guide()


def catalog_row(title, description, metadata, filename, frame, json_data=None):
    left, right = st.columns([3.8, 1.4], vertical_alignment="center")
    left.markdown(f'<div class="catalog-row"><strong>{title}</strong><p>{description}</p>'
                  f'<small>{len(frame)} {metadata}</small></div>', unsafe_allow_html=True)
    if json_data is not None:
        right, second = right.columns(2, gap="small")
        second.download_button("下载 JSON", json.dumps(json_data, ensure_ascii=False, indent=2),
                               "五维词典.json", "application/json", on_click="ignore")
    with right:
        csv_download("下载 CSV", filename + ".csv", frame)


def render_downloads():
    with st.container(key="band_open_catalog"):
        st.subheader("开放数据目录")
        st.caption("Release 1.1（全量 41,628 份 FinBERT 真实评分与脱敏基准）")
        macro = need_data("real_macro_landscape.csv")
        if not macro.empty:
            provinces, sectors = macro_frames(macro)
            catalog_row("中国 A 股 31 省市 NQI 与长期资金年度景气数据集", "含主样本对接全量评分后的省市 FinBERT 耐心文本均值（finbert_text_mean）和有效公司年数（finbert_n）。",
                        "条记录 · 2015–2024 · 内地 31 省市 · UTF-8 CSV", "省市年度景气", provinces.rename(columns=MACRO_COLUMNS))
            catalog_row("中国 A 股全行业门类 NQI 与耐心资本年度基准表", "按行业汇总全量 FinBERT 对接主样本后的文本均值（finbert_text_mean）、有效公司年数（finbert_n）及生产力指标。",
                        "条记录 · 2015–2024 · 18 行业门类 · UTF-8 CSV", "行业年度基准", sectors.rename(columns=MACRO_COLUMNS))
        bench = need_data("industry_indicator_benchmarks.csv")
        if not bench.empty:
            names = {"ind_sector": "行业代码", "sector_name": "行业门类", "dimension": "维度", "indicator_key": "指标标识",
                     "indicator_label": "指标名称", "unit": "单位", "n_obs": "有效观测数", "benchmark_basis": "标尺口径",
                     **{f"q{p:02d}": f"第{p}百分位" for p in PERCENTILES}}
            catalog_row("中国 A 股分行业八项 NQI 指标分位标尺表（2022–2024）", "含原值单位、有效观测数与每项指标的实际对标口径。",
                        "条记录 · 18 行业 + 全市场 · q05–q95 实证门槛 · UTF-8 CSV", "分行业八项指标标尺", bench.rename(columns=names))
        lexicon = pd.DataFrame([(d, w) for d, words in DIM_LEXICON.items() for w in words], columns=["维度", "关键词"])
        catalog_row("耐心资本五大辨别维度开源词典", "文本工坊使用的长期承诺关键词，可按辨别维度复用。",
                    "词条 · 5 大辨别维度 · CSV / JSON", "五维词典", lexicon, DIM_LEXICON)
        with st.expander(f"在线预览 {len(lexicon)} 条五维关键词词典"):
            st.dataframe(lexicon, hide_index=True, width="stretch")
        firms = need_data("real_desensitized_firms.csv")
        if not firms.empty:
            grouped = firms.groupby(["year", "sector_name", "quadrant"], as_index=False).agg(
                企业数=("anon_code", "nunique"), NQI平均分位=("nqi_pct", "mean"), TFP平均分位=("tfp_pct", "mean"))
            catalog_row("脱敏行业—象限基准统计表", "按年度汇总各行业象限企业数及 NQI、TFP 平均分位。",
                        "条记录 · 2015–2024 · 行业 × 象限汇总 · UTF-8 CSV", "行业象限基准",
                        grouped.rename(columns={"year": "年份", "sector_name": "行业", "quadrant": "象限"}))
    with st.container(key="band_resource_citation"):
        st.subheader("规范引用")
        citations = {
            'GB/T 7714-2015': '华侨大学大学生创新训练项目组. 中国上市公司耐心资本与新质生产力开放基准数据集（2015—2024）[DS/OL]. 1.1 版. 泉州: 华侨大学, 2026.',
            'APA 7th': 'Huaqiao University Innovation Research Group. (2026). China A-Share Patient Capital and New Quality Productive Forces Open Benchmark Dataset (2015–2024) (Release 1.1) [Data set]. Huaqiao University.',
            'BibTeX': '@dataset{hqu_patient_capital_2026,\n  author    = {{华侨大学大学生创新训练项目组}},\n  title     = {中国上市公司耐心资本与新质生产力开放基准数据集（2015—2024）},\n  year      = {2026},\n  publisher = {华侨大学},\n  version   = {1.1}\n}',
        }
        fmt = st.radio("引用格式", list(citations), horizontal=True, label_visibility="collapsed")
        citation = citations[fmt]
        if fmt == "BibTeX":
            st.code(citation, language="bibtex")
        else:
            st.markdown(f'<div class="citation-box">{html.escape(citation)}</div>', unsafe_allow_html=True)
            with st.expander("复制引用"):
                st.code(citation, language=None, wrap_lines=True)
        st.markdown("""<div class="license-strip">
        <div><small>公开版本</small><span>Release 1.1（2015–2024）</span></div>
        <div><small>代码许可</small><span>MIT License</span></div>
        <div><small>数据与词典</small><span>CC BY-NC 4.0</span></div>
        <div><small>合规边界</small><span>不含原始个股底层表</span></div>
        </div>""", unsafe_allow_html=True)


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
        selected = st.selectbox("政策主题", ["全部", capital, innovation, green])
    columns = [("年份", 7), ("主题", 15), ("政策或会议", 18), ("核心导向与对企业/投资者的影响", 50), ("来源", 10)]
    header = "".join(f'<th scope="col" style="width:{width}%">{label}</th>' for label, width in columns)
    rows = []
    for year, topic, title, direction, impact, url in events:
        if selected == "全部" or selected == topic:
            rows.append(
                f'<tr><td>{year}</td><td>{html.escape(topic)}</td><td>{html.escape(title)}</td>'
                f'<td>{html.escape(direction)} {html.escape(impact)}</td>'
                f'<td><a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener">查看来源</a></td></tr>'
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


def render_validity():
    backtest, downloads, methods = st.tabs(["因子效度与异质性检验", "开放数据与引用", "政策、科普与口径"])
    with backtest:
        tab_lead("按耐心资本水平分组，比较次期产出及不同企业群体的差异。")
        render_backtest()
    with downloads:
        tab_lead("下载五项公开资源，查看数据口径、许可和引用格式。")
        render_downloads()
    with methods:
        tab_lead("按主题查阅九项政策及来源，了解耐心资本与新质生产力的测量方法。")
        with st.container(key="band_policy"):
            render_policy()
        with st.container(key="band_public_faq"):
            render_public_faq()
        with st.container(key="band_methods"):
            render_methods()
            st.subheader("开源演进路线")
            st.markdown("**Release 1.1（已开放）**　已完成 41,636 份年报的 FinBERT 批量推理，取得 41,628 份有效评分，并完成 v5/v5.1 实证诊断。省市和行业年度均值、双维分组及企业行业分位已接入展示平台。")
            st.markdown("**后续规划**　滚动更新年度面板，并开放分析复现脚本。")


def main():
    st.markdown("""
    <style>
    .block-container {max-width:1440px;padding:1rem clamp(1rem,3vw,3rem) 2rem}
    [data-testid="stHeader"],[data-testid="stSidebar"],[data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"],[data-testid="stAppDeployButton"] {display:none}
    .st-key-shell_header {box-sizing:border-box;background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;
        padding:0 !important;margin:0 0 1.15rem;overflow:hidden;gap:0 !important}
    .st-key-shell_header > div {gap:0 !important}
    .mast-top {display:flex;justify-content:space-between;align-items:center;gap:1rem;padding:.78rem 1.35rem;
        background:#FFFFFF;border-bottom:1px solid #F1F5F9}
    .brand-group,.status-group {display:flex;align-items:center;gap:.5rem}
    .brand-mark {display:inline-block;flex:none;width:4px;height:20px;border-radius:2px;
        background:linear-gradient(180deg,#0F2A4A 0%,#0D9488 100%)}
    .brand-title {font-size:1.08rem;font-weight:700;color:#0F172A;letter-spacing:-.01em;white-space:nowrap}
    .brand-subtitle {border-left:1px solid #E2E8F0;padding-left:.6rem;font-size:.8rem;color:#64748B;white-space:nowrap}
    .status-group {flex-shrink:0}
    .status-pill {display:inline-flex;align-items:center;gap:.35rem;padding:.18rem .55rem;border-radius:999px;
        font-size:.75rem;line-height:1.5;white-space:nowrap}
    .status-pill.local {background:#F0FDF4;color:#166534}
    .status-pill.cloud {background:#F0F9FF;color:#075985}
    .status-pill.local::before,.status-pill.cloud::before {content:"";width:6px;height:6px;border-radius:50%;background:#10B981}
    .status-pill.cloud::before {background:#0284C7}
    .status-pill.metrics {background:#F8FAFC;border:1px solid #E2E8F0;color:#475569}
    @media(max-width:900px){
        .mast-top,.brand-group,.status-group {flex-wrap:wrap}
        .mast-top {gap:.5rem;padding:.7rem .85rem}
        .status-group {flex-shrink:1}
        .status-pill.metrics {white-space:normal}
    }
    .st-key-navigation {box-sizing:border-box;background:#FFFFFF;padding:0 .75rem;margin:0;overflow-x:auto}
    .st-key-navigation button,.st-key-navigation button[kind="primary"],.st-key-navigation button[kind="secondary"] {
        height:44px !important;min-height:44px !important;max-height:44px !important;padding:0 .45rem !important;
        margin:0 !important;border:0 !important;border-radius:0 !important;box-sizing:border-box !important;
        background:transparent !important;color:#475569 !important;box-shadow:inset 0 -2.5px 0 transparent !important;
        display:flex !important;align-items:center !important;justify-content:center !important;white-space:nowrap}
    .st-key-navigation button[kind]:hover {color:#0F2A4A !important;background:#F8FAFC !important}
    .st-key-navigation button[kind="primary"] {color:#0F2A4A !important;background:#FFFFFF !important;
        box-shadow:inset 0 -2.5px 0 #0F2A4A !important}
    .st-key-navigation button[kind="primary"] p {font-weight:700 !important;color:#0F2A4A !important}
    .st-key-navigation button:focus-visible {outline:2px solid #0F2A4A;outline-offset:-3px}
    .st-key-navigation [data-testid="stHorizontalBlock"] {flex-wrap:nowrap;gap:0}
    .st-key-navigation [data-testid="stColumn"] {min-width:max-content;flex:1 0 0}
    .profile {padding:.4rem 0}
    .st-key-band_firm_overview .stDownloadButton button {white-space:nowrap}
    .profile b {font-size:1.2rem}.tag,.grade,.probability {display:inline-block;border-radius:1rem;padding:.15rem .55rem}
    .tag {font-size:.78rem;background:#edf3f7;color:#334960;margin:.25rem .25rem 0 0}
    .grade {font-size:.86rem;background:#eff5f8;border:1px solid #d9e4ec;color:#365166}
    .research-footer {color:#94a3b8;font-size:11px;border-top:1px solid #e2e8f0;padding-top:.75rem;margin-top:2rem}
    [class*="st-key-band_"],[class*="st-key-controls_"] {
        box-sizing:border-box;min-width:0;width:100%;border:1px solid #E2E8F0;box-shadow:none}
    [class*="st-key-band_"] {background:#fff;border-radius:8px;padding:1.15rem 1.4rem;margin-bottom:1.3rem}
    [class*="st-key-controls_"] {background:#EEF2F6;border:1px solid #DCE4EE;border-radius:6px;
        padding:.85rem 1.15rem;margin-bottom:.6rem}
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p {font-size:.78rem !important;font-weight:600 !important;
        color:#64748B !important;letter-spacing:.02em}
    :is([data-testid="stSelectbox"] [role="group"], [data-baseweb="select"] > div,
        [data-baseweb="input"], [data-baseweb="textarea"],
        [data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"],
        [data-testid="stNumberInputContainer"]) {
        background-color:#FFFFFF !important;border:1px solid #CBD5E1 !important;border-radius:6px !important;
        transition:border-color .15s ease,box-shadow .15s ease}
    :is([data-testid="stSelectbox"] [role="group"], [data-baseweb="select"] > div,
        [data-baseweb="input"], [data-baseweb="textarea"],
        [data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"],
        [data-testid="stNumberInputContainer"]):hover {border-color:#64748B !important}
    :is([data-testid="stSelectbox"] [role="group"], [data-baseweb="select"] > div,
        [data-baseweb="input"], [data-baseweb="textarea"],
        [data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"],
        [data-testid="stNumberInputContainer"]):focus-within {
        border-color:#0F2A4A !important;box-shadow:0 0 0 2px rgba(15,42,74,.10) !important}
    [data-baseweb="base-input"], [data-testid="stNumberInputContainer"] [data-baseweb="input"] {
        background:transparent !important;border:0 !important;box-shadow:none !important}
    .stat-strip {display:grid;grid-template-rows:auto auto auto;margin:.1rem 0}
    .cols-4 {grid-template-columns:repeat(4,minmax(0,1fr))}
    .cols-3 {grid-template-columns:repeat(3,minmax(0,1fr))}
    .cols-2 {grid-template-columns:repeat(2,minmax(0,1fr))}
    .kpi {min-width:0;padding:.25rem 1rem;color:#50627a;font-size:.85rem;
          display:grid;grid-row:span 3;grid-template-rows:subgrid;row-gap:.28rem;align-items:center;overflow-wrap:anywhere}
    .kpi > div {line-height:1.35;display:flex;align-items:center;gap:.4rem}
    .kpi + .kpi {border-left:1px solid #E2E8F0}
    .kpi strong {font-size:clamp(1rem,1.45vw,1.4rem);line-height:1.25;color:#0F2A4A;
                 margin:0;font-family:"Inter","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;font-weight:700;font-variant-numeric:tabular-nums}
    .kpi small {color:#64748b;line-height:1.35}
    .kpi-dot {width:8px;height:8px;border-radius:50%;flex-shrink:0;display:inline-block}
    @media(max-width:760px){.cols-4 {grid-template-columns:repeat(2,minmax(0,1fr));grid-template-rows:auto}
        .cols-4 .kpi {grid-row:auto;grid-template-rows:auto 1fr auto}
        .cols-4 .kpi:nth-child(3){border-left:0}}
    h1.section-title {font-size:1.42rem;font-weight:700;color:#0F172A;padding:0 0 .4rem;border:0;margin:0}
    .stMarkdown p.page-lead {font-size:.88rem;color:#475569;margin:.15rem 0 .9rem;line-height:1.55}
    .stMarkdown p.tab-lead {font-size:.83rem;color:#64748B;margin:.25rem 0 .65rem;line-height:1.55}
    h2,h3,[data-testid="stHeadingWithActionElements"] h2,[data-testid="stHeadingWithActionElements"] h3 {
        font-size:1.04rem;font-weight:600;color:#0F2A4A;line-height:1.35;margin:.2rem 0 .45rem;
        border-left:3px solid #0F2A4A;padding:0 0 0 .55rem}
    [data-testid="stHeaderActionElements"],.stHeadingActionElements,
    :is(h1,h2,h3,h4,h5,h6) a[href^="#"] {display:none !important}
    html,body,.stApp {overflow-x:hidden}
    .profile,.stat-strip,.kpi,[data-testid="stColumn"],[data-testid="stHorizontalBlock"],
    [data-testid="stVerticalBlock"],[data-testid="stPlotlyChart"] {min-width:0;max-width:100%}
    :is(.stButton,.stDownloadButton):not(.st-key-navigation *) button {
        border:1px solid #CBD5E1;border-radius:6px;font-size:.85rem}
    :is(.stButton,.stDownloadButton):not(.st-key-navigation *) button p {font-size:.85rem}
    :is(.stButton,.stDownloadButton):not(.st-key-navigation *) button:hover {border-color:#0F2A4A}
    .catalog-row strong {color:#0F2A4A;font-size:1rem}
    .catalog-row p,.catalog-row small {margin:.2rem 0;color:#475569}
    .st-key-band_open_catalog [data-testid="stHorizontalBlock"]:has(.catalog-row) {padding:.65rem 0;border-bottom:1px solid #E5E7EB}
    .st-key-band_resource_citation {gap:.4rem;padding-block:.75rem}
    .st-key-band_resource_citation h3 {margin:0}
    .st-key-band_resource_citation details summary {min-height:1.75rem;padding-block:.15rem}
    .citation-box {padding:.25rem .7rem;border-left:2px solid #6488AA;font-size:.87rem;overflow-wrap:anywhere}
    .license-strip {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.4rem .85rem;
        border:1px solid #E2E8F0;border-radius:4px;background:#F8FAFC;padding:.45rem .7rem;
        font-size:12.5px;color:#475569;line-height:1.45;overflow-wrap:anywhere}
    .license-strip small {font:inherit;font-weight:600;margin-right:.45rem;color:#334155}
    .guide-table {table-layout:fixed;border-collapse:collapse;width:100%;color:#1E293B}
    .stMarkdown table.policy-table {display:table;width:100%;table-layout:fixed}
    .stMarkdown .guide-table :is(th,td) {vertical-align:top;text-align:left;white-space:normal;
        overflow-wrap:anywhere;border:0;border-bottom:1px solid #E2E8F0;padding:.65rem .7rem;font-size:.9rem}
    .guide-table thead {background:#F8FAFC;color:#0F2A4A}
    .guide-table th:first-child {width:15%}
    @media(max-width:760px){
        [class*="st-key-band_"] {padding:.85rem .75rem;margin-bottom:.8rem}
        [class*="st-key-controls_"] {padding:.65rem .75rem}
        .license-strip {grid-template-columns:repeat(2,minmax(0,1fr))}
        .stMarkdown .guide-table :is(th,td) {font-size:.8rem;padding:.4rem .25rem}
        .kpi {padding:0 .55rem}
        .st-key-navigation button p {font-size:.78rem}
    }
    .advice {border-left:2px solid #afc4c8;padding:.25rem .8rem;margin:.5rem 0}
    .stTabs :is([role="tablist"],[data-baseweb="tab-list"]) {
        gap:1.25rem;border-bottom:1px solid #E2E8F0;margin-bottom:.65rem}
    .stTabs [role="tablist"]::after,.stTabs [data-baseweb="tab-border"] {display:none}
    .stTabs :is([role="tab"],[data-baseweb="tab"]) {
        color:#64748B !important;font-size:.9rem !important;font-weight:500 !important;
        padding:.45rem .15rem !important}
    .stTabs :is([role="tab"],[data-baseweb="tab"])[aria-selected="true"] {
        color:#0F2A4A !important;font-weight:600 !important}
    .stTabs [role="tab"] p {color:inherit;font-size:inherit;font-weight:inherit}
    .stTabs [data-baseweb="tab-highlight"],.stTabs [aria-selected="true"] .react-aria-SelectionIndicator {
        background-color:#0F2A4A !important;height:2px !important}
    .stExpander details {border:1px solid #E2E8F0;border-radius:6px;background:#F8FAFC}
    .stExpander details summary {color:#334155;background:#F8FAFC;border-radius:5px}
    .stExpander details[open] summary {border-radius:5px 5px 0 0}
    .stExpander details summary:hover {background:#F1F5F9}
    .stExpander [data-testid="stExpanderDetails"] {
        background:#FFFFFF;border-top:1px solid #E2E8F0;border-radius:0 0 5px 5px}
    .sentence {padding:.8rem 1rem;border-left:3px solid;margin-bottom:.45rem;overflow-wrap:anywhere}
    .sentence.positive {background:#F4FAF7;border-color:#0D9488}
    .sentence.neutral {background:#FAF8F4;border-color:#D97706}
    .probability {float:right;background:white;color:#0F2A4A;margin-left:.6rem}
    .sentence-note {font-size:.85rem;color:#475569;margin-top:.35rem}
    </style>
    """, unsafe_allow_html=True)
    mode_class, mode_label = ("local", "本地模型就绪") if model_available() else ("cloud", "云端轻量模式")
    page = st.session_state.setdefault("active_page", PAGES[0])
    with st.container(key="shell_header"):
        st.markdown('<header class="mast-top"><div class="brand-group"><span class="brand-mark"></span>'
                    '<strong class="brand-title">耐心资本 · 新质生产力研究平台</strong>'
                    '<span class="brand-subtitle">华侨大学开放研究平台</span></div>'
                    '<div class="status-group"><span class="status-pill metrics">主样本 36,137 · 全量 FinBERT 41,628 份 · 严格 NQI 21,451 · 129 份 PDF 核验 ρ=0.878</span>'
                    f'<span class="status-pill {mode_class}">{mode_label}</span></div></header>',
                    unsafe_allow_html=True)
        with st.container(key="navigation"):
            for col, name in zip(st.columns(5, gap=None), PAGES):
                col.button(name, key=f"nav_{name[:2]}", width="stretch",
                           type="primary" if page == name else "secondary",
                           on_click=st.session_state.update, args=({"active_page": name},))
    render = dict(zip(PAGES, [render_macro, render_semantics, render_quadrants, render_enterprise, render_validity]))
    st.markdown(f'<h1 class="section-title">{page[3:]}</h1>'
                f'<p class="page-lead">{html.escape(PAGE_LEADS[page])}</p>', unsafe_allow_html=True)
    render[page]()
    st.markdown('<footer class="research-footer">华侨大学大学生创新训练项目 · 数据安全与口径声明：本平台线上视图及导出简报'
                '提供聚合统计、脱敏分位及用户自测结果，所有分位评级映射与统计检验均用于学术研究展示，不构成投资建议。</footer>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
