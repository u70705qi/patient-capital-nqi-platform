"""Reading paths through the public demo. No unrestricted company records are used."""
import math
from base64 import b64encode
import pandas as pd
import streamlit as st

from discovery import open_view


def _intro(title, explanation):
    st.html(f'<div class="path-copy"><h3>{title}</h3><p>{explanation}</p></div>')


def _graphic(width, height, marks, description):
    # Embed a local image: the platform's HTML sanitizer removes inline SVG elements.
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">{marks}</svg>'
    encoded = b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{encoded}" alt="{description}">'


def _holding_dots(count, held):
    # Each point stands for one display company. The denominator is the high-text subset.
    cols = max(1, round(math.sqrt(count * 4)))
    rows = math.ceil(count / cols)
    dots = ''.join(f'<circle cx="{i % cols * 12 + 6}" cy="{i // cols * 12 + 6}" r="3.65" '
                   f'fill="{"#0d7969" if i < held else "#d4e2e5"}"/>' for i in range(count))
    return f"""<figure class="path-figure path-dots">
        <figcaption>每点代表一家年报长期表述得分较高的企业</figcaption>
        {_graphic(cols*12, rows*12, dots, f'{count} 家中有 {held} 家有长期持股')}
        <div class="path-legend"><span>有长期持股 {held} 家</span><span>未见长期持股 {count-held} 家</span></div>
        </figure>"""


def _green_lines(means):
    a, b = means.columns
    floor, ceiling = means.min().min(), means.max().max()
    x = lambda i: 18 + 340 * i / max(1,len(means)-1)
    y = lambda v: 90 - (v-floor)*78 / max(ceiling-floor, 1e-10)
    marks = []
    last = [y(means[field].iloc[-1]) for field in (a, b)]
    if abs(last[0] - last[1]) < 18:
        middle = max(21, min(81, sum(last) / 2))
        delta = 9 if last[0] <= last[1] else -9
        last = [middle-delta, middle+delta]
    for field, color in ((a, "#087264"), (b, "#6e8497")):
        points = [(x(i), y(v)) for i,v in enumerate(means[field])]
        path = " ".join(f"{px:.2f},{py:.2f}" for px,py in points)
        marks.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for (px, py), year, value in zip(points, means.index, means[field]):
            marks.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.8" fill="{color}" stroke="white">'
                         f'<title>{year} 年 · {field} · {value:.4f}</title></circle>')
        marks.append(f'<text x="372" y="{last[0 if field == a else 1]+5:.2f}" fill="{color}" '
                     f'font-family="Arial,sans-serif" font-size="15" font-weight="600">{means[field].iloc[-1]:.4f}</text>')
    for i in sorted({0, len(means)//2, len(means)-1}):
        marks.append(f'<text x="{x(i)}" y="114" fill="#566d79" font-family="Arial,sans-serif" font-size="14" text-anchor="middle">{means.index[i]}</text>')
    alt = (f"两组绿色专利申请量的对数均值。{means.index[-1]} 年，"
           f"前 20% 组为 {means[a].iloc[-1]:.4f}，后 20% 组为 {means[b].iloc[-1]:.4f}。")
    return f"""<figure class="path-figure path-green">
        <figcaption>次年绿色专利申请量 · 对数均值</figcaption>
        {_graphic(430, 120, ''.join(marks), alt)}
        <div class="path-legend"><span>综合得分前 20%</span><span>综合得分后 20%</span></div>
        </figure>"""


@st.cache_data(show_spinner=False)
def green_example(panel):
    # Same published cell counts and means as the factor page, with no re-ranking.
    field, key = "ln_pat_green", "pci_z_quintile"
    high, low = "Q5（最高20%）", "Q1（最低20%）"
    n = field + "_n"
    rows = panel.loc[panel[key].isin([high,low]) & panel[n].gt(0)]
    sums = rows.assign(total=rows[field]*rows[n]).groupby(["year",key])[["total",n]].sum()
    average = (sums.total / sums[n]).unstack(key).reindex(columns=[high,low])
    average.columns = ["前 20% 组", "后 20% 组"]
    return average


def render_reader(firms, panel, case_count, quadrants, green_settings):
    with st.container(key="home_reader", gap=None):
        st.html('<h2 class="path-title">研究导览</h2>')
        text, holdings, comparison, resources = st.tabs(
            ["读年报", "看持股", "比表现", "查数据"], key="home_reader_tabs")
        with text:
            copy, figure = st.columns([.48,.52], gap="large", vertical_alignment="center")
            with copy:
                _intro("从一句承诺中找出可核对的细节",
                       "期限、预算和具体项目能帮你判断一项长期计划写得是否具体。用自己的年报片段试一试，查看逐句判定和需要复核的地方。")
                st.button("试读一段年报", key="home_live", type="tertiary", on_click=open_view,
                          args=("文本识别",), kwargs=dict(text_tab="逐句识别"))
            with figure:
                st.html("""<div class="path-quote">
                    <p>公司<mark>未来五年</mark>将累计投入 <mark>20 亿元</mark>用于<mark>新一代动力电池研发</mark>。</p>
                    <div>演示例句　·　划线处依次为期限、金额和项目</div></div>""")
        with holdings:
            if not firms.empty:
                year = int(firms.year.max())
                located = firms.loc[firms.year.eq(year) & firms.quadrant.isin(quadrants) & firms.text_display_pct.notna()]
                count = int(located.quadrant.isin(quadrants[:2]).sum())
                held = int(located.quadrant.eq(quadrants[0]).sum())
                copy, figure = st.columns([.48,.52], gap="large", vertical_alignment="center")
                with copy:
                    if count:
                        _intro(f"年报表述得分较高的企业中，{held/count:.1%} 有长期持股",
                               f"{year} 年展示样本中，{count} 家企业的年报长期表述得分较高，其中 {held} 家有主动基金连续持股满三年。企业披露与基金决策来自不同主体，不能据此判断承诺是否兑现。")
                    else:
                        st.caption("该年份暂无可对照的高分企业。")
                    st.button(f"查看 {year} 年言行象限", key="home_quads", type="tertiary", on_click=open_view,
                              args=("言行象限",), kwargs=dict(quad_year=year, quad_sector="全部", quad_owner="全部",
                                                          quad_focus="全部", quad_view="散点图"))
                if count:
                    figure.html(_holding_dots(count, held))
            else:
                st.caption("企业展示数据暂不可用。")
        with comparison:
            copy, figure = st.columns([.48,.52], gap="large", vertical_alignment="center")
            means = green_example(panel) if not panel.empty else pd.DataFrame()
            with copy:
                if not means.empty and means.notna().all().all():
                    wins = int((means.iloc[:,0] > means.iloc[:,1]).sum())
                    headline = (f"前 20% 组的绿色专利指标连续 {wins} 年更高"
                                if wins == len(means) and len(means)>1 and means.index.max()-means.index.min()+1 == wins
                                else f"前 20% 组有 {wins} 年的绿色专利指标更高")
                    _intro(headline, "按上年的耐心资本综合得分分组，比较前 20% 和后 20% 企业次年的绿色专利申请情况。图中是申请量加 1 后的对数均值，差异不能单独证明因果。")
                    figure.html(_green_lines(means))
                else:
                    _intro("比较不同企业组的次年表现", "先按上年得分分组，再看各组次年的投入和创新表现。")
                if not panel.empty:
                    st.button("用全部样本查看分组结果", key="home_green", type="tertiary",
                              on_click=open_view, args=("因子回测",),
                              kwargs=dict(bt_mode=green_settings[0], bt_target=green_settings[1],
                                          bt_years=(int(panel.year.min()), int(panel.year.max())),
                                          bt_sector="全部",bt_owner="全部",bt_zone="全部"))
        with resources:
            copy, figure = st.columns([.48,.52], gap="large", vertical_alignment="center")
            with copy:
                _intro("区分研究样本、评分报告与展示案例",
                       "同一家企业在不同年份分别计为一个公司年度。首页只展示行业代码稳定、十年生产力数据齐全的制造业样本，个案无法代表全部企业。")
                with st.container(horizontal=True, gap="medium"):
                    st.button("下载公开数据", key="home_data", type="tertiary", on_click=open_view,
                              args=("开放资源",), kwargs=dict(resources_view="数据与引用"))
                    st.button("查看指标定义", key="home_methods", type="tertiary", on_click=open_view,
                              args=("开放资源",), kwargs=dict(resources_view="指标口径"))
            with figure:
                st.html(f'''<dl class="path-samples">
                    <div><dt>研究主样本</dt><dd>36,137 个公司年度</dd></div>
                    <div><dt>FinBERT 有效评分</dt><dd>41,628 份年报</dd></div>
                    <div><dt>首页十年轨迹</dt><dd>{case_count} 家制造业企业</dd></div>
                    </dl>''')
