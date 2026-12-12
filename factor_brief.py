"""Portable, printable factor comparison from exactly the moments shown on screen."""
from html import escape
from math import isfinite


def _valid(value):
    return value is not None and isfinite(value)


def _value(value, rate):
    if not _valid(value):
        return "—"
    return f"{value:.4f}" + ("%" if rate else "")


def _limits(values):
    numbers = [v for v in values if _valid(v)]
    return (min(numbers), max(numbers)) if numbers else (0, 0)


def _scale(value, limits):
    low, high = limits
    return (value - low) / (high - low) if high > low else .5


def _comparison(payload):
    """In-table dots show position on a common scale, including negative means."""
    groups, rate = payload["groups"], payload["rate"]
    limits = _limits(g["mean"] for g in groups)
    rows = []
    for g in reversed(groups):
        mean = g["mean"]
        tone = "higher" if g is groups[-1] else "lower" if g is groups[0] else ""
        marker = ""
        if _valid(mean):
            position = 3 + 94 * _scale(mean, limits)
            marker = f'<div class="track"><i style="left:{position:.3f}%"></i></div>'
        rows.append(
            f'<tr class="{tone}"><th scope="row">{escape(g["label"])}</th>'
            f'<td class="plot" aria-hidden="true">{marker}</td>'
            f'<td class="mean">{_value(mean, rate)}</td><td>{_value(g["se"], rate)}</td>'
            f'<td>{int(g["n"]):,}</td></tr>'
        )
    return f"""
    <div class="scroll" tabindex="0" role="region" aria-label="各组次年均值与有效样本数">
      <table class="comparison" aria-label="{escape(payload['outcome'])}">
        <thead><tr><th scope="col">{escape(payload['basis'])}</th>
        <th class="plot" aria-hidden="true">均值从低到高 →</th>
        <th scope="col">次年均值</th><th scope="col">标准误</th><th scope="col">公司年度数</th></tr></thead>
        <tbody>{"".join(rows)}</tbody>
      </table>
    </div>"""


def _lines(groups, years, rate):
    # Put each point directly above its table column. Never bridge a missing year.
    numbers = [v for g in groups for v in g["series"] if _valid(v)]
    if not numbers:
        return ""
    limits = _limits(numbers)
    spread = limits[1] > limits[0]
    # Keep the drawing scale stable when filtering down to two or three years.
    width = 630
    svg = [f'<svg viewBox="0 0 {width} 112" preserveAspectRatio="none">']
    for y in ((10, 56, 102) if spread else (56,)):
        svg.append(f'<path d="M0 {y}H{width}" stroke="#d9e5e8"/>')
    for group, tone in zip(groups, ("higher", "lower")):
        path, markers = [], []
        for index, value in enumerate(group["series"]):
            if not _valid(value):
                continue
            x = (index + .5) * width / len(years)
            y = 102 - 92 * _scale(value, limits)
            command = "L" if index and _valid(group["series"][index-1]) else "M"
            path.append(f"{command}{x:.3f} {y:.3f}")
            markers.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3.4"/>')
        if path:
            svg.append(f'<g class="{tone}"><path d="{" ".join(path)}"/>{"".join(markers)}</g>')
    svg.append("</svg>")
    ticks = "".join(f"<span>{_value(n, rate)}</span>" for n in (limits[::-1] if spread else limits[:1]))
    return (f'<tr class="lines" aria-hidden="true"><td><div>{ticks}</div></td>'
            f'<td colspan="{len(years)}">{"".join(svg)}</td></tr>')


def _annual(payload):
    years, rate = payload["years"], payload["rate"]
    if len(years) == 1:  # Already fully tabulated in the group comparison.
        return ""
    endpoints = (payload["groups"][-1], payload["groups"][0])
    names = ("高持股组", "无长期持股") if "grouped" in payload else ("前 20% 组", "后 20% 组")
    rows = []
    for group, label, tone in zip(endpoints, names, ("higher", "lower")):
        series = "".join(f"<td>{_value(v, rate)}</td>" for v in group["series"])
        rows.append(f'<tr class="{tone}"><th scope="row"><i></i>{label}</th>{series}</tr>')
    headings = "".join(f'<th scope="col">{int(year)}</th>' for year in years)
    return f"""
    <section class="trend">
      <h2>两端组的逐年均值</h2>
      <div class="scroll" tabindex="0" role="region" aria-label="按表现年份对照">
        <table class="annual" aria-label="两端组的次年指标均值">
          <colgroup><col class="names"/><col span="{len(years)}"/></colgroup>
          <thead>{_lines(endpoints, years, rate)}<tr><th scope="col">表现年份</th>{headings}</tr></thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>
    </section>"""


def build_factor_brief(*, payload, mode, metric, scope, total, unit, finding, method, reading) -> str:
    """Render offline HTML. Only finding is trusted markup from app.factor_finding."""
    start, end = int(payload["years"][0]) - 1, int(payload["years"][-1]) - 1
    previous = str(start) if start == end else f"{start}–{end}"
    if "grouped" in payload:
        method += "三档按跨年持股强度划分。"
    elif mode == "耐心资本综合得分":
        method += "两项得分先分别标准化。"
    if "对数" in unit:
        reading += "差值按自然对数点表示，不能直接换作件数或百分比。"
    elif payload["rate"]:
        reading += "均值以百分比表示，差值以百分点表示。"
    return f"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(mode)}与次年{escape(metric)} · 因子回测简报</title>
<style>{_STYLE}</style></head>
<body><main>
<header>
  <h1><svg viewBox="0 0 34 36" aria-hidden="true"><path fill="#10354b" d="M0 8L15 0V28L0 36Z"/>
    <path fill="#0d6e5b" d="M19 8L34 0V16L19 24Z"/><path fill="#58b9aa" d="M19 28L34 20V28L19 36Z"/></svg>
    耐心资本<span>因子回测简报</span></h1>
  <button type="button" onclick="window.print()">打印或另存为 PDF</button>
</header>
<div class="pair"><span>上年分组</span><b>{escape(mode)}</b><i aria-hidden="true">→</i>
  <span>次年指标</span><b>{escape(metric)}</b></div>
{finding}
<section>
  <div class="section-title"><h2>各组的次年表现</h2><p>{escape(scope)}　·　{int(total):,} 个公司年度</p></div>
  {_comparison(payload)}
</section>
{_annual(payload)}
<section class="notes" aria-label="计算说明与研究边界">
  <p><b>分组方式</b>{previous} 年分组，次年观察。{escape(method)}筛选后保留原分组。</p>
  <p><b>指标口径</b>{escape(reading)}</p>
  <p><b>样本说明</b>均值按有效公司年度加权，一家企业在一年中的记录计为一个公司年度。表中“—”表示数据不足。</p>
  <p><b>解读边界</b>组间差异不代表因果关系。标准误未校正同一企业跨年的相关性。结果仅供学术交流。</p>
</section>
<footer>华侨大学大学生创新训练项目组 · 中国上市公司耐心资本与新质生产力开放基准数据集（2015–2024）<br>
公开汇总数据　Release 1.1　·　CC BY-NC 4.0</footer>
</main></body></html>"""


_STYLE = """
:root{--ink:#0f2a36;--teal:#0d6e5b;--light:#e0eaec;--slate:#4c6473;--navy:#173b56;
 --serif:"Noto Serif SC","Songti SC","STZhongsong","SimSun",serif}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f6f8fa;font:15px/1.65 "Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
 font-variant-numeric:tabular-nums}
main{max-width:940px;margin:28px auto;padding:34px 48px 30px;background:white;box-shadow:0 2px 14px #0f2a360c}
h1,h2,p{margin:0}
header,h1,.section-title,.pair{display:flex;align-items:center}
header,.section-title{justify-content:space-between;gap:8px;flex-wrap:wrap}
header{border-bottom:1px solid #b8cdcf;padding-bottom:16px}
h1{gap:12px;font:700 22px/1.4 var(--serif);letter-spacing:.04em}
h1 svg{width:28px;height:30px}
h1 span{font:500 14px/1.25 "Microsoft YaHei",sans-serif;border-left:1px solid #b8cdcf;padding-left:12px;color:var(--slate)}
button{font:inherit;font-size:13px;border:1px solid #cddce0;color:var(--teal);padding:6px 13px;cursor:pointer;background:white;border-radius:6px}
button:hover,button:focus-visible{background:#ecf6f5}
.pair{gap:9px;flex-wrap:wrap;color:var(--slate);margin-top:20px;font-size:.94em}
.pair b{color:var(--ink);font-weight:600}
.pair i{font-style:normal;color:var(--teal);margin:0 8px}
section{margin-top:24px;break-inside:avoid}
.bt-story{padding:0 0 18px;border-bottom:1px solid var(--light)}
.bt-basis{color:var(--teal);font-weight:600;font-size:.94em}
.bt-basis:before{content:"";display:inline-block;width:24px;vertical-align:middle;border-top:1px solid var(--teal);margin-right:9px}
.bt-story h2{font:700 clamp(22px,3.4vw,30px)/1.5 var(--serif);margin:6px 0;text-wrap:balance}
.bt-story br{display:none}
.bt-answer{font-size:1.04em}.bt-delta{white-space:nowrap}.bt-delta strong{color:var(--teal)}
.bt-yearly{margin-top:5px;color:var(--slate);font-size:.94em}
.bt-yearly span,.notes b{color:var(--ink);font-weight:600;margin-right:10px}
.bt-yearly p{display:inline}
h2{font-size:1.12em;font-weight:600}
.section-title p,.notes{font-size:.9em;color:var(--slate)}
.scroll{overflow-x:auto;margin-top:10px}
.scroll:focus-visible{outline:2px solid var(--teal)}
table{width:100%;border-collapse:collapse;white-space:nowrap}
th,td{padding:9px 10px;text-align:right;border-bottom:1px solid var(--light);font-weight:400}
th:first-child{text-align:left}
thead th{font-weight:500;background:#f2f6f7;color:var(--slate)}
.comparison{font-size:.94em}
.comparison .plot{width:38%;text-align:center}
.comparison tbody tr{color:var(--slate)}
tr.higher th,tr.higher .mean{color:var(--teal);font-weight:600}
tr.lower th,tr.lower .mean{color:var(--navy);font-weight:600}
.track{border-top:1px solid #c4d4da;position:relative}
.track i,.annual i{width:9px;height:9px;display:inline-block;border-radius:50%;border:2px solid #8da9b5;background:#8da9b5}
.track i{position:absolute;top:-5px;transform:translateX(-50%)}
.higher i,.lower i{width:11px;height:11px;top:-6px;background:var(--teal);border-color:var(--teal)}
.lower i{background:white;border-color:var(--navy)}
.annual{font-size:.85em;table-layout:fixed;min-width:730px}
.names{width:100px}
.annual td,.annual th{text-align:center;padding:6px 0}
.annual th:first-child{text-align:left;padding-left:6px}
.annual i{vertical-align:middle;margin-right:6px}
.lines td{border:0;padding:0}
.lines div{height:112px;display:flex;flex-direction:column;justify-content:space-between;align-items:end;padding-right:10px;color:var(--slate)}
.lines span:only-child{margin:auto 0}
.lines svg{display:block;height:112px;width:100%}
.lines g{fill:var(--teal);stroke:var(--teal);stroke-width:2}
.lines g.lower{fill:white;stroke:var(--navy)}
.lines g path{fill:none}
.lines g.lower path{stroke-dasharray:5 4}
.notes p{margin-top:5px}
footer{font-size:.8em;color:var(--slate);border-top:1px solid var(--light);padding-top:12px;margin-top:20px}
@media screen and (max-width:760px){
 main{padding:22px 18px;margin:0}
 .pair{display:grid;grid-template-columns:auto 1fr}.pair i,.comparison .plot{display:none}
 .comparison th,.comparison td{padding:9px 6px}
 .annual th:first-child{position:sticky;left:0;background:#fff}
 .bt-story br{display:initial}
}
@page{size:A4 portrait;margin:13mm 12mm}
@media print{
 body{background:white;font-size:10pt;line-height:1.55;print-color-adjust:exact;-webkit-print-color-adjust:exact}
 main{margin:0;padding:0;max-width:none;box-shadow:none}
 header{padding-bottom:10px}button{display:none}h1{font-size:16pt}
 section,.pair{margin-top:14px}.bt-story{padding-bottom:12px}
 .bt-story h2{font-size:17pt;margin:4px 0}
 .scroll{margin-top:6px;overflow:visible}
 .comparison th,.comparison td{padding:7px 8px}
 .annual{min-width:0;font-size:8.4pt}.names{width:90px}
 .annual td,.annual th{padding:4px 0}.lines td{padding:0}
 .notes p{margin-top:4px}
 footer{margin-top:13px;padding-top:8px}
}
"""
