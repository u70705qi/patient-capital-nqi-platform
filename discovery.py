"""Local public navigation index. Never index visitors' text, uploads or assistant messages."""
from pathlib import Path

import streamlit as st


HERE = Path(__file__).resolve().parent

# Display aliases are kept separate from the existing saved filter and export labels.
TARGETS = {
    "资本开支强度": "capex_intensity_w", "发明专利数量（对数）": "ln_pat_inv",
    "绿色专利（对数）": "ln_pat_green", "数字化专利（对数）": "ln_pat_digital",
    "研发投入强度": "rd_intensity_v2_w", "严格八项 NQI 水平": "NQI8_exland_strict_entropy",
    "LP-TFP 水平": "tfp_lp_w", "规模等权 NQI": "NQI8_scale_equal",
    "NQI 增长率": "NQI8_exland_growth", "TFP 增长率": "tfp_growth",
    "产学研合作占比": "pat_iur_share", "资本开支持续性": "capex_persistence",
}


@st.cache_data(show_spinner=False)
def navigation_index(firms, provinces, metric_labels):
    """Only keys from this index are accepted when a visitor chooses a result."""
    items, destinations = [], {}

    def add(key, title, page, hint, keywords="", *, group=None, featured=False, **settings):
        items.append(dict(id=key, title=title, group=group or page, hint=hint,
                          keywords=keywords, featured=featured))
        destinations[key] = (page, settings)

    add("read", "逐句识别年报", "文本识别", "分析一段长期投入表述", "真伪 真假耐心 评分 FinBERT 上传",
        text_tab="逐句识别", featured=True)
    add("firm", "查看企业档案", "企业诊断", "按脱敏编号查看企业历年分位", "企业查询 档案 同业对照 六维对照 简报",
        firm_mode="样本档案", featured=True)
    add("quad", "对照年报和持股", "言行象限", "查看企业在四组中的位置", "长期持股 散点图 主动基金 12季", featured=True)
    add("factor", "比较次年表现", "因子回测", "按上年得分或持股情况分组", "长期持股 分组 Welch 检验 年度走势 简报",
        featured=True)
    add("data", "数据与引用", "开放资源", "下载公开数据集和词典", "下载 数据库 CSV JSON 许可 开源 引用", featured=True,
        resources_view="数据与引用")
    add("home", "研究导览", "研究首页", "研究方法与十年企业案例", "研究背景 项目介绍 入门")
    add("sim", "企业指标自测", "企业诊断", "输入八项指标，估算行业分位", "行业标杆 差距 八项指标", firm_mode="指标自测")
    add("eval", "模型评测", "文本识别", "核对判定线、评测与年报评分", "FinBERT 黄金集 验证阈值 0.1478 准确率 41628",
        text_tab="模型评测")
    add("writing", "披露指南", "文本识别", "查看五个维度的披露示例", "改写 年报 具体性", text_tab="披露指南")
    add("methods", "指标口径", "开放资源", "查阅耐心资本与新质生产力的计算方法", "PCI NQI 测度 权重 指标定义",
        resources_view="指标口径")
    add("policy", "政策与问答", "开放资源", "按主题查看政策原文与来源", "法规 文件 政策库 FAQ", resources_view="政策与问答")
    for name, hint in [("行业排名", "比较行业平均水平"), ("区域走势", "对比东部、中部、西部、东北"),
                       ("省市排名", "对比内地省市"), ("十年对比", "选择多个省市或行业"), ("单省分析", "查看省情与全国均值")]:
        add("macro." + name, name, "宏观数据", hint, "地区 宏观数据 省份 省市", macro_tab=name)
    for label, field in TARGETS.items():
        add("metric." + field, metric_labels[field], "因子回测", "切换次年比较指标，保留原分组和筛选",
            label + (" 数字专利" if field == "ln_pat_digital" else ""), bt_target=label)
    if not provinces.empty:
        for name, rows in provinces.groupby("province"):
            add("province." + name, name, "宏观数据", "单省分析 · 查看与全国的差距", str(rows.region.iloc[-1]),
                group="省市", macro_tab="单省分析", profile_province=name)
    if not firms.empty:
        for row in firms.sort_values("year").drop_duplicates("anon_code", keep="last").sort_values("anon_code").itertuples():
            add("firm." + row.anon_code, row.anon_code, "企业诊断",
                f"{row.province} · {row.sector_name} · {int(row.year)} 年", row.ownership,
                group="脱敏企业", diagnosis_target=(row.anon_code, int(row.year)))
    return items, destinations


def open_view(page, **settings):
    st.session_state.update(active_page=page, _guide_on=False, **settings)


def find_destination(destinations):
    event = st.session_state.site_search
    key = event.get("navigate") if isinstance(event, dict) else event.navigate
    if isinstance(key, str) and key in destinations:
        page, options = destinations[key]
        open_view(page, **options)


def render_search(firms, provinces, metric_labels):
    # Components must be registered in the running Streamlit context, even if this
    # module had already been imported by a separate report or test process.
    quick_find = st.components.v2.component(
        "platform_quick_find", html='<div id="quick-find"></div>',
        js=(HERE / "quick_find.js").read_text(encoding="utf-8-sig"),
        css=(HERE / "quick_find.css").read_text(encoding="utf-8-sig"),
    )
    items, destinations = navigation_index(firms, provinces, metric_labels)
    with st.container(key="mast_find", gap=None):
        quick_find(data={"items": items}, key="site_search", width=38, height=38,
                   on_navigate_change=lambda: find_destination(destinations))
