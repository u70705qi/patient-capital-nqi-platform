"""Local guide. Inputs, evidence and responses remain in Streamlit's browser session."""
from pathlib import Path
import html
import re
import streamlit as st
from guide_knowledge import GUIDE
from guide_semantic import semantic_scores
from reading_notes import METHOD, TRADEOFF, CORPUS


EXTRA = [
    ("研究首页","你们在研究什么？","我们想知道，愿意长期陪伴企业的资本，是否与后续的研发、专利和生产效率有关。先读年报，再核对主动基金有没有长期持股，最后比较企业第二年的表现。","因子回测","课题 研究方向 项目介绍 做什么 目的 主要内容"),
    ("因子回测","专利对数点是什么意思？","把每家企业的专利申请量加 1 后取自然对数，再对这些数求平均。这样可以保留零申请的企业，也能减小个别申请量特别大的企业对结果的影响。差值不能直接读成专利件数。","","对数点 对数值 ln 数字化专利 专利数 为什么取对数"),
    ("因子回测","一个公司年度是什么意思？","一家企业在一年里的记录算一个公司年度。同一家企业连续记录三年，就贡献三个公司年度。因此样本数不等于企业家数。","","公司年度 公司年 公司数量 企业家数 观测数"),
    ("因子回测","什么是标准误？","它衡量样本均值的估计有多不确定。图中短线向两边各延伸一个标准误。它没有校正同一家企业跨年数据的相关性，不能单靠线段重叠判断显著性。","","标准误 误差线 线段 区间"),
    ("因子回测","百分点和百分比有什么区别？","例如两组研发投入强度分别为 5% 和 3%，相差 2 个百分点。这里是两个比例直接相减。","","百分点 百分比 差多少"),
    ("文本识别","FinBERT 是什么？","它是用于金融文本的语言模型。平台用它结合上下文识别年报中具体的长期投入表述。单句分数反映模型判定，不等于企业会兑现承诺的概率。","","finbert 金融语言模型 怎么工作 原理"),
    ("文本识别","竖线和圆点分别是什么意思？","圆点是模型给这句话的分数。固定阈值约为 0.1478，达到阈值的句子计为实质性长期表述。打开「判定阈值」可以试用别的分界值，原研究设定不变。","","竖线 圆点 0.1478 阈值 分界线"),
    ("开放资源","助手用的是什么模型？","自由提问由本机的中文 BGE 模型匹配项目问答，当前结果通过页面数据计算。它只解读这个平台，不访问外部对话接口。","","在线 离线 小助手 大模型 问答 数据隐私 联网"),
]
ITEMS = [(page,*entry) for page,info in GUIDE.items() for entry in info["questions"]] + EXTRA
DOCS = [row[1]+" "+row[4] for row in ITEMS]


def current_result(text):
    if text:
        st.session_state["_guide_fact"]=text


def factor_result(payload, measure, mode, scope, n, unit, annual_note=""):
    groups=payload["groups"]
    valid=[g for g in groups if g["mean"] is not None]
    if not valid:
        return
    fmt=lambda x: (f"{x:.2f}%" if payload["rate"] else f"{x:.4f}") if x is not None else "无有效值"
    a,b=groups[-1], groups[0]
    base_label=b["label"]+"组" if b["label"]=="无长期持股" else b["label"]
    detail=f"{scope}按上年{mode}分组，共 {n:,} 个有效公司年度。"
    if len(valid)==len(groups):
        best=max(valid,key=lambda g:g["mean"])
        if sum(g["mean"]==best["mean"] for g in valid)==1:
            detail+=f'{best["label"]}的次年{measure}均值最高，为 {fmt(best["mean"])}。'
    if a["mean"] is not None and b["mean"] is not None:
        diff=a["mean"]-b["mean"]
        f=".2f" if payload["rate"] else ".4f"
        val=format(abs(diff),f)
        if diff and float(val)==0:
            val=f"{abs(diff):.2g}"
        if diff==0:
            detail+=f'{a["label"]}与{base_label}的均值相同。'
        else:
            detail+=f'{a["label"]}比{base_label}{"高" if diff>0 else "低"} {val}{unit}。'
    else:
        detail+="有一端缺少有效观测，不能比较两端差值。"
    detail+=annual_note
    detail+="这里比较的是对数均值，不能当作专利件数。" if "对数" in unit else "这里只能说明样本中的差异。"
    current_result(detail)
    st.session_state["_guide_annual"]={str(year):f"{year} 年的{measure}均值为"+"、".join(
        g["label"]+" "+fmt(g["series"][i]) for g in reversed(groups))+"。"
        for i,year in enumerate(payload["years"])}


def answer(page, text, fact="", annual=None):
    """Answer from the local guide or selected data. Ask to clarify uncertain matches."""
    q = re.sub(r"[\s，。？！？、,?!]+", "", text).lower()
    info = GUIDE[page]

    def reply(item, evidence=""):
        source, _, response, target, _ = item
        return response, target or (source if source != page else ""), source + evidence

    if not q or q in ("你好", "您好", "在吗", "hi", "hello", "嗨", "你好呀"):
        return info["intro"] + info["next"], info["go"], page
    if re.search(r"快速查找|全站搜|站内搜|放大镜|ctrl\+?k|快捷键|怎么搜(?:索)?企业|在哪搜", q):
        return ("先关闭助手，点顶栏放大镜，或按 Ctrl + K（Mac 用 ⌘ + K）。"
                "试着输入 C13004、福建或绿色专利，按上下键选择，回车打开。搜索企业默认进入该企业有记录的最近一年。"), "", "快速查找"
    if (page == "因子回测" or "回测" in q) and re.search("简报|打印|存为pdf|导出pdf|保存结果|下载结果|导出结果",q) and "诊断" not in q:
        return reply(next(item for item in ITEMS if item[1] == "怎样下载回测简报？"))
    if page in ("研究首页", "企业诊断") and re.search("图上.*年份|选年|切换年份|年份.*(联动|简报|点击)|换个年份", q):
        action = ("首页的绿色按钮会显示选中的年份，点击即可进入这一年的企业档案。" if page == "研究首页"
                  else "诊断、下载的简报和同年参照会跟着更新。")
        return "悬停可预览。点击图中有记录的年份，或按方向键后回车选定。"+action, "", page
    if re.search(r"全量|四万|4万|年度均分",q) and re.search(r"识别|帮助|变准|提高|优化|训练|效果",q):
        return ("全量评分能帮我们发现需要回看原文的报告。每份年报的均分不能验证某一句是否判对。"
                "可以从原文抽取随机句和两条判定线有分歧的句子，交给人工复核，再独立检验误判率。"
                "当前输入框直接调用原模型，不用全量预测充当人工标注。"), "", "全量评分的用途"
    if re.search(r"全量|四万|4万|41628|41636|41[，,]?628|41[，,]?636|年度均分|年报评分.*用",q):
        return CORPUS, "" if page=="文本识别" else "文本识别", "全量评分与面板核验"
    if page=="文本识别" and fact and re.search("高分|分数.{0,4}高|得分.{0,4}高|证据不足|为什么.*表态|试错|科研攻关|过线.*待核|过线.*复核|这句.*具体",q) and not re.search("阈值.*来源|行业标准|兑现|原理|如何改写",q):
        return fact,"","本次文本识别"
    if re.search(r"阈值|判定线|分界线|0\.(?:1478|17478)|过线",q) and not re.search("操作|怎么调|如何调|竖线|圆点",q):
        if re.search("权威|来源|哪来|哪里|出处|依据|标准",q):
            return METHOD+"这是本项目从样本中选出的值，不是行业标准。验证句来自 232 家企业的 294 份年报，留有巨潮资讯原页记录。", "", "项目验证阈值记录"
        return METHOD+TRADEOFF, "", "验证集与独立测试"
    if page=="文本识别" and fact and re.search("分数.*低|得分.*低|这么低|那么低|要复核|待核|需复核",q) and "词典" not in q:
        return fact,"","本次文本识别"
    if q=="词典和模型为什么会不一致":
        return "词典只统计固定词语的出现次数。FinBERT 还会读上下文，所以一句话没有命中关键词也可能得高分，频繁出现长期一词也可能得低分。","","文本识别"
    for item in ITEMS:
        if text.strip() == item[1]:
            return reply(item)
    if page=="因子回测" and fact and (re.fullmatch(r"(这(个|些)?|这个图上(的)?|图中(的)?|这里的)?(数字|数值)(什么意思|是什么意思|代表什么|怎么看)",q) or re.fullmatch(r"这(张)?图(怎么看|什么意思|是什么意思|讲什么)",q)):
        return "每行是一组企业，圆点越靠右，这一组的次年均值越高。"+fact,"","当前分组对比"
    if page=="因子回测" and fact and re.search("哪组(的)?(专利|申请|数字化)|哪些企业|哪一组|哪组最|持股越|谁最|组间差|差了多少|每年都|连续几年|有几年|逐年比较",q) and not re.search("20[0-9]{2}|为什么|因果",q):
        return fact,"","当前分组对比"
    if fact and q == "帮我读一下当前结果":
        return fact, "", "当前页面数据"
    if page=="文本识别" and fact and re.search("真耐心|假耐心|伪耐心|判定|是真|是假|这个分数|真还是假|怎么理解|评分结果|真伪|真假",q) and not re.search("证明|兑现|词典|造假|定义|什么是",q):
        return fact,"","本次文本识别"
    if re.search("真耐心|假耐心|伪耐心|真长期|伪长期|是真还是假|真假耐心",q) and not re.search("证明|兑现|造假",q):
        return "真耐心指文本体现了实质性的长期计划。假耐心指口号或缺少具体长期投入信息的表述。它们是文字分类，判断企业是否履约还需要后续证据。","文本识别","文本判定口径"
    if re.search(r"荐股|选股|买入|买哪|哪只股|股票推荐|股价预测|股市行情|股票代码|"
                 r"推荐.{0,8}(股票|个股|证券|基金)|(?:股票|个股|基金|股价).{0,9}(推荐|涨|跌|买|卖|投资|收益|行情|价格)", q):
        return "平台只展示研究统计和脱敏样本，无法查询实时行情、推荐买卖或反推企业身份。", "开放资源", "数据使用边界"
    if re.search(r"助手|问答|你是|你用|聊天|联网|离线|外部接口", q) and re.search(
            r"联网|上网|在线|离线|模型|大语言|大模型|生成式|生成答案|数据隐私|上传|接口|怎么工作|ai|gpt", q):
        return ("回答来自本站项目问答和当前页面数据。助手用本地 BGE 模型匹配问题，模型不可用时改用关键词。"
                "它不会搜索互联网，也不调用外部对话接口。"), "", "助手工作方式"
    if re.search(r"(?:项目|课题|你们).{0,7}(?:研究什么|研究啥|研究的是什么|做什么|干什么|干嘛|目的|介绍|主要内容)|"
                 r"研究方向|项目介绍|研究内容|研究什么|主要做什么|主要内容|研究目的", q):
        return reply(EXTRA[0])
    if re.search(r"(?:你|平台|网站|助手|这里|小白).{0,10}(?:能.{0,5}(?:做什么|干什么|干嘛|做啥|帮什么|查什么)|"
                 r"什么用|有哪些功能|完全不懂)|^(?:我)?(?:完全|一点也|啥也)?(?:看不懂|不懂|不会用|不知从何入手)$", q):
        return ("可以从「企业诊断」看一家公司在同行中的位置，用「文本识别」读一段年报，"
                "或到「因子回测」比较不同组次年的表现。我能解释图表、指标和操作步骤。"), "企业诊断", "平台导览"
    for destination, section in GUIDE.items():
        if destination in q and (q == destination or re.search("打开|带我|进入|前往|跳到|到哪|在哪里|在哪儿|^去", q)):
            return section["intro"], destination, destination
    if re.search("下一步|接下来|然后呢|下一页|往哪|接着干|接着做", q) and len(q) < 18:
        return info["next"], info["go"], page
    if re.search(r"回测.{0,4}(干嘛|做什么|什么用|干什么|什么意|是啥|是什么)|什么是因子回测", q):
        return GUIDE["因子回测"]["intro"] + "这里比较的是企业表现，不计算股票买卖收益。", "因子回测", "因子回测"

    # Specific questions take precedence over a generic reference to a chart or score.
    if re.search(r"(?:年报|文本|句子|打分|评分|模型|识别|finbert).{0,15}(准不准|准确|靠谱吗|准吗|精度|可信|可靠|评测)|准确率|auc", q):
        return ("363 句独立测试文本中，FinBERT 按预设阈值判对 306 句，准确率 84.3%。"
                "这个数字衡量句子分类表现，不能推算企业兑现承诺的概率。"), "文本识别", "模型评测"
    if re.search("落实|兑现|履约|履行|说到做到|说的算数|说了就会做|真的会做", q):
        return ("仅凭年报无法判断承诺是否兑现。模型识别表述是否具体，基金持股反映投资者的选择。"
                "要核实履约，还得看后续实际投入和项目进展。"), "文本识别", "识别边界"
    if re.search(r"一笔钱|钱.{0,6}耐心|有没有耐心|如何衡量耐心资本|耐心资本.{0,5}(怎么算|怎么衡量|如何计算|怎么判断|怎么测)", q):
        return ("先看年报是否写明长期计划，再看主动基金是否连续持股满 12 个季度。"
                "双维 PCI 将文本得分和持股强度分别标准化后等权合成，不能直接判断投资者动机。"), "言行象限", "指标口径"
    if re.search(r"(同行|同业|企业|公司).{0,12}(排第|第几|多少名|排在|行业位置|排名|分位)", q) and not re.search("省市|省份", q):
        if page == "企业诊断" and fact and re.search("这家|当前|这间", q):
            return fact, "", "当前页面数据"
        return ("到「企业诊断」点「切换企业」，选择脱敏编号和年份。页面显示同年同行的分位区间，"
                "无法确定精确名次。"), "企业诊断", "企业诊断"
    if re.search(r"(?:比较|对比|对照|对标).{0,8}(?:两家|同行|同业)|(?:两家|同行|同业).{0,10}(?:比较|对比|对照|对标|一起看)", q):
        return reply(next(row for row in ITEMS if "两家企业放在一起" in row[1]))
    if re.search(r"单省|一个省|某个省|某省|各省|看省份|查省份|省份.{0,6}(查|看)|怎么查.{0,6}省", q):
        return ("打开「宏观数据」，选好指标和年份，在「单省分析」中选省份。"
                "要看各省相对位置可切到「省市排名」，比较多地请用「十年对比」。"), "宏观数据", "宏观数据"
    if page=="因子回测" and re.search("横轴|坐标|横坐标|圆点|虚线",q) and "散点" not in q:
        return "分组图的每一行是一组企业。圆点越靠右，次年指标的均值越大。点选一行能看到样本量和标准误。年度图横轴是结果年份，纵轴是当年组均值。","","回测读图"
    if re.search("散点|象限|横轴|纵轴|横坐标|纵坐标", q) and re.search("两[个条]?轴|横轴|纵轴|坐标|左右|上下|怎么看|怎么读", q):
        return reply(next(row for row in ITEMS if "散点图的左右" in row[1]))
    if re.search(r"年报|一段文本|一段话", q) and re.search(r"帮我看|逐句|上传|导入|分析一段|怎么分析|怎么看一段|粘贴", q):
        return reply(next(row for row in ITEMS if "如何分析一段年报" in row[1]))
    if re.search(r"专利.{0,9}(取对数|对数|件数|是数量)|(?:数字|数值|均值|是不是).{0,9}专利(?:数|件|量)|取自然对数", q):
        return reply(EXTRA[1])
    if re.fullmatch(r"(?:请问|想知道)?(?:什么是|啥是)?(耐心资本|新质生产力|finbert|pci|nqi|双维pci)(?:是什么|是啥|什么意思|怎么理解|的定义|怎么算|如何合成|怎么衡量)?[啊呢呀吗]?", q):
        for name, needle in [("finbert","FinBERT 是什么"), ("pci","双维 PCI 是"), ("新质生产力","新质生产力怎么"),
                             ("nqi","新质生产力怎么"), ("耐心资本","什么是耐心资本")]:
            if name in q:
                return reply(next(it for it in ITEMS if needle in it[1]))

    if re.search("下载|导出", q) and (page not in ("企业诊断", "文本识别") or re.search("数据集|开放数据|汇总数据", q)):
        return "到「开放资源」的「数据与引用」选择需要的数据集，点击下载即可获取汇总数据或脱敏分位。", "开放资源", "数据与引用"
    if re.search(r"因果|导致|证明|促使|因为什么|造成|为什么.*更[高低]|为什么.*最[高低]|有没有影响", q) and page == "因子回测":
        return "当前比较没有排除行业、规模等因素。图上可以读出哪一组更高，不能据此判断产生差异的原因。", "", "分组口径"
    if "标准误" in q:
        return EXTRA[3][2], "", "分组口径"
    if "对数" in q and not re.search(r"\d+\.\d+|哪组|哪一组", q):
        return reply(EXTRA[1])
    if re.search(r"个公司年度|公司年(?:度)?是什么意思|公司年.{0,5}几家", q) or (page == "因子回测" and "有几家" in q):
        return reply(EXTRA[2])
    year = re.search(r"20\d{2}", q)
    if year and re.search("差|高|低|数据|各组|两组|值|情况|表现|多少|年呢|排名|如何", q):
        if page == "因子回测" and annual:
            return annual.get(year[0], "该年份不在当前筛选区间，请先调整「筛选样本」中的目标年份。"), "", "当前年度数据"
        if re.search(r"组|回测", q):
            return "请到「因子回测」选择分组和指标，再在「年度走势」中查看目标年份的组均值。", "因子回测", "年度数据范围"
    if re.fullmatch(r"(?:请问)?(?:这个|这几个|这些|这里的|这边的|这|图上[的]?|图中[的]?|这?页[面上]*的?)?(?:数字|数值|数|分数)(?:是啥|是?什么意思|指什么|代表什么|怎么看|怎么理解|是什么)(?:啊|呢|呀|吗)?", q):
        return "你指的是哪个数字？请带上指标名或图中的标签，例如「Q5 是什么意思」或「第 80–90 分位是什么意思」。", "", "需要补充信息"
    if fact and re.search(r"这(?:张|个|幅)?(?:图|表|结果)|图里|当前(?:结果|数据|样本|比较|企业)|本次|哪一?组|最高|最低|差多少|相差|差距|样本量|这家|这段|这几句|实际结果|今年|谁高|能得出|读图|解读|[0-9]\.[0-9]", q):
        return fact, "", "当前页面数据"
    if re.search("哪儿开始|看不懂|咋用|这一页|这个页面|本页|这个网页|怎么操作|怎么用|怎么开始|从哪[里儿]看|怎么入手|去哪里看", q) and not re.search("图|分数|概率|曲线|数字|结果|数据", q):
        return info["intro"] + (info["questions"][0][1] if page in ("文本识别", "因子回测", "研究首页") else info["next"]), info["go"], page

    scores = semantic_scores(text, DOCS)
    if scores is None:
        st.session_state["_guide_offline_keywords"] = True
    ranking = []
    for i, (src, prompt, response, dest, keywords) in enumerate(ITEMS):
        words = [k.lower() for k in keywords.split() if len(k) > 1 and k.lower() in q]
        sem = scores[i] if scores else 0
        boost = min(.2, sum(.032 * min(4, len(term)) for term in words))
        ranking.append((sem + boost + (.035 if src == page else 0), sem, boost, i))
    ranking.sort(reverse=True)
    score, sim, boost, best = ranking[0]
    src, prompt, response, target, _ = ITEMS[best]
    gap = score - ranking[1][0]
    if (sim >= .63 and gap >= .055) or (sim >= .53 and boost >= .064 and gap >= .025) or (not scores and boost >= .09):
        return reply(ITEMS[best], " · 本地语义检索" if scores else " · 关键词检索")
    if sim > .50 or boost:
        other = ITEMS[ranking[1][3]][1]
        return f"还不能确定你指的是哪一点。可以试着问「{prompt}」或「{other}」。", src if src != page else "", "相关问题"
    return "项目资料里没有找到可靠答案。可以问我如何读图、比较企业、核对指标或下载数据。", "", "仅限本站研究内容"




def _ask(prompt=None):
    st.session_state["_guide_pending"]=(prompt if prompt else st.session_state.get("guide_input","")).strip()[:180]


def _toggle():
    st.session_state["_guide_on"]=not st.session_state.get("_guide_on",False)


@st.fragment
def render_guide(page):
    s=st.session_state
    if not s.get("_guide_on"):
        with st.container(key="guide_launch",gap=None):
            st.button("研究助手",key="guide_open",icon=":material/chat_bubble_outline:",on_click=_toggle)
        return
    info=GUIDE[page]
    fact=s.get("_guide_fact","")
    if (page,fact)!=s.get("_guide_context"):
        s["_guide_context"]=(page,fact)
        s["_guide_history"]=[]
    chat=s.get("_guide_history",[])
    # The backdrop is a real button in this fragment so dismissal keeps page state.
    st.button("关闭研究助手", key="guide_dismiss", type="tertiary", shortcut="Esc",
              on_click=s.update, args=({"_guide_on":False},))
    with st.container(key="guide_window", gap=None):
        with st.container(key="guide_bar",horizontal=True,vertical_alignment="center",gap=None):
            status="本地检索" if s.get("_guide_offline_keywords") or not (Path(__file__).parent/"guide_model/model.safetensors").exists() else "本地 AI"
            st.html(f'<div class="guide-title">研究助手 <small>{status}</small></div>')
            st.button("收起", key="guide_close",icon=":material/close:",type="tertiary",on_click=_toggle)
        pending=s.pop("_guide_pending","")
        if pending:
            with st.spinner("正在查阅本地研究资料…"):
                reply,to,source=answer(page,pending,fact,s.get("_guide_annual"))
            chat=(chat+[(pending,reply,to,source)])[-5:]
            s["_guide_history"]=chat
        if chat:
            asked,reply,to,source=chat[-1]
            st.html(f'<div class="guide-dialog" aria-live="polite"><p class="guide-ask">{html.escape(asked)}</p>'
                    f'<p class="guide-reply">{html.escape(reply)}</p><small>依据　{html.escape(source)}</small></div>')
            if len(chat)>1:
                with st.expander("之前的提问"):
                    for asked,reply,*_ in reversed(chat[:-1]):
                        st.html(f'<div class="guide-dialog"><p class="guide-ask">{html.escape(asked)}</p><p class="guide-reply">{html.escape(reply)}</p></div>')
            with st.container(key="guide_further",horizontal=True, gap="small"):
                st.button("其他问题",key="guide_restart",on_click=s.update,args=({"_guide_history":[]},),type="tertiary")
                if to and to!=page:
                    jump(to)
                elif not to and info["go"]!=page:
                    jump(info["go"])
        else:
            st.html(f'<div class="guide-intro"><small>{page}</small><p>{info["intro"]}</p></div>')
            questions=[item[0] for item in info["questions"]]
            if page=="研究首页":
                questions=["你们在研究什么？", "什么是耐心资本？", "新质生产力怎么衡量？"]
            if fact:
                questions.insert(1 if page=="研究首页" else 0,"帮我读一下当前结果")
            if page=="文本识别" and fact and ("耐心" in fact or "复核" in fact):
                questions=["这段话是真耐心还是假耐心？","判定线为什么是 0.1478？","全量年报评分用在了哪里？"]
            if page=="因子回测" and fact:
                questions=[questions[0],"专利对数点是什么意思？" if "对数" in fact else "两个选择框怎么搭配？","均值更高就能说明因果吗？"]
            with st.container(key="guide_prompts",gap=None):
                for i,prompt in enumerate(dict.fromkeys(questions[:3])):
                    st.button(prompt,key=f"guide_q_{i}",on_click=_ask,args=(prompt,),width="stretch",type="tertiary")
            st.html(f'<div class="guide-next">下一步　{info["next"]}</div>')
            jump(info["go"])
        with st.container(key="guide_composer",gap=None), st.form("guide_submit",clear_on_submit=True,border=False):
            with st.container(key="guide_write",horizontal=True,vertical_alignment="center",gap="small"):
                st.text_input("向研究助手提问",key="guide_input",placeholder="输入你想了解的问题…",label_visibility="collapsed")
                st.form_submit_button("发送",type="primary",on_click=_ask)


def jump(to):
    if st.button("前往"+to, key="guide_jump",icon=":material/arrow_forward:",type="tertiary"):
        if to=="开放资源":
            history=st.session_state.get("_guide_history",[])
            entry=history[-1][1] if history else GUIDE[st.session_state.active_page]["next"]
            st.session_state.resources_view="数据与引用" if re.search("下载|数据与引用|引用|导出",entry) else "指标口径"
        if to=="文本识别":
            history=st.session_state.get("_guide_history",[])
            st.session_state.text_tab="模型评测" if history and history[-1][-1]=="模型评测" else "逐句识别"
        if to=="企业诊断":
            st.session_state.firm_mode="样本档案"
            if st.session_state.active_page=="研究首页" and st.session_state.get("_guide_case"):
                st.session_state.diagnosis_target=(st.session_state["_guide_case"],st.session_state.get("case_year",2024))
        st.session_state.active_page=to
        st.session_state["_guide_on"]=False
        st.session_state["_guide_history"]=[]
        st.rerun()

