"""Conservative reading prompts for the interactive preview only.

Based on the five dimensions in the application (p. 7) and the annotation
guide. These text patterns are not human labels, model features, or data for
the research panel. No inference about delivery of a promise is possible.
"""
from dataclasses import dataclass
import re
from unicodedata import normalize

from finbert_live import FROZEN_THRESHOLD


@dataclass(frozen=True)
class Reading:
    flag: str = ""
    reason: str = ""
    example: str = ""


HEADLINES = {
    "表态": "仅有表态，证据不足",
    "待核": "承诺依据不足，需复核",
    "分歧": "两种判定不一致，需复核",
    "试测": "试测与研究判定不同，需复核",
    "冲突": "表述与得分不一致，需复核",
}
SHORT = {"表态": "仅有表态，待核", "待核": "证据待核", "分歧": "两条线判定不同，待核",
         "试测": "试测与研究判定不同，待核", "冲突": "表述与得分不一致，待核"}

# Illustrations are explicitly labelled as fictional in the interface.
RISK_EXAMPLE = "即使短期利润下降，公司仍将继续投入核心技术研发，以形成长期竞争优势。"
PLAN_EXAMPLE = "公司计划将现有人工检测线改造成自动检测线。"
GREEN_EXAMPLE = "公司计划到 2028 年将单位产品碳排放量较 2024 年降低 20%。"
CONFIDENCE = r"信心|乐观|看好|坚信|深信|相信|憧憬|充满希望|满怀希望|满怀期待|信念|充满期待"
ATTITUDE = CONFIDENCE + r"|鼓励|倡导|支持|重视|致力于|坚持|大力|努力|践行|秉持|积极响应"
VAGUE = (r"(?:加大|加强|扩大|加快|持续|积极|推进|推动|坚持|提升|强化|不断|促进|增加|继续|加速)"
         r"(?:对|科技|技术|科研|研发|创新|长期|战略|自主|公司|企业|各项|相关|各类|高质量){0,5}"
         r"(?:投入|投资|创新|升级|转型|发展|研发|力度|竞争力|能力|布局|战略|建设|工作|攻关|合作|改革|突破)"
         r"|长期主义|高质量发展|战略定力|共创未来|勇于创新|长期价值|积极布局")
RISK = r"试错|容错|容忍|宽容失败|允许失败|接受失败|容许失败"
COST = (r"(?:短期|当期|初期|前期|近期).{0,12}(?:亏损|损失|承压|波动|下降|下滑|成本|压力|摊薄|代价|牺牲|减少|拖累)"
        r"|(?:利润|业绩|收益).{0,5}(?:下降|承压|下滑|波动|摊薄|受损)|(?:承担|承受|容忍|接受).{0,8}(?:亏损|损失|失败成本)")
BENEFIT = (r"(?:长期|长远|未来|核心|持续).{0,9}(?:竞争|技术能力|技术积累|研发能力|创新能力|技术优势|技术突破|技术壁垒|回报|收益)"
           r"|(?:积累|掌握|形成|提升|增强|建立|攻克|突破|巩固).{0,6}(?:核心技术|技术能力|技术壁垒|技术储备|竞争力|关键技术)")
ACCEPT = r"接受|愿意|容忍|甘愿|宁可|不惜|允许|承担|承受|容许|牺牲|以换取|(?:即便|即使|哪怕|纵使|尽管|就算).{0,30}(?:仍|依然|也将|也要|坚持|继续|不削减|不减)"
DOWNTURN = r"(?:行业|需求|市场|景气|订单|周期|经济|营收).{0,6}(?:低谷|萎缩|下滑|下降|衰退|下行|低迷|放缓|波动|收缩)|逆周期|逆势|穿越周期"
GREEN = r"绿色|低碳|双碳|减排|减碳|降碳|节能|碳排放|能耗|电耗|可再生能源|清洁能源"
TIME = r"未来|今后|明年|后年|下年|下一(?:年|步|阶段)|到期前|[一二三四五六七八九十百两\d]+(?:个)?(?:年|月|季度)|年底|年内|每年|逐年|每季度"
AMOUNT = r"[一二三四五六七八九十百千万亿两\d.]+(?:美元|元|%|亿元|万元|吨|台|座|套|项|条|家|兆瓦|千瓦|件|人|个|度|倍)"
FORWARD = (r"计划|规划|拟(?:于|在|将|投|建|新|对|把|改|设|开|收|引|扩)|打算|承诺|力争|预计|目标|安排|确保|预算|可动用|"
           r"未来|今后|明年|下年|下一(?:步|阶段)|至20\d\d年|到20\d\d年|每年|按年|逐年|第[一二三四五六七八九十\d]+年|"
           r"将(?:会|继续|进一步|在|于|为|投入|投资|新建|建设|开发|研发|引进|推进|开展|实施|增加|扩|完成|成立|保留|保持|加大|启动|设立|建成|改造|改建|投产|升级|建立|把|对|重点|通过)|"
           r"将.{1,18}(?:改造为|改造成|升级为|替换为|延长至|提高到|提升至|降至|用于|转为)")
ACTION = (r"投入|投资|拨款|投建|投产|扩建|研发|研制|开发|建设|新建|增设|设立|引进|量产|收购|并购|扩产|增资|"
          r"回购|增持|改造|升级|启动|实施|攻克|研发预算|动用|考核|保留|验收|淘汰|替换|配备|建成|完成|成立|组建|落地|搬迁|铺设|开设|投放|搭建")
OBJECT = (r"产线|生产线|试验线|检测线|中试|样机|试点|试产|基地|工厂|厂房|工程|人才|设备|实验室|研究院|研发中心|车间|"
          r"测试|验证|平台|系统|考核周期|生产能力|产能|产业化|客户|供应链|门店|子公司|股权|股份|机器人|芯片|电池|"
          r"核心技术|关键技术|技术改造|新产品|专利|材料|工艺|软件|示范区|生产设施|[一-龥A-Za-z0-9]{2,}项目")
HISTORY = r"报告期内|上年度|去年|截至报告期末|已(?:于|经|将|投资|投入|建成|实现|完成|取得|启动|投产|改造|通过|建设)"
NEGATED = (r"(?:并不|不再|不会|不愿|拒绝|不能|不予|无意|无|没有|未|暂无|尚无|并未)(?:继续|再|任何|相关|明确|作出)?"
           r"(?:愿意|计划|打算|投入|投资|增加|开展|承担|承受|接受|容忍|支持|鼓励|安排|承诺|实施|建设|扩产|推进|启动|研发|预算|试错|容错|考虑)"
           r"|(?:取消|终止|放弃|暂停).{0,8}(?:计划|投入|投资|研发|建设|开发|项目)")


def review_sentence(text, score, threshold=FROZEN_THRESHOLD):
    """Read the target alone. Never borrow evidence from an unrelated neighbour.

    This can withhold a reader-facing verdict, never upgrade a model negative.
    No cutoffs are tuned to the held-out labels.
    """
    s = re.sub(r"\s+", "", normalize("NFKC", str(text)))

    def has(pattern):
        return re.search(pattern, s) is not None

    cost, benefit, accepts = has(COST), has(BENEFIT), has(ACCEPT)
    risk = cost and benefit and accepts
    time, amount, action, future = has(TIME), has(AMOUNT), has(ACTION), has(FORWARD)
    negated = has(NEGATED)
    green = has(GREEN) and time and amount and future and has(r"降低|下降|降至|减少|提高|达到|提升|减排|削减|占比|控制在|节约")
    counter = has(DOWNTURN) and has(r"仍|继续|坚持|保留|确保|维持|不减|逆势|加大|增加") and has(r"扩产|扩建|并购|研发|预算|投资|投入|收购") and (future or has(r"若|如遇|即使|即便|承诺"))
    investor = has(r"股东|投资者|资本市场") and has(r"引导|鼓励|建议|呼吁|邀请|希望") and has(r"关注|考察|评价|衡量|看重") and has(r"研发积累|研发投入|长期竞争力|长期回报|长期价值指标|核心技术|创新能力")
    # Practical, non-numeric project commitments count too. A date or budget
    # alone cannot establish a commitment, nor can the word '试错'.
    plan = future and action and (has(OBJECT) or amount) and not (has(HISTORY) and not has(r"未来|明年|下一|拟|将继续|计划将|计划于"))
    if has(GREEN) and not green and not has(r"试验线|厂房|车间|生产线|项目|基地|设备|实验室|技术改造|新建|扩建|投建|改造"):
        plan = False
    if has(r"试错|容错") and not (amount or has(r"预算|专项|拨款|考核周期|验收|退出机制|建设|改造|设立")):
        plan = False
    concrete = (risk or green or counter or investor or plan) and not negated
    if has(CONFIDENCE) and not concrete and not action:
        return Reading("表态", "这句话表达了信心或预期，还看不出企业准备采取什么行动。请核对同一事项的前后文。", PLAN_EXAMPLE)
    if score < FROZEN_THRESHOLD:
        if score >= threshold:
            return Reading("试测", "得分只达到本次试测线，未达到研究判定线。请核对原文。")
        if risk and not negated:
            return Reading("冲突", "得分未过研究判定线，但句中有可核对的承诺线索。建议结合上下文人工复核。")
        return Reading()
    if score < .5:
        return Reading("分歧", "按研究判定线会归为实质性表述，按 0.5 对照线则不会。请核对同一事项的前后文。")
    if negated:
        return Reading("待核", "原句含有否定或中止安排的表述。请核对企业究竟承诺了什么，以及承诺是否仍然有效。")
    if risk:
        return Reading("", "句中同时提到了愿意承担的短期代价和希望换取的长期收益。后续仍需核实投入是否持续。")
    if green or counter or investor or plan:
        return Reading()
    if has(RISK) or (cost and has(r"接受|承受|承担|容忍|愿意|以换取|平衡|牺牲")):
        if cost and not benefit:
            missing = "还需说明承受这项代价是为了积累哪种长期能力。"
        elif benefit and not cost:
            missing = "还需说明公司愿意为此承担什么短期代价。"
        elif cost and benefit:
            missing = "还需核对公司是否明确承诺承担短期代价，以换取长期收益。"
        else:
            missing = "还看不出公司愿意承担什么短期代价，又想换取哪种长期能力。"
        lead = "原句表达了支持试错的态度。" if has(r"(?:支持|鼓励|提倡|倡导|允许).{0,5}(?:试错|容错)") else "风险容忍需要同时说明短期代价与长期收益。"
        return Reading("表态" if has(ATTITUDE) and not cost else "待核", lead + missing, RISK_EXAMPLE)
    if has(HISTORY) and action and not future and not has("后续|打算|下一步|拟|将"):
        return Reading("待核", "原句提到了已经发生的事项。请核对企业下一步还承诺做什么。", PLAN_EXAMPLE)
    if has(GREEN) and has(ATTITUDE + "|" + VAGUE + "|绿色工厂|碳中和|双碳|节能减排") and not (future and action and has(OBJECT)):
        return Reading("表态" if has(ATTITUDE) else "待核", "谈到绿色转型，还需核对可量化的阶段目标和完成时间。", GREEN_EXAMPLE)
    if has(DOWNTURN) and not (action or amount or has(OBJECT)):
        return Reading("待核", "请核对企业是否明确承诺在行业下行时维持或增加某项具体投入。")
    if time and action and has(VAGUE) and not has(OBJECT) and not amount:
        term = re.search(r"(?:未来|今后)?[零一二三四五六七八九十百两\d]+(?:个)?(?:年|季度|月)", s)
        detail = f"提到了“{term.group()}”" if term else "提到了时间"
        return Reading("待核", f"原句{detail}，但没有写清投入对象或要完成的任务。请核对具体行动。", PLAN_EXAMPLE)
    # Only flag identifiable problems. A missing pattern can reflect other
    # wording or an action in neighbouring text, especially in long reports.
    if has(r"(?:鼓励|倡导|支持|重视|大力支持).{0,18}(?:研发|创新|攻关|研究|探索)|科研攻关") and not (amount or future or has(HISTORY)):
        return Reading("表态", "表达了对科研创新的支持，还需核对企业具体打算做什么、怎样投入。", PLAN_EXAMPLE)
    if has(ATTITUDE + "|" + VAGUE) and not (has(OBJECT) or amount or (future and action and has("用于|针对|围绕|落实|引入|开展|建成|实施|设立|建造|完成|收购|并购|扩建|改造"))):
        return Reading("表态", "原句表达了方向或意愿，尚未识别出可核对的长期安排。请补充同一事项的具体行动。", PLAN_EXAMPLE)
    return Reading()
