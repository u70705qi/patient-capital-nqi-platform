"""Presentation notes only. No change to FinBERT decisions, weights or empirical data."""
from finbert_live import FROZEN_THRESHOLD

# From 验证阈值.json, 正式训练验证评价.csv, 独立测试评价.csv in outputs/模型评估.
METHOD = (
    f"研究判定线是 {FROZEN_THRESHOLD:.10f}。在 371 句有人工标注的验证文本上比较 372 个候选值，"
    "这一条线的正类 F1 最高（0.8791）。F1 同时考虑找出的承诺有多少正确，以及真实标注的承诺有多少被找出。"
)
TRADEOFF = (
    "独立测试的 363 句没有参与选线。与 0.5 相比，研究判定线少漏掉 14 句实质性承诺，同时多误判 6 句。"
    "两种判断不一致时，建议结合原文复核。"
)
CORPUS = (
    "全量年报评分覆盖 2015–2024 年、5,600 家企业的 41,636 个公司年度。"
    "剔除有效句不足 20 句的 8 个评分后，41,628 个年度均分可用。"
    "均分用于构建双维耐心资本指数、企业同行分位、地区汇总和回测分组。"
    "句级判定线只影响句子分类，不改变这些均分。"
)

def review_flag(text, score, threshold=FROZEN_THRESHOLD):
    """Legacy entry point for local checks. The UI also uses the reason and example."""
    from evidence_review import review_sentence
    return review_sentence(text, score, threshold).flag

def score_message(score, threshold, unlocked):
    # Avoid displaying two identical rounded values as being strictly different.
    digits = 10 if f"{score:.4f}" == f"{threshold:.4f}" else 4
    hit = score >= threshold
    name = "试测线" if unlocked else "研究判定线"
    message = f"FinBERT 得分 {score:.{digits}f}，{'达到' if hit else '低于'}{name} {threshold:.{digits}f}"
    if FROZEN_THRESHOLD <= score < .5:
        if unlocked:
            message += f"。按研究判定线 {FROZEN_THRESHOLD:.4f} 会通过，按 0.5 对照线未通过"
        else:
            message += "，低于 0.5 对照线"
    return message
