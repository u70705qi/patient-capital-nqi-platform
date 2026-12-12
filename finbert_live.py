"""Lazy CPU inference using the frozen target-adjacent-window-v1 contract.

No downloads, CSV writes or inference at import time. A dictionary result never
stands in for a model probability. Overlong targets are explicitly skipped.
"""
from __future__ import annotations

import html
import importlib.util
import re
import unicodedata
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[2] if len(APP_DIR.parents) > 2 else APP_DIR
if APP_DIR.parent.name == "outputs":
    PROJECT_ROOT = APP_DIR.parent.parent
LOCAL_MODEL_DIR = APP_DIR / "best_model"
MODEL_DIR = LOCAL_MODEL_DIR if LOCAL_MODEL_DIR.is_dir() else (PROJECT_ROOT / "outputs" / "模型评估" / "best_model")
FROZEN_THRESHOLD = 0.1478390545
MODEL_INPUT_SCHEMA = "target-adjacent-window-v1"
SPLIT_PATTERN = re.compile(r"[。！？；…]+[”’」』）)]*|\n+")
DIM_LEXICON = {
    "战略具体性": ["中长期规划", "长期战略", "五年规划", "三年规划", "3–5年", "3-5年", "技术路线", "产能规划", "前瞻布局"],
    "逆周期承诺": ["逆周期", "跨周期", "穿越周期", "逆势扩张", "逆势布局", "行业低谷", "周期底部", "长期深耕"],
    "风险容忍度": ["战略定力", "长期投入", "持续投入", "短期波动", "短期业绩波动", "短期阵痛", "容错", "试错", "长周期研发"],
    "绿色转型路线": ["碳达峰", "碳中和", "双碳", "绿色转型", "低碳转型", "碳减排", "节能降碳", "零碳"],
    "长期价值描述": ["长期价值", "长期回报", "长期主义", "耐心资本", "可持续回报", "价值投资", "高质量发展", "价值创造"],
}
EXAMPLES = {
    "示例 A：实质性真长期": "公司未来五年将累计投入20亿元用于新一代动力电池研发，研发投入占比保持在营业收入的8%以上。即便短期利润承压，公司也将坚持逆周期投入，确保每年不少于4亿元的研发预算。对于处于研发阶段的项目，公司将考核周期延长至五年，以专利授权、量产良率和客户验证进度考核团队。",
    "示例 B：口号式伪长期": "公司坚持长期主义，拥抱耐心资本，以高质量发展创造长期价值。我们将贯彻双碳转型理念，推动价值创造，保持战略定力，实现可持续回报。未来将持续关注市场机遇，努力开创新局面，践行长期战略。",
    "示例 C：混合型真实年报风格": "报告期内，公司坚持长期主义，践行高质量发展理念，携手各方创造长期价值。管理层持续关注外部市场环境，将与合作伙伴保持沟通，推动各项工作稳步开展。未来三年，公司计划累计投入研发资金约15亿元，用于下一代核心技术的开发和产业化，研发投入占营业收入的比例保持在10%以上。受行业需求下滑影响，当期净利润同比下降，公司仍增加研发投入2亿元，继续推进在建研发中心和试验线建设。公司对该项目采用五年考核周期，并接受投产初期对利润的摊薄。对于处于研发阶段的项目，公司将考核周期延长至五年，以专利授权、量产良率和客户验证进度考核团队。公司将积极响应双碳目标，与股东、客户和合作伙伴共同推动高质量发展。",
}


def split_spans(body: str) -> list[tuple[int, int]]:
    start, spans = 0, []
    for match in SPLIT_PATTERN.finditer(body):
        spans.append((start, match.end()))
        start = match.end()
    if start < len(body):
        spans.append((start, len(body)))
    return spans


def render_view(target: str, before: str, after: str) -> str:
    # Match the reference's boundary behavior: omit absent context sections;
    # when neither exists, use the target alone.
    if not before and not after:
        return target
    parts = ["【相邻前文】\n" + before] if before else []
    parts.append("【待判句】\n" + target)
    if after:
        parts.append("【相邻后文】\n" + after)
    return "\n\n".join(parts)


def make_window(target: str, before_full: str, after_full: str, tokenizer) -> tuple[str | None, str]:
    def token_count(text):
        return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])

    if token_count(target) > 512:
        return None, "超长目标句，已跳过（未截断）"
    before, after = before_full[-200:], after_full[:200]
    while True:
        rendered = render_view(target, before, after)
        n = token_count(rendered)
        if n <= 512:
            return rendered, "已评分"
        if not before and not after:
            return None, "超长目标句，已跳过（未截断）"
        if len(before) >= len(after) and before:
            before = before[max(1, len(before) // 8):] if n > 542 else before[1:]
        else:
            after = after[:-max(1, len(after) // 8)] if n > 542 else after[:-1]


def dictionary_hits(text: str) -> dict[str, int]:
    return {dim: sum(text.count(word) for word in words) for dim, words in DIM_LEXICON.items()}


def model_available(model_dir: Path = MODEL_DIR) -> bool:
    return model_dir.is_dir() and all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers"))


@st.cache_resource(show_spinner=False)
def load_model(model_dir: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    model.to(torch.device("cpu"))
    model.eval()
    if model.config.num_labels != 2:
        raise ValueError("正式模型应为二分类模型")
    return tokenizer, model


def analyze_text(body: str, model_dir: Path = MODEL_DIR) -> dict:
    spans = []
    seen = set()
    for a, b in split_spans(body):
        target = body[a:b].strip()
        normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", target)).strip()
        if len(target) >= 6 and normalized not in seen:
            spans.append((a, b))
            seen.add(normalized)
    rows = []
    for a, b in spans:
        target = body[a:b].strip()
        hits = dictionary_hits(target)
        rows.append({"序号": len(rows) + 1, "句段文本": target, "FinBERT 概率": None,
                     "真伪判定": "仅词典命中，尚不能判定真伪", "词典命中维度": "、".join(k for k, v in hits.items() if v) or "未命中词典关键词",
                     "词典命中次数": sum(hits.values())})
    result = {"rows": rows, "hits": dictionary_hits(body), "mode": "dictionary",
              "message": "当前使用云端轻量五维词典基线模式；不提供 FinBERT 概率或真伪分类。"}
    if not rows or not model_available(model_dir):
        return result
    try:
        import torch

        tokenizer, model = load_model(str(model_dir))
        windows, indices = [], []
        for i, (a, b) in enumerate(spans):
            window, status = make_window(body[a:b].strip(), body[:a], body[b:], tokenizer)
            rows[i]["真伪判定"] = status
            if window is not None:
                windows.append(window)
                indices.append(i)
        with torch.inference_mode():
            for offset in range(0, len(windows), 8):
                enc = tokenizer(windows[offset:offset + 8], padding=True, truncation=False, return_tensors="pt")
                probabilities = torch.softmax(model(**enc).logits.float(), dim=-1)[:, 1].cpu().tolist()
                for idx, probability in zip(indices[offset:offset + 8], probabilities):
                    rows[idx]["FinBERT 概率"] = probability
                    rows[idx]["真伪判定"] = "实质性长期表述" if probability >= FROZEN_THRESHOLD else "常规 / 未充分呈现长期表述"
        result.update(mode="finbert", message="正式 FinBERT · CPU 本地推理 · 冻结阈值 0.1478390545")
    except Exception:
        # Never expose local paths or raw model exceptions in the public UI.
        for row in rows:
            row["FinBERT 概率"] = None
            row["真伪判定"] = "仅词典命中，尚不能判定真伪"
        result["message"] = "本地模型暂不可用，已切换云端轻量五维词典基线模式；本次不输出模型概率。"
    return result


def sentence_card(row: dict, threshold: float = FROZEN_THRESHOLD) -> str:
    probability = row["FinBERT 概率"]
    if probability != probability:  # pandas represents skipped scores as NaN
        probability = None
    positive = probability is not None and probability >= threshold
    css = "sentence positive" if positive else "sentence neutral"
    badge = f"p = {probability:.4f}" if probability is not None else "未提供模型概率"
    return (f'<div class="{css}"><span class="probability">{badge}</span>'
            f'<b>{row["序号"]:02d}</b>　{html.escape(row["句段文本"])}'
            f'<div class="sentence-note">{html.escape(row["真伪判定"])} · '
            f'{html.escape(row["词典命中维度"])}</div></div>')
