"""Offline FAQ matching with BAAI/bge-small-zh-v1.5, revision 7999e1d (MIT).

Put guide_model/ next to this file. No calls to a model hub and no user-query cache.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path
from threading import RLock
import unicodedata

_MODEL_DIR = Path(__file__).resolve().parent / "guide_model"
_SHA256 = "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"
_LOCK = RLock()


@lru_cache(maxsize=1)
def _load(folder: Path):
    weights = folder / "model.safetensors"
    if not all((folder / part).is_file() for part in ("config.json", "tokenizer.json", weights.name)):
        return None
    if weights.stat().st_size != 95_827_648:
        return None
    digest = hashlib.sha256()
    with weights.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != _SHA256:
        return None

    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=0)
    return torch, tokenizer, load_file(str(weights), device="cpu")


def _cls(torch, state, ids, masks):
    """The pinned four-layer BGE encoder, using CPU PyTorch without importing a model hub."""
    fn = torch.nn.functional

    def linear(x, base):
        return fn.linear(x, state[base + ".weight"], state[base + ".bias"])

    def norm(x, base):
        return fn.layer_norm(x, (512,), state[base + ".weight"], state[base + ".bias"], 1e-12)

    batch, steps = ids.shape
    x = fn.embedding(ids, state["embeddings.word_embeddings.weight"])
    x += state["embeddings.token_type_embeddings.weight"][0]
    x += state["embeddings.position_embeddings.weight"][:steps]
    x = norm(x, "embeddings.LayerNorm")
    padding = masks[:, None, None, :].bool()
    for i in range(4):
        layer = f"encoder.layer.{i}."
        q, k, v = (linear(x, layer + "attention.self." + key).view(batch, steps, 8, 64).transpose(1, 2)
                   for key in ("query", "key", "value"))
        context = fn.scaled_dot_product_attention(q, k, v, attn_mask=padding)
        attention = context.transpose(1, 2).reshape(batch, steps, 512)
        x = norm(x + linear(attention, layer + "attention.output.dense"), layer + "attention.output.LayerNorm")
        mid = fn.gelu(linear(x, layer + "intermediate.dense"))
        x = norm(x + linear(mid, layer + "output.dense"), layer + "output.LayerNorm")
    return fn.normalize(x[:, 0], dim=-1)


def _clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text[:2048]).lower().split())


def _encode(engine, texts: tuple[str, ...]):
    torch, tokenizer, state = engine
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), 16):
            batch = tokenizer.encode_batch(list(texts[start:start + 16]))
            tokens = torch.tensor([item.ids for item in batch], dtype=torch.long)
            masks = torch.tensor([item.attention_mask for item in batch], dtype=torch.long)
            vectors.append(_cls(torch, state, tokens, masks))
        return torch.cat(vectors)


@lru_cache(maxsize=4)
def _corpus(folder: Path, choices: tuple[str, ...]):
    return _encode(_load(folder), choices)


def semantic_scores(query: str, choices: list[str]) -> list[float] | None:
    """Cosine similarities in the original choice order, or None for lexical fallback."""
    if not choices:
        return []
    query = _clean(query)
    if not query:
        return None
    try:
        with _LOCK:
            engine = _load(_MODEL_DIR)
            if engine is None:
                return None
            normalized = tuple(_clean(choice) for choice in choices)
            with engine[0].inference_mode():
                docs = _corpus(_MODEL_DIR, normalized)
                question = _encode(engine, (query,))[0]
                scores = (docs @ question).clamp(-1, 1).tolist()
                return [score if choice else -1.0 for choice, score in zip(normalized, scores)]
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, AttributeError, TypeError):
        return None
