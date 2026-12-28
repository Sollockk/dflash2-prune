"""Streaming wide-text training datasets (Prose, Chat, Code, Math, Multilingual)."""
from __future__ import annotations

import random
from typing import Any, Iterator

SEED_BASE = 1007000


def _format_ultrachat(ex: dict[str, Any]) -> str:
    parts: list[str] = []
    for m in ex.get("messages") or []:
        content = (m.get("content") or "").strip()
        if not content:
            continue
        tag = "User" if m.get("role") == "user" else "Assistant"
        parts.append(f"{tag}: {content}")
    return "\n\n".join(parts)


def stream_minipile_shuffled(
    tok: Any, split: str, seq_len: int = 513, shuffle_buf: int = 512, max_chunks_per_doc: int = 2
) -> Iterator[list[int]]:
    from datasets import load_dataset

    rng = random.Random(SEED_BASE + (7 if split == "train" else 13))
    while True:
        ds = load_dataset("JeanKaddour/minipile", split=split, streaming=True)
        pool: list[list[int]] = []
        for ex in ds:
            txt = ex.get("text", "")
            if len(txt) < 300:
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            for ci in range(min(max_chunks_per_doc, len(ids) // seq_len)):
                pool.append(ids[ci * seq_len : (ci + 1) * seq_len])
                if len(pool) >= shuffle_buf:
                    yield pool.pop(rng.randrange(len(pool)))
        rng.shuffle(pool)
        yield from pool


def stream_ultrachat_shuffled(
    tok: Any, split: str = "train_sft", seq_len: int = 513, shuffle_buf: int = 512, max_chunks_per_doc: int = 2
) -> Iterator[list[int]]:
    from datasets import load_dataset

    rng = random.Random(SEED_BASE + (29 if "train" in split else 37))
    while True:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=split, streaming=True)
        pool: list[list[int]] = []
        for ex in ds:
            txt = _format_ultrachat(ex)
            if len(txt) < 300:
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            for ci in range(min(max_chunks_per_doc, len(ids) // seq_len)):
                pool.append(ids[ci * seq_len : (ci + 1) * seq_len])
                if len(pool) >= shuffle_buf:
                    yield pool.pop(rng.randrange(len(pool)))
        rng.shuffle(pool)
        yield from pool


def stream_hf_text_source(
    tok: Any,
    dataset_name: str,
    split: str,
    formatter: Any,
    *,
    config_name: str | None = None,
    seq_len: int = 512,
    shuffle_buf: int = 256,
    seed: int = 2026,
) -> Iterator[list[int]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    while True:
        ds = (
            load_dataset(dataset_name, config_name, split=split, streaming=True)
            if config_name
            else load_dataset(dataset_name, split=split, streaming=True)
        )
        pool: list[list[int]] = []
        buf_ids: list[int] = []
        for ex in ds:
            txt = formatter(ex)
            if not txt or len(txt) < 80:
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if len(ids) >= seq_len:
                pool.append(ids[:seq_len])
            else:
                buf_ids.extend(ids)
                if tok.eos_token_id is not None:
                    buf_ids.append(int(tok.eos_token_id))
                if len(buf_ids) >= seq_len:
                    pool.append(buf_ids[:seq_len])
                    buf_ids = buf_ids[seq_len:]
            if len(pool) >= shuffle_buf:
                yield pool.pop(rng.randrange(len(pool)))
        rng.shuffle(pool)
        yield from pool


def stream_wide_5domain(tok: Any, seq_len: int = 512) -> Iterator[list[int]]:
    """Balanced 5-domain wide-text stream: Prose + Chat + Code + Math + Multilingual."""
    sources: list[tuple[str, Iterator[list[int]], list[int]]] = []

    mp = stream_minipile_shuffled(tok, "train", seq_len=seq_len)
    sources.append(("minipile", mp, [next(mp)]))

    try:
        uc = stream_ultrachat_shuffled(tok, "train_sft", seq_len=seq_len)
        sources.append(("ultrachat", uc, [next(uc)]))
    except Exception as exc:
        print(f"  [Data] UltraChat unavailable ({exc})")

    def _fmt_alpaca(ex: dict[str, Any]) -> str:
        ins = (ex.get("instruction") or ex.get("prompt") or "").strip()
        inp = (ex.get("input") or "").strip()
        out = (ex.get("output") or ex.get("completion") or "").strip()
        if not ins or not out:
            return ""
        return f"User: {ins}\n{inp}\n\nAssistant:\n{out}" if inp else f"User: {ins}\n\nAssistant:\n{out}"

    for ds_name in ("TokenBender/code_instructions_122k_alpaca_style", "iamtarun/python_code_instructions_18k_alpaca"):
        try:
            code_it = stream_hf_text_source(tok, ds_name, "train", _fmt_alpaca, seq_len=seq_len, seed=4091)
            sources.append((f"code:{ds_name}", code_it, [next(code_it)]))
            break
        except Exception as exc:
            print(f"  [Data] Code dataset {ds_name} unavailable ({exc})")

    def _fmt_math(ex: dict[str, Any]) -> str:
        q = (ex.get("query") or ex.get("question") or ex.get("problem") or "").strip()
        a = (ex.get("response") or ex.get("answer") or ex.get("solution") or "").strip()
        if not q or not a:
            return ""
        return f"User: {q}\n\nAssistant: {a}"

    for ds_name, cfg_name, sp in (("meta-math/MetaMathQA", None, "train"), ("openai/gsm8k", "main", "train")):
        try:
            math_it = stream_hf_text_source(tok, ds_name, sp, _fmt_math, config_name=cfg_name, seq_len=seq_len, seed=6143)
            sources.append((f"math:{ds_name}", math_it, [next(math_it)]))
            break
        except Exception as exc:
            print(f"  [Data] Math dataset {ds_name} unavailable ({exc})")

    def _fmt_multi(ex: dict[str, Any]) -> str:
        if "inputs" in ex and "targets" in ex:
            return f"User: {(ex.get('inputs') or '').strip()}\n\nAssistant: {(ex.get('targets') or '').strip()}"
        return (ex.get("text") or "").strip()

    for ds_name, sp in (("OpenAssistant/oasst2", "train"), ("CohereForAI/aya_dataset", "train")):
        try:
            ml_it = stream_hf_text_source(tok, ds_name, sp, _fmt_multi, seq_len=seq_len, seed=7919)
            sources.append((f"multilingual:{ds_name}", ml_it, [next(ml_it)]))
            break
        except Exception as exc:
            print(f"  [Data] Multilingual dataset {ds_name} unavailable ({exc})")

    print(f"  [Data] Wide 5-domain stream active ({len(sources)} sources): {[s[0] for s in sources]}")
    idx = 0
    while True:
        _, it, peek = sources[idx % len(sources)]
        idx += 1
        yield peek.pop() if peek else next(it)


def stream_mixed_50_50(tok: Any, seq_len: int = 513) -> Iterator[list[int]]:
    mp = stream_minipile_shuffled(tok, "train", seq_len=seq_len)
    try:
        uc = stream_ultrachat_shuffled(tok, "train_sft", seq_len=seq_len)
        first_uc = next(uc)
        yield first_uc
        use_mp = True
        while True:
            yield next(mp) if use_mp else next(uc)
            use_mp = not use_mp
    except Exception:
        yield from mp
