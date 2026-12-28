"""Curated multi-regime prompt battery for speculative drafter benchmarking.

Explicitly separates:
  - **Expected-win regimes** (in-distribution chat, prose, repetitive boilerplate)
  - **Known speculative drafter failure / degradation regimes** where drafters can
    collapse to near-zero acceptance and cause net wall-clock slowdowns (`< 1.0x`):
      * Dense code symbols & identifiers (`code_symbols`)
      * Symbolic math & multi-digit arithmetic (`math_symbolic`)
      * Non-English / Out-Of-Shortlist text (`multilingual_oos`)
      * High-entropy creative writing (`high_entropy_creative`)
      * Unpredictable hashes, UUIDs, CSV numbers (`random_unpredictable`)
      * Long-context prompts exceeding drafter's 128-token KV window (`long_context`)
      * Short-reply generations where warmup overhead dominates (`short_generation`)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BenchmarkCategory:
    name: str
    regime: str  # "expected_win" | "failure_mode"
    description: str
    failure_hypothesis: str
    prompts: tuple[str, ...]
    gen_len_override: int | None = None
    prompt_len_override: int | None = None


BUILTIN_CATEGORIES: tuple[BenchmarkCategory, ...] = (
    BenchmarkCategory(
        name="conversational_chat",
        regime="expected_win",
        description="In-distribution multi-turn assistant Q&A and explanations (UltraChat-style).",
        failure_hypothesis="None expected (in-distribution English assistant prose).",
        prompts=(
            "User: Explain how speculative decoding speeds up large language model inference without changing the output distribution.\n\nAssistant: Speculative decoding accelerates autoregressive generation by exploiting the memory-bandwidth bottleneck of large transformer models. During normal single-token decoding,",
            "User: What is the difference between L2 cache and HBM on a modern GPU, and why does it matter for small neural networks?\n\nAssistant: Modern GPUs have a steep memory hierarchy between on-chip SRAM/L2 cache and off-chip High Bandwidth Memory (HBM). Specifically,",
            "User: Can you give me a clear, step-by-step checklist for debugging a CUDA out-of-memory error in PyTorch?\n\nAssistant: Here is a practical checklist to isolate and resolve CUDA out-of-memory (OOM) errors in PyTorch:\n\n1. Check peak memory allocation",
            "User: Compare TCP and UDP for real-time multiplayer game networking, including when to use each.\n\nAssistant: In real-time multiplayer games, choosing between TCP and UDP comes down to latency versus reliability guarantees. TCP provides ordered, reliable delivery,",
            "User: Summarize the main causes of the 1973 oil crisis and its immediate economic effects.\n\nAssistant: The 1973 oil crisis was triggered in October 1973 when members of the Organization of Arab Petroleum Exporting Countries (OAPEC) proclaimed an oil embargo",
            "User: How does a hash table handle collisions, and what are the trade-offs between separate chaining and open addressing?\n\nAssistant: When two distinct keys hash to the same bucket index, a hash table must resolve the collision using one of two primary strategies:",
        ),
    ),
    BenchmarkCategory(
        name="encyclopedic_prose",
        regime="expected_win",
        description="In-distribution technical and encyclopedic English prose (MiniPile-style).",
        failure_hypothesis="None expected (in-distribution English prose).",
        prompts=(
            "The Monarch matrix factorization expresses a dense n-by-n linear transformation as a product of block-diagonal matrices interleaved with fixed permutation matrices. Because each block-diagonal factor can be computed using batched matrix multiplication,",
            "In thermodynamics, the Carnot cycle defines an upper bound on the efficiency of any classical heat engine operating between two thermal reservoirs at temperatures T_hot and T_cold. The cycle consists of four reversible processes:",
            "The discovery of hydrothermal vents along the Galapagos Rift in 1977 reshaped marine biology by demonstrating that complex ecosystems can thrive without sunlight. Instead of photosynthesis, primary producers around black smokers rely on chemosynthesis,",
            "Modern relational database engines rely on write-ahead logging (WAL) to guarantee atomicity and durability in the presence of power failures or crashes. Before any modified data page is flushed to disk, the corresponding log record",
            "During the late nineteenth century, the expansion of transcontinental rail networks dramatically lowered overland freight costs and standardized time zones across industrializing nations. Prior to standardized railway time,",
            "Rotary Position Embeddings (RoPE) encode relative token positions into transformer self-attention by rotating pairs of query and key dimensions by position-dependent angles. When taking the inner product between a query at position m and a key at position n,",
        ),
    ),
    BenchmarkCategory(
        name="repetitive_boilerplate",
        regime="expected_win",
        description="Highly predictable structured templates, getters/setters, and repetitive patterns (upper bound).",
        failure_hypothesis="Best-case regime: high acceptance expected unless drafter overfits or drifts.",
        prompts=(
            "Continue the exact pattern for items 5 through 20:\n- Item 1: status=OK, retry_count=0, latency_ms=10\n- Item 2: status=OK, retry_count=0, latency_ms=20\n- Item 3: status=OK, retry_count=0, latency_ms=30\n- Item 4: status=OK, retry_count=0, latency_ms=40\n- Item 5:",
            "Complete the Python dataclass methods following the exact same style:\n\nclass Point3D:\n    def get_x(self) -> float:\n        return self.x\n\n    def set_x(self, value: float) -> None:\n        self.x = value\n\n    def get_y(self) -> float:\n        return self.y\n\n    def set_y(self, value: float) -> None:\n",
            "Repeat the following compliance checklist for stages 4, 5, 6, and 7 using the exact same wording:\nStage 1: Verify checksum, log timestamp, flush buffer, mark complete.\nStage 2: Verify checksum, log timestamp, flush buffer, mark complete.\nStage 3: Verify checksum, log timestamp, flush buffer, mark complete.\nStage 4:",
            "Continue the JSON array with identical schema for id 4 through 12:\n[\n  {\"id\": 1, \"enabled\": true, \"role\": \"worker\", \"region\": \"eu-central-1\"},\n  {\"id\": 2, \"enabled\": true, \"role\": \"worker\", \"region\": \"eu-central-1\"},\n  {\"id\": 3, \"enabled\": true, \"role\": \"worker\", \"region\": \"eu-central-1\"},\n  {\"id\": 4,",
        ),
    ),
    BenchmarkCategory(
        name="code_symbols",
        regime="failure_mode",
        description="Dense systems code (C++/Rust/CUDA/SQL) with rare operators, macros, and custom identifiers.",
        failure_hypothesis="Custom identifier tokens and C++/Rust punctuation frequently fall outside an English-biased 16k shortlist, reducing acceptance.",
        prompts=(
            "// CUDA kernel for block-32 Q4_0 dot product using __shfl_down_sync warp reduction\n__global__ void dequant_q4_0_dot_f32(const block_q4_0* __restrict__ vx, const float* __restrict__ vy, float* __restrict__ out, int nb) {\n    const int tid = threadIdx.x;\n    const int bid = blockIdx.x;\n    float sumf = 0.0f;\n",
            "use std::collections::{BTreeMap, VecDeque};\nuse std::sync::{Arc, Mutex};\n\npub struct RingBuffer<T, const N: usize> {\n    buf: [Option<T>; N],\n    head: usize,\n    tail: usize,\n    len: usize,\n}\n\nimpl<T, const N: usize> RingBuffer<T, N> {\n    pub fn push_overwrite(&mut self, item: T) -> Option<T> {\n",
            "WITH recursive_deps AS (\n  SELECT e.pkg_id, e.dep_id, 1 AS depth, ARRAY[e.pkg_id, e.dep_id] AS path\n  FROM pkg_edges e\n  WHERE e.pkg_id = $1\n  UNION ALL\n  SELECT r.pkg_id, e.dep_id, r.depth + 1, r.path || e.dep_id\n  FROM recursive_deps r\n  JOIN pkg_edges e ON e.pkg_id = r.dep_id\n",
            "template <typename T, std::size_t Align = 64>\nclass alignas(Align) LockFreeSPSCQueue {\n    std::atomic<std::size_t> head_{0};\n    alignas(Align) std::atomic<std::size_t> tail_{0};\n    std::unique_ptr<T[]> ring_;\n    const std::size_t mask_;\npublic:\n    bool try_emplace(auto&&... args) noexcept(std::is_nothrow_constructible_v<T, decltype(args)...>) {\n",
            "def parse_gguf_kv_stream(buf: memoryview, off: int, n_kv: int) -> tuple[dict[str, object], int]:\n    out: dict[str, object] = {}\n    for _ in range(n_kv):\n        klen, = struct.unpack_from('<Q', buf, off); off += 8\n        key = bytes(buf[off:off+klen]).decode('utf-8'); off += klen\n        vtype, = struct.unpack_from('<I', buf, off); off += 4\n",
            "awk -F'\\t' 'BEGIN{OFS=\",\"} NR>1 && $4 ~ /^[0-9]+\\.[0-9]+$/ { sum[$2]+=$4; cnt[$2]++; if ($4>mx[$2]) mx[$2]=$4 } END { for (k in sum) printf \"%s,%.4f,%.4f\\n\", k, sum[k]/cnt[k], mx[k] }' metrics.tsv | sort -t, -k2 -nr | head -n 20\n# Rewrite the above pipeline in pure Python using csv.DictReader and heapq.nlargest:\nimport csv, heapq\n",
        ),
    ),
    BenchmarkCategory(
        name="math_symbolic",
        regime="failure_mode",
        description="Dense LaTeX derivations, exact arithmetic, and symbolic proofs.",
        failure_hypothesis="Intermediate digits and LaTeX macro tokens have high uncertainty and lower shortlist coverage, depressing multi-step acceptance.",
        prompts=(
            "Compute the exact product 84739 * 62917 step by step using partial products, showing every intermediate carry and digit sum:\n84739 * 7 =",
            "Evaluate the contour integral I = \\oint_{|z|=2} \\frac{e^{iz}}{(z^2 + 1)(z - 3)} \\, dz using Cauchy's residue theorem. First locate the poles inside |z| < 2:\n\\begin{align*}\n",
            "Prove that for any symmetric positive-definite matrix A \\in \\mathbb{R}^{n \\times n} with eigenvalues \\lambda_1 \\ge \\dots \\ge \\lambda_n > 0, the Kantorovich inequality states:\n(x^T A x)(x^T A^{-1} x) \\le \\frac{(\\lambda_1 + \\lambda_n)^2}{4 \\lambda_1 \\lambda_n} (x^T x)^2.\nProof:\n",
            "Solve the system of congruences using the Chinese Remainder Theorem and verify every modular remainder:\nx \\equiv 17 \\pmod{23}\nx \\equiv 9 \\pmod{31}\nx \\equiv 28 \\pmod{47}\nStep 1:",
            "Derive the exact fourth-order Taylor expansion of f(x) = \\ln(\\cos(x)) around x = 0 and compute f^{(4)}(0):\nf'(x) = -\\tan(x), \\quad f''(x) =",
            "Compute the prime factorization of 9,876,543,210 and then calculate Euler's totient function \\varphi(9876543210) showing each division step:\n9876543210 / 2 =",
        ),
    ),
    BenchmarkCategory(
        name="multilingual_oos",
        regime="failure_mode",
        description="Non-English text (Japanese, Chinese, Cyrillic, Arabic, Korean, German/French) — CRITICAL shortlist stress test.",
        failure_hypothesis="V_short=16,384 was built from English UltraChat+MiniPile; non-English tokens fall largely outside the shortlist, collapsing acceptance toward 0 and causing net slowdowns (< 1.0x).",
        prompts=(
            "ユーザー: 大規模言語モデルにおける投機的デコーディング（Speculative Decoding）の仕組みと、出力品質が変わらない理由を日本語で詳しく説明してください。\n\nアシスタント: 投機的デコーディングは、小さなドラフトモデルを使って複数のトークンを先読み生成し、",
            "用户：请用中文详细解释现代GPU中L2缓存与高带宽内存（HBM）之间的带宽差异，以及为什么小模型常驻L2缓存可以显著降低推理延迟。\n\n助手：在现代GPU架构中，高带宽内存（HBM）虽然容量较大，",
            "Пользователь: Объясни подробно на русском языке, как работает алгоритм спекулятивного декодирования в больших языковых моделях и в каких случаях он может замедлять генерацию.\n\nАссистент: Спекулятивное декодирование ускоряет генерацию текста за счёт",
            "المستخدم: اشرح باللغة العربية كيف تعمل خوارزمية فك التشفير التخميني في النماذج اللغوية الكبيرة ولماذا تحافظ على نفس جودة المخرجات.\n\nالمساعد: تعتمد خوارزمية فك التشفير التخميني على استخدام نموذج صغير وسريع",
            "사용자: 한국어로 트랜스포머 모델의 KV 캐시가 긴 문맥에서 메모리 병목을 일으키는 이유와 이를 완화하는 기법들을 설명해 주세요.\n\n어시스턴트: 트랜스포머 기반 대형 언어 모델에서 자기회귀 생성을 수행할 때,",
            "Benutzer: Erkläre auf Deutsch die Vor- und Nachteile von 1,58-Bit-Ternärgewichten (-1, 0, +1) gegenüber klassischer 4-Bit-Quantisierung (Q4_0) in neuronalen Netzen.\n\nAssistent: Ternäre Gewichte nach dem BitNet-Ansatz beschränken jedes Gewicht auf die Werte",
        ),
    ),
    BenchmarkCategory(
        name="high_entropy_creative",
        regime="failure_mode",
        description="Surreal poetry, novel metaphors, and unpredictable creative brainstorming.",
        failure_hypothesis="Target token distribution has high entropy (many plausible next words), lowering top-1 agreement and speculative acceptance even when shortlist coverage is high.",
        prompts=(
            "Write a strange, vivid surrealist poem about a clockmaker who repairs memories out of rusted submarine parts, avoiding all clichés:\n\nBeneath the salt-stained pendulum,",
            "Invent 10 completely original, bizarre fictional board game titles with 1-sentence descriptions involving weird physics:\n1.",
            "Write an experimental stream-of-consciousness monologue from the perspective of a stray satellite drifting past Jupiter's magnetosphere, using unexpected imagery:\n",
            "Coin 8 entirely new English portmanteau words for obscure modern emotions, giving each a phonetic pronunciation and a whimsical dictionary definition:\n1.",
            "Continue this absurd dream-logic short story with surprising twists in every sentence: The elevator doors opened onto a sunlit wheat field inside the 42nd floor of the tax office, where three pelicans in waistcoats were arguing over",
            "Write a haiku sequence about deep-sea bioluminescent fungi discovering jazz music on a sunken telegraph cable:\n\n1.\n",
        ),
    ),
    BenchmarkCategory(
        name="random_unpredictable",
        regime="failure_mode",
        description="High-entropy alphanumeric strings, UUIDs, hashes, and raw numeric tables (worst-case floor).",
        failure_hypothesis="Near-zero token predictability + frequent rare numeric/hex subwords: measures worst-case drafter overhead floor (expected < 1.0x wall speedup).",
        prompts=(
            "Generate 12 distinct random-looking UUIDv4 identifiers and 16-char hex salts in CSV format (uuid,salt,port,crc32):\n9f4c2a18-7b3e-4d91-a205-c81f6e3094b2,7a91f0c4e2b81d35,48291,0x8b4f12c9\n",
            "Continue this table of noisy raw telemetry readings from 8 independent sensors (timestamp_ms,s0,s1,s2,s3,s4,s5,s6,s7):\n1703635201417,-14.82,903.41,0.00472,-881.3,42.19,7.631,-0.914,512.08\n1703635201529,88.14,-217.05,0.88310,104.9,-9.77,3.118,0.442,-63.91\n",
            "Produce 10 arbitrary cryptographic-style test vectors with random base64-like payloads (key_id,nonce_b64,tag_hex):\nk_7xQ9,mV2pL8rT4nW1zK6j,e4a91b7c0d2f8e31\nk_3mB2,qR9wC5hY8fN0xP3v,91c07d4a6b5e28f3\n",
            "List 15 unrelated random single English nouns separated by pipes with no thematic connection between consecutive words:\nvelvet|carburetor|fjord|platypus|basalt|accordion|tangerine|astrolabe|",
        ),
    ),
    BenchmarkCategory(
        name="long_context",
        regime="failure_mode",
        description="Long-context retrieval/continuation (`prompt_len >= 1024`) exceeding the drafter's 128-token KV window.",
        failure_hypothesis="Target verify attention becomes heavier at long context while the drafter only caches the last 128 tokens, testing whether long-range grounding loss degrades acceptance.",
        prompt_len_override=1024,
        prompts=(
            (
                "System Architecture Specification — Distributed Storage Engine v4.2.\n"
                "Section 1: Overview. Every storage node manages immutable 64 MiB extents indexed by a B+ tree with CRC32C checksums.\n"
                + (
                    "Operational Log Entry: Node alpha-07 completed compaction epoch without checksum mismatch; "
                    "read latency p50=1.2ms, p99=6.4ms; replication factor=3 across racks A, B, and C; "
                    "write-ahead log segment rotated cleanly after reaching 256 MiB threshold.\n"
                )
                * 32
                + "\nQuestion: Based on the specification above, summarize the extent size, checksum algorithm, replication factor, and WAL rotation policy in one concise paragraph.\nAnswer:"
            ),
            (
                "Research Notes — Speculative Decoding and KV Cache Mechanics.\n"
                + (
                    "Note: In hybrid sliding-window transformers, local layers attend only to the most recent W tokens while global layers attend across the full sequence. "
                    "When verifying K+1 draft tokens in parallel, the KV cache must be cropped back to the exact accepted length before the next sweep.\n"
                )
                * 30
                + "\nSummary of key implementation invariants for exact lossless verification:\n1."
            ),
        ),
    ),
    BenchmarkCategory(
        name="short_generation",
        regime="failure_mode",
        description="Very short generations (`gen_len = 16`) where drafter prefill/warmup overhead can exceed decode savings.",
        failure_hypothesis="Short responses execute only a few decode sweeps, so per-prompt drafter warmup (`warm_n=64`) can cause net slowdown (< 1.0x).",
        gen_len_override=16,
        prompts=(
            "User: What is the capital of Norway? Reply in one short sentence.\n\nAssistant:",
            "User: Convert 100 degrees Celsius to Fahrenheit. Answer briefly.\n\nAssistant:",
            "User: What HTTP status code means 'Too Many Requests'?\n\nAssistant:",
            "User: Name the closest star to Earth besides the Sun.\n\nAssistant:",
            "User: What is the time complexity of binary search on a sorted array?\n\nAssistant:",
            "User: Which planet in the solar system has the largest number of confirmed moons?\n\nAssistant:",
        ),
    ),
)


def get_builtin_categories(selected: list[str] | None = None) -> list[BenchmarkCategory]:
    if not selected:
        return list(BUILTIN_CATEGORIES)
    by_name = {c.name: c for c in BUILTIN_CATEGORIES}
    missing = [s for s in selected if s not in by_name]
    if missing:
        raise ValueError(f"Unknown categories {missing}. Available: {sorted(by_name)}")
    return [by_name[s] for s in selected]


def load_hf_categories(tok: Any, n_prompts: int = 12, prompt_len: int = 128) -> list[tuple[BenchmarkCategory, list[list[int]]]]:
    """Optional live held-out HuggingFace datasets (`UltraChat-200k` test_sft + `MiniPile` validation)."""
    from dflash2_prune.data import stream_minipile_shuffled, stream_ultrachat_shuffled

    out: list[tuple[BenchmarkCategory, list[list[int]]]] = []
    mp_it = stream_minipile_shuffled(tok, "validation", seq_len=prompt_len + 1, shuffle_buf=64, max_chunks_per_doc=1)
    mp_prompts = [next(mp_it)[:prompt_len] for _ in range(n_prompts)]
    out.append((
        BenchmarkCategory(
            name="hf_minipile_val",
            regime="expected_win",
            description="Held-out HuggingFace JeanKaddour/minipile validation split.",
            failure_hypothesis="None expected (in-distribution held-out split).",
            prompts=(),
        ),
        mp_prompts,
    ))
    try:
        uc_it = stream_ultrachat_shuffled(tok, "test_sft", seq_len=prompt_len + 1, shuffle_buf=64, max_chunks_per_doc=1)
        uc_prompts = [next(uc_it)[:prompt_len] for _ in range(n_prompts)]
        out.append((
            BenchmarkCategory(
                name="hf_ultrachat_test",
                regime="expected_win",
                description="Held-out HuggingFace HuggingFaceH4/ultrachat_200k test_sft split.",
                failure_hypothesis="None expected (in-distribution held-out split).",
                prompts=(),
            ),
            uc_prompts,
        ))
    except Exception:
        pass
    return out


def load_wide_external_categories(
    tok: Any,
    n_prompts: int = 12,
    prompt_len: int = 192,
    gen_len: int = 128,
) -> list[tuple[BenchmarkCategory, list[list[int]]]]:
    """Wide-text generalization benchmark across 5 independent held-out HuggingFace test splits.

    Covers:
      1. `ext_humaneval` (`openai/openai_humaneval`, test) — unseen code completion
      2. `ext_gsm8k_test` (`openai/gsm8k`, main/test) — unseen math reasoning
      3. `ext_ultrachat_test` (`HuggingFaceH4/ultrachat_200k`, test_sft) — held-out multi-turn chat
      4. `ext_minipile_test` (`JeanKaddour/minipile`, test) — wide web/arXiv/book prose
      5. `ext_oasst2_multilingual` (`OpenAssistant/oasst2`, validation, non-English) — wide multilingual
    """
    from datasets import load_dataset
    from dflash2_prune.data import stream_minipile_shuffled, stream_ultrachat_shuffled

    out: list[tuple[BenchmarkCategory, list[list[int]]]] = []

    # 1. HumanEval (code)
    try:
        he_prompts: list[list[int]] = []
        for ex in load_dataset("openai/openai_humaneval", split="test", streaming=True):
            txt = (ex.get("prompt") or "").strip()
            if not txt:
                continue
            ids = tok.encode(txt, add_special_tokens=False)[:prompt_len]
            if len(ids) >= 16:
                he_prompts.append(ids)
            if len(he_prompts) >= n_prompts:
                break
        if he_prompts:
            out.append((
                BenchmarkCategory(
                    name="ext_humaneval_code",
                    regime="failure_mode",
                    description="Held-out OpenAI HumanEval Python programming test prompts.",
                    failure_hypothesis="Code syntax & identifier symbols test true generalization beyond chat prose.",
                    gen_len_override=gen_len,
                    prompts=(),
                ),
                he_prompts,
            ))
    except Exception as exc:
        print(f"  [wide-eval] HumanEval unavailable ({exc})")

    # 2. GSM8K test (math reasoning)
    try:
        gsm_prompts: list[list[int]] = []
        for ex in load_dataset("openai/gsm8k", "main", split="test", streaming=True):
            q = (ex.get("question") or "").strip()
            if not q:
                continue
            txt = f"User: Solve step by step:\n{q}\n\nAssistant: Let's solve this step by step."
            ids = tok.encode(txt, add_special_tokens=False)[:prompt_len]
            if len(ids) >= 16:
                gsm_prompts.append(ids)
            if len(gsm_prompts) >= n_prompts:
                break
        if gsm_prompts:
            out.append((
                BenchmarkCategory(
                    name="ext_gsm8k_math",
                    regime="failure_mode",
                    description="Held-out GSM8K test split math word problems.",
                    failure_hypothesis="Multi-step arithmetic & symbolic derivations test reasoning generalization.",
                    gen_len_override=gen_len,
                    prompts=(),
                ),
                gsm_prompts,
            ))
    except Exception as exc:
        print(f"  [wide-eval] GSM8K test unavailable ({exc})")

    # 3. UltraChat test_sft (multi-turn chat)
    try:
        uc_it = stream_ultrachat_shuffled(tok, "test_sft", seq_len=prompt_len + 1, shuffle_buf=64, max_chunks_per_doc=1)
        uc_prompts = [next(uc_it)[:prompt_len] for _ in range(n_prompts)]
        out.append((
            BenchmarkCategory(
                name="ext_ultrachat_test",
                regime="expected_win",
                description="Held-out UltraChat-200k test_sft conversations.",
                failure_hypothesis="Held-out conversational generalization.",
                gen_len_override=gen_len,
                prompts=(),
            ),
            uc_prompts,
        ))
    except Exception as exc:
        print(f"  [wide-eval] UltraChat test unavailable ({exc})")

    # 4. MiniPile test (wide prose/arXiv/books/web)
    try:
        mp_it = stream_minipile_shuffled(tok, "test", seq_len=prompt_len + 1, shuffle_buf=64, max_chunks_per_doc=1)
        mp_prompts = [next(mp_it)[:prompt_len] for _ in range(n_prompts)]
        out.append((
            BenchmarkCategory(
                name="ext_minipile_test",
                regime="expected_win",
                description="Held-out MiniPile test split (wide books, arXiv, Wikipedia, web).",
                failure_hypothesis="Broad domain prose generalization.",
                gen_len_override=gen_len,
                prompts=(),
            ),
            mp_prompts,
        ))
    except Exception as exc:
        print(f"  [wide-eval] MiniPile test unavailable ({exc})")

    # 5. OASST2 validation non-English (wide multilingual)
    try:
        ml_prompts: list[list[int]] = []
        seen_langs: set[str] = set()
        for ex in load_dataset("OpenAssistant/oasst2", split="validation", streaming=True):
            lang = (ex.get("lang") or "en").lower()
            if lang == "en" or ex.get("role") != "prompter":
                continue
            txt = (ex.get("text") or "").strip()
            if len(txt) < 30:
                continue
            ids = tok.encode(f"User: {txt}\n\nAssistant:", add_special_tokens=False)[:prompt_len]
            if len(ids) >= 12:
                ml_prompts.append(ids)
                seen_langs.add(lang)
            if len(ml_prompts) >= n_prompts:
                break
        if ml_prompts:
            out.append((
                BenchmarkCategory(
                    name="ext_oasst2_multilingual",
                    regime="failure_mode",
                    description=f"Held-out OASST2 validation non-English prompts ({len(seen_langs)} languages).",
                    failure_hypothesis="Tests non-English wide-text retention across full 202k vocab.",
                    gen_len_override=gen_len,
                    prompts=(),
                ),
                ml_prompts,
            ))
    except Exception as exc:
        print(f"  [wide-eval] OASST2 multilingual validation unavailable ({exc})")

    return out
