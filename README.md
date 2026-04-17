# Byte-Level Distillation (BLD)

Mathematically faithful PyTorch reference implementation of
**["Cross-Tokenizer LLM Distillation through a Byte-Level Interface"](https://arxiv.org/abs/2604.07466)**.

Two LLMs with **different tokenizers** are aligned through a shared
UTF-8 byte channel: the teacher's per-token distribution is
marginalized to a per-byte conditional, and the student learns to match
it via a small byte head that sits on top of its hidden state.

## Paper → code mapping

| Paper element | Location in code |
|---|---|
| Eq. 3 — P_T(b_i ❘ b_<i) greedy-coverage approximation | `bld.py::TeacherByteMarginalizer.marginal_given_prefix` |
| Prefix → (token, next-byte) index | `bld.py::TeacherByteMarginalizer._by_prefix` |
| 10 parallel non-autoregressive byte heads (§3.2) | `bld.py::ByteDecoderHead` |
| Byte vocab = 256 + 4 special slots = 260 | `bld.py::BYTE_VOCAB_SIZE` |
| Max bytes per token = 10 | `bld.py::MAX_BYTES_PER_TOKEN` |
| Eq. 5 — L = CE_token + λ_b·CE_byte + λ_KL·KL_byte | `bld.py::bld_total_loss` |
| λ_b = 1.0, λ_KL = 0.1 (Table 4) | `bld.py::DEFAULT_LAMBDA_B`, `DEFAULT_LAMBDA_KL` |
| Per-example teacher-token walk + student-byte alignment | `train_bld.py::build_bld_targets_for_example` |

The greedy-coverage evaluation for Eq. 3 is:

```
P_T(next byte = B | h(s), prefix) =
      Σ_{v : bytes(v) starts with prefix++B}  P_T(v | h(s))
    / Σ_{v : bytes(v) starts with prefix}     P_T(v | h(s))
```

where `h(s)` is the teacher-token history committed up to the byte just
before the in-progress one, and `prefix` is the intra-token byte prefix
already emitted. At `prefix = b""` this recovers the first-byte marginal.

## Run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch
./.venv/bin/python train_bld.py
```

Runs on CPU in under a minute.

## Verified result

Teacher and student use *different* tokenizers (shared UTF-8 base +
distinct multi-byte BPE extensions). Student is trained **only** via
byte-level distillation — no hard labels, no shared-vocab assumption.

| | first 10 steps | last 10 steps |
|---|---|---|
| total L | 8.75 | 0.04 |
| KL_byte | 3.68 | 0.08 |

The demo asserts that both the total loss and the KL_byte term fall
monotonically.

## Public API

```python
from bld import (
    BYTE_VOCAB_SIZE, MAX_BYTES_PER_TOKEN, BYTE_PAD,
    ByteDecoderHead,                   # 10 parallel linear projections
    TeacherByteMarginalizer,           # Eq. 3 (greedy-coverage)
    bld_total_loss,                    # Eq. 5 CE_token + λ_b CE_byte + λ_KL KL_byte
    BLDLosses,
)
```

## Plugging in real HuggingFace models

- Teacher: any `AutoModelForCausalLM` — use its softmaxed token
  distribution at the history positions as
  `token_probs_at_history` input to the marginalizer.
- Student: any `AutoModelForCausalLM` — attach `ByteDecoderHead` on top
  of its last hidden state.
- Teacher vocabulary: feed `TeacherByteMarginalizer` a `list[bytes]`
  (the byte form of every token in `tokenizer.get_vocab()`).
- Student tokenizer: independent — only its UTF-8 byte decomposition is
  used to build per-token byte targets.

## Citation

```
@article{bld2026,
  title   = {Cross-Tokenizer LLM Distillation through a Byte-Level Interface},
  journal = {arXiv preprint arXiv:2604.07466},
  year    = {2026}
}
```

## License

MIT.
