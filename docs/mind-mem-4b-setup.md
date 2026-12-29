# Setting up the mind-mem-4b model

> **Tool-surface drift as of 5.0.1 — read this before trusting the model on
> surfaces.** The shipped v4 weights were trained against an 83-tool surface.
> The live server now exposes **107**, so the model does not know the newest
> tools at all.
>
> **Correction (2026-09-01): this note said 96 and the published model card on
> the hub said 84.** Both were wrong. 83 is measured — `count_mcp_tools.py`'s
> AST rule, the same rule that counts the live surface, applied to
> `git show v4.1.1:src/mind_mem/mcp/`. The 84 was that revision's
> *registration* total, which counts `recall` twice because at that revision
> it was registered in both `public.py` and `recall.py` and exposed once.
> `scripts/check_docs_alignment.py` recomputes it from the trained revision on
> every CI run.
>
> The module drift has moved TWICE and the current state is not the obvious
> one. 5.0.0 deleted 47 modules as unreachable; this note then warned that the
> model would describe surfaces that no longer existed — `v4.health`, `v4.pq`,
> `KernelKind`, `FallbackPolicy` and friends. **5.0.1 restored all 47 and wired
> them**, so those names are real again and the model's descriptions of them
> are roughly right once more. What the model still cannot know is the wiring:
> which surface each module now hangs off, that most sit behind default-OFF v4
> flags, and that six modules are deliberately unwired with a recorded trigger.
>
> The number below is left at the trained-on 83 deliberately: it is a fact
> about the WEIGHTS, not about the server, and editing it to the live count of
> 107 would state something untrue about the model you are running. The
> corpus is regenerated and the model retrained as a separate, sequenced
> piece of work — and the corpus that
> generated these weights described the pre-5.0.0 tree, so it needs
> regenerating against 5.0.1 rather than against either earlier state. Until
> then treat model answers about module names as advisory and check them
> against `mm doctor` or the live tool list.

`star-ga/mind-mem-4b` is the **fully trained** mind-mem:4b model —
all ~4.2B parameters trained on the MIND-Mem domain (not a LoRA
adapter). The current revision (v4 weights, shipped alongside the
**v4.0.0** library release on 2026-05-11) knows v4.0.0's 83 MCP tools (incl.
`compile_truth_walkthrough`, `recall_with_persona`, `pipeline_status`,
`reindex_dirty`, `validate_block`, `block_lineage`, `add_block_edge`,
MIC/MAP serialization, governance hooks), block schemas including the
v3.9 `TransformHash` field and v3.12 `block_staleness` table,
governance workflows, the v3.11 typed lineage edges
(cites/implements/refines/contradicts/cooccurrence), the v3.12 strict
quality gate + lineage→staleness BFS propagator, and all the new v4
surfaces (cognitive kernel + `KernelKind`, tier memory + CAS, surprise
retrieval + `FallbackPolicy`, block kinds, schema validators,
`EvictionPlan`/`debug_plan`, circuit breaker, backpressure, health
probes, observability primitives, and the 38 v4 feature flags the trained
revision declared).

Eval score for the weights `main` currently points at (`v4.1.1`):
**133/133 = 100%** on the un-softened harness — every
`train/eval_harness.py` category plus the held-out paraphrase set
(`train/eval_holdout.py`). The 109/109 this guide used to quote was the
`v4.0.0-base` archive, two revisions back. The per-category breakdown lives
in the HF model card, where each row is checked against the harness, along
with the documented known limitations.

You don't *need* this model to use MIND-Mem — every client integrates
through the MCP server and works with any LLM. The model is there
when you want **fast, local, mind-mem-aware inference** for queries,
recall composition, or captured-fact compression.

## TL;DR

```bash
# 1. Install mind-mem itself (Python package + CLI)
pip install --upgrade "mind-mem[all]"

# 2. Initialise a workspace
mind-mem-init ~/.openclaw/workspace
export MIND_MEM_WORKSPACE=~/.openclaw/workspace

# 3. Auto-configure every AI client on this machine
mm install-all

# 4. Pull the model (~8.4 GB, full-FT bf16)
hf download star-ga/mind-mem-4b --local-dir ~/mm-models/mind-mem-4b

# 5. Sanity check — it should talk
python3 -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained('~/mm-models/mind-mem-4b')
m = AutoModelForCausalLM.from_pretrained(
    '~/mm-models/mind-mem-4b',
    dtype='bfloat16',
    device_map='auto',
)
msg = [
    {'role': 'system', 'content': 'You are mind-mem-4b.'},
    {'role': 'user',   'content': 'Which MCP tool verifies the audit chain?'},
]
ids = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors='pt').to(m.device)
print(tok.decode(m.generate(ids, max_new_tokens=128)[0][ids.shape[1]:], skip_special_tokens=True))
"
```

If that last command prints something about `verify_chain`, you're done.

## Hardware requirements

| Precision | Disk | VRAM (load) | Speed (RTX 3080) |
|---|---|---|---|
| bf16 (default) | 8.4 GB | ~8.5 GB | ~40 tok/s |
| fp16 | 8.4 GB | ~8.5 GB | ~40 tok/s |
| int8 (bnb) | 8.4 GB (disk) | ~5 GB | ~60 tok/s |
| int4 (bnb NF4) | 8.4 GB (disk) | ~3 GB | ~80 tok/s |
| EXL2 4.0 bpw | ~2.8 GB | ~3.5 GB | **~180 tok/s** |
| EXL2 6.0 bpw | ~3.6 GB | ~4.5 GB | ~150 tok/s |

**Sweet spot for a consumer NVIDIA card: EXL2 4.0 bpw via exllamav2.**
CPU-only inference works (llama.cpp after GGUF conversion) but is
~5-10 tok/s — usable for batch jobs, painful for interactive.

## Option 1 — Transformers (simplest, slowest)

Fine for one-off recall composition. Handles any backend (CPU, MPS,
CUDA, ROCm). No quantization needed on a 10 GB+ NVIDIA card.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

MODEL = "star-ga/mind-mem-4b"  # or a local path

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa",  # falls back to eager if sdpa unavailable
)
model.eval()

def chat(user: str, system: str = "You are mind-mem-4b.") -> str:
    msgs = [{"role": "system", "content": system},
            {"role": "user",   "content": user}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=256, do_sample=False)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

print(chat("Show me a DREF block template."))
```

For 4-bit load on a tight card, add `bitsandbytes` and switch the
loader:

```python
from transformers import BitsAndBytesConfig

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=bnb, device_map="auto"
)
```

## Option 2 — exllamav2 (fastest on NVIDIA)

STARGA's default for local inference. 5× faster than transformers
bf16 on the same card.

### Convert the model to EXL2

One-time step (takes ~10 min on an RTX 3080):

```bash
# Clone exllamav2 if you haven't already
git clone https://github.com/turboderp/exllamav2 ~/src/exllamav2

# Download calibration data (wikitext by default)
# Quantize to 4.0 bpw — the sweet spot for 4B models.
python ~/src/exllamav2/convert.py \
    -i ~/mm-models/mind-mem-4b \
    -o ~/mm-models/mind-mem-4b-exl2-4bpw \
    -cf ~/mm-models/mind-mem-4b-exl2-4bpw \
    -b 4.0
```

For quality-sensitive workloads bump to `-b 6.0` (adds ~1 GB, gains
~0.5 bpw effective precision).

### Inference via exllamav2

```python
from exllamav2 import ExLlamaV2, ExLlamaV2Cache_Q4, ExLlamaV2Config, ExLlamaV2Tokenizer
from exllamav2.generator import ExLlamaV2DynamicGenerator, ExLlamaV2Sampler

config = ExLlamaV2Config("~/mm-models/mind-mem-4b-exl2-4bpw")
model = ExLlamaV2(config)
tok = ExLlamaV2Tokenizer(config)
cache = ExLlamaV2Cache_Q4(model, lazy=True)
model.load_autosplit(cache, progress=True)

gen = ExLlamaV2DynamicGenerator(model=model, cache=cache, tokenizer=tok)
settings = ExLlamaV2Sampler.Settings.greedy()

prompt = (
    "<|im_start|>system\nYou are mind-mem-4b.<|im_end|>\n"
    "<|im_start|>user\nWhich tool verifies the audit chain?<|im_end|>\n"
    "<|im_start|>assistant\n"
)
print(gen.generate(prompt=prompt, max_new_tokens=256, gen_settings=settings))
```

Wrap this in a long-running process and you get ~180 tok/s end-to-end
on a 3080.

## Option 3 — vLLM (best for serving multiple concurrent users)

```bash
pip install vllm
python -m vllm.entrypoints.openai.api_server \
    --model star-ga/mind-mem-4b \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.9
```

Exposes an OpenAI-compatible endpoint on `localhost:8000`. Point any
HTTP client (including the MIND-Mem MCP server via an optional
adapter) at it.

## Option 4 — GGUF + llama.cpp (CPU-friendly)

```bash
# Install llama.cpp tools
brew install llama.cpp  # or: apt install llama.cpp, or build from source

# Convert + quantize
cd ~/src/llama.cpp
python convert_hf_to_gguf.py ~/mm-models/mind-mem-4b \
    --outfile ~/mm-models/mind-mem-4b-f16.gguf \
    --outtype f16

./build/bin/llama-quantize \
    ~/mm-models/mind-mem-4b-f16.gguf \
    ~/mm-models/mind-mem-4b-Q4_K_M.gguf \
    Q4_K_M

# Interactive shell
./build/bin/llama-cli -m ~/mm-models/mind-mem-4b-Q4_K_M.gguf \
    -sys "You are mind-mem-4b." \
    -p "Show me a CODE block template."
```

## Option 5 — Ollama (one-command local service)

MIND-Mem has no model on the Ollama registry. `mm install-model` takes the published file from Hugging Face, checks its size and
SHA-256, and makes the local model `mind-mem:4b`:

```bash
mm install-model
ollama run mind-mem:4b "What MCP tool lists contradictions?"
```

The same by hand:

```bash
mkdir -p ~/mm-models && cd ~/mm-models
curl -L -O https://huggingface.co/star-ga/mind-mem-4b/resolve/main/mind-mem-4b-Q4_K_M.gguf
echo "952398875eeb613819eb6769fda0e368d71e985c3a8ff5f16ac79c512a5fb481  mind-mem-4b-Q4_K_M.gguf" | sha256sum -c   # macOS: shasum -a 256 -c
cat > mind-mem-4b.Modelfile << 'EOF'
FROM ./mind-mem-4b-Q4_K_M.gguf
SYSTEM "You are mind-mem-4b."
PARAMETER num_ctx 4096
PARAMETER temperature 0.2
EOF
ollama create mind-mem:4b -f mind-mem-4b.Modelfile
```

## Wiring the model into MIND-Mem's workflows

The model is genuinely useful when it sits next to the MIND-Mem MCP
server and handles the LLM-side operations (recall composition,
capture enrichment, contradiction classification).

Typical stack:

```
┌──────────────┐       ┌─────────────────┐       ┌──────────────────────┐
│  Claude Code │──────▶│ mind-mem MCP    │──────▶│ SQLite + FTS + vec   │
│ (or any CLI) │       │  (107 tools)     │       │   OR                 │
└──────────────┘       └────────┬────────┘       │ Postgres + pgvector  │
                                │                │   + HNSW + GIN       │
                                ▼                └──────────────────────┘
                       ┌─────────────────┐
                       │  mind-mem-4b    │   <- this model
                       │ via transformers│
                       │   / exllamav2   │
                       └─────────────────┘
```

Hook it in via `extraction.backend` in the workspace's `mind-mem.json`
(see [extraction](configuration/extraction-and-ingest.md)). The default is
`"auto"`, which tries ollama at `localhost:11434` first. There is no exllamav2
backend: serve such a model behind an OpenAI-compatible endpoint, name the
endpoint in `MIND_MEM_LLM_BASE_URL`, and set:

```json
{
  "extraction": {
    "enabled": true,
    "backend": "openai-compatible",
    "model": "star-ga/mind-mem-4b"
  }
}
```

## Checklist

- [ ] `pip install --upgrade "mind-mem[all]"` (Python 3.11+)
- [ ] `mind-mem-init <workspace>`
- [ ] `mm install-all` to wire every local AI client
- [ ] `hf download star-ga/mind-mem-4b --local-dir <path>`
- [ ] Pick a runtime (transformers / exllamav2 / vLLM / llama.cpp / Ollama)
- [ ] Point MIND-Mem's `extraction.backend` at the runtime if you want the
  model to handle MIND-Mem's internal LLM tasks
- [ ] Add the Memory Protocol block to your CLI's CLAUDE.md / AGENTS.md
  / .cursorrules (the `mm install` commands do this automatically)

## Known limitations

- **Imperative phrasing** still occasionally triggers role-play
  instead of clean tool recall ("roll back the apply" vs "which tool
  rolls back an apply?"). Phrase questions as queries until v3.1
  lands a bigger corpus.
- **Out-of-domain open-chat** — the model is specialised for the
  MIND-Mem domain. Use a general-purpose chat model for anything
  non-memory.
- **Context length** — tested at 4K; pushing to 8K+ may degrade
  structured output quality.
