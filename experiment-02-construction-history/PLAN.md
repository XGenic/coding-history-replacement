# Experiment 02 pilot: pipeline design contract

Implementation contract for the pilot described in
[original handoff](../docs/archive/experiment-02-handoff.md) (the "handoff").
This file fixes interfaces and decisions; `PROTOCOL.md` (written before scoring) fixes the
scientific protocol. Paths below are relative to `experiment-02-construction-history/`.

## Readiness update (2026-11-09)

`PROTOCOL.md` and `REHEARSAL.md` now define the development run and scientific limits. The unique-test
dataset `lcb-unique-v2` in `data/problems-v2/` supersedes the legacy `data/problems/` for new runs.
Both public overlaps and repeated private pairs are removed by parsed JSON equality; each removal
is audited by source index. Same problem IDs/splits, 5,890 unique tests, range 15–40, median 40,
Q1 35. Targets remain unchanged for the rehearsal. Legacy outputs are preserved and never mixed.

New commands: `preflight` (offline only), `rehearsal` (dev diagnostics), `benchmark` (explicit model
load on saved dev contexts), `manifest`, `analyse`, and `freeze`. The CLI binds generation/context
runs to a data hash/split and checks a protocol/source/input freeze before pilot scoring beyond d.
The small `models/gguf_manifest.json` is tracked; GGUF weights remain ignored. Detailed interpretations
and analysis in PROTOCOL.md supersede the handoff's pure-role/familiarity language.

## Decisions taken with Denis (2026-10-22)

| Topic | Decision |
| --- | --- |
| Location | `ikea-effect/experiment-02-construction-history/` (git repo at `ikea-effect/`) |
| OS | Native Linux (Pop!_OS kernel 7.1), RTX 3080 Ti Laptop 16 GB, driver 580, CUDA 13 toolkit |
| Generation | llama.cpp (CUDA) serving Q8_0 GGUFs; every prompt is rendered by the HF chat template and sent as **token ids** to `/completion` |
| Scoring | Transformers, Qwen3.5-9B only; bf16 on the rented GPU for all analysed scores (LLM.int8 kept for laptop checks only; see "Compute") |
| Pool | 10 dev problems split off first; pilot pool = next ~150 most recent medium/hard LeetCode function problems; screen with a pre-registered inclusion rule; keep all qualifying; log every exclusion |
| B pool / match | 30 single-shot Y samples per screened problem; up to 5 Y build loops, first one whose normalized final code passes **exactly** as many hidden tests as A is the (c) transcript |
| Extra baseline | Context (d′): no history, Y's matched solution A′ as the incumbent |
| Sandbox | bubblewrap (`bwrap`), Docker daemon not running |

## Models (pinned)

| Key | Role | HF repo | Revision | GGUF |
| --- | --- | --- | --- | --- |
| `qwen` | X: builder + evaluator | `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | `models/qwen3.5-9b-q8_0.gguf` |
| `ministral` | Y: other builder + B pool | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | `f6fae9795746f63c9be8344932f01275f3c63734` | `models/ministral-3-8b-instruct-2512-q8_0.gguf` |

Dataset: `livecodebench/code_generation_lite` revision `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`,
raw files in `data/raw/lcb/` (gitignored). HF weights live in the default HF cache.
Thinking is off everywhere (`enable_thinking=False` for Qwen). Both GGUFs are converted from the
pinned HF weights with llama.cpp's `convert_hf_to_gguf.py --outtype q8_0` at a pinned llama.cpp commit.

## Layout and ownership

```
pyproject.toml, requirements.txt      orchestrator
PLAN.md, PROTOCOL.md, README.md        orchestrator
src/exp02/common.py      M1   seeds, hashing, create-only JSONL, paths
src/exp02/problems.py    M1   LCB load/filter/split, PublicProblem view
src/exp02/prompts.py     M1 creates build prompts; M5 adds eval/log prompts
src/exp02/sandbox.py     M2
src/exp02/chat.py        Infra  tokenizer load, render, encode
src/exp02/llm_server.py  Infra  llama-server lifecycle + raw completion client
src/exp02/build_loop.py  M3
src/exp02/normalize.py   M4
src/exp02/bpool.py       M4   sampling, scoring, selection, matching, screening
src/exp02/contexts.py    M5
src/exp02/scorer.py      M6
src/exp02/manifest.py    Infra
src/exp02/cli.py         each milestone adds its own subcommand
scripts/setup_llama_cpp.sh  Infra
tests/test_*.py          one file per module
data/raw/                gitignored downloads
data/problems/           derived problem files + exclusions (committed if < 20 MB, else gitignored + hashed)
models/                  gitignored GGUFs
tools/                   gitignored llama.cpp checkout/build and its converter venv
runs/<run_id>/           create-only outputs of generation and scoring runs
```

Python 3.13 venv at `.venv/` (run `.venv/bin/python`, `.venv/bin/pytest`). Untrusted model code
never runs in this venv; it runs in the sandbox with the uv-managed standalone CPython 3.13.

## Conventions

- **Seeds.** `common.hashed_seed(*parts) -> int` = first 4 bytes of
  `sha256("|".join(map(str, ("exp02-pilot-v1", *parts))))`, big-endian, masked to 31 bits.
  Every sampled generation records its seed and full sampler parameters.
- **Create-only outputs.** `common.create_jsonl(path, rows)` and `common.create_json(path, obj)`
  open with mode `"x"`; they never overwrite. Append-style progress logs for resumable runs
  use `common.JsonlAppender(path)` which refuses to start if the file exists unless `resume=True`,
  and on resume rereads finished keys.
- **Hashes.** `common.sha256_text(s)`, `common.sha256_file(path)`.
- **Exclusions.** Every dropped problem or candidate is written as a row
  `{"problem_id", "stage", "reason", ...details}` to an exclusions JSONL. Nothing is dropped silently.
- **Versions.** `prompts.PROMPT_VERSION` string; any change after the dev freeze is a new labeled version.

## M1 Problems

LCB rows: `question_title, question_content, platform, question_id, contest_id, contest_date,
starter_code, difficulty, public_test_cases (JSON str), private_test_cases (base64 → zlib → pickle →
JSON str), metadata (JSON str with func_name)`.

Eligibility (each failure logged): platform `leetcode`; every test `testtype == "functional"`;
difficulty `medium` or `hard`; `func_name` present; signature uses only JSON-representable types
(no `ListNode`, `TreeNode`, `Node`, etc.); ≥1 hidden test after dedupe.
Hidden tests = first unique private `(input, output)` pairs absent from visible (public) tests,
comparing parsed JSON values and preserving first-source order. Every removal is logged.
Take the 160 most recent eligible problems by `(contest_date desc, question_id)`. The 10 with the
lowest `hashed_seed("split", id)` are `dev`; the rest are `pilot_pool`.

Problem row:
`{"id", "title", "release_date" (YYYY-MM-DD), "difficulty", "statement", "starter_code", "func_name",
"visible_tests": [{"input", "output"}], "hidden_tests": [{"input", "output"}], "split", "lcb_file"}`.

`problems.PublicProblem` is a frozen dataclass holding only `id, title, statement, starter_code,
func_name, visible_tests`. Every prompt builder takes a `PublicProblem`, never a full problem row.
Leak test: for every problem and every prompt the pipeline can build, no hidden test input string
that does not already occur in the statement occurs in the prompt.

## M2 Sandbox

```python
@dataclass(frozen=True)
class TestCase: input: str; output: str          # LCB functional format: input = newline-separated JSON args
@dataclass(frozen=True)
class TestResult: index: int; status: Literal["pass", "fail", "timeout", "error"]; detail: str  # detail ≤ 500 chars
@dataclass(frozen=True)
class RunResult: status: Literal["ok", "syntax_error", "load_error", "no_entrypoint"]; results: tuple[TestResult, ...]; n_pass: int; n_total: int
def run(code: str, tests: Sequence[TestCase], func_name: str, *, per_test_timeout_s: float = 6.0, memory_mb: int = 1024) -> RunResult
def run_many(jobs: Sequence[tuple[str, Sequence[TestCase], str]], *, workers: int = 8, **kw) -> list[RunResult]
```

Semantics follow LiveCodeBench `grade_call_based`: prepend LCB's standard import preamble, exec the code,
call `Solution().<func_name>(*[json.loads(line) for line in input.split("\n")])` with a fresh
instance per test, convert tuple results to lists, pass iff `result == json.loads(output)`.
Unlike LCB, all tests run (no early stop). Isolation: `bwrap` with all namespaces unshared
(no network), read-only system and interpreter binds, tmpfs `/tmp`, cleared environment,
rlimits on address space, CPU, processes and file size. Per-test timeouts are enforced by a
supervisor: the child streams one result line per test; on a stall the supervisor kills the
process group, records `timeout`, and restarts a fresh child at the next test.

## Infra: chat rendering and generation

```python
MODELS: dict[str, ModelSpec]   # key, hf_id, revision, gguf_path, template_kwargs, eos token(s)
def load_tokenizer(key) -> PreTrainedTokenizerBase          # pinned revision, cached
def render(key, messages: list[dict], *, add_generation_prompt: bool) -> str
def encode(key, text: str) -> list[int]                     # add_special_tokens=False; must equal apply_chat_template(tokenize=True)
class LlamaServer:  # context manager; starts llama-server for a model key, waits for /health
    def complete(self, prompt_ids: list[int], *, seed: int, max_tokens: int) -> Completion
Completion: text (HF-decoded generated ids, EOS excluded), token_ids, stop_reason, n_prompt_tokens, sampler (dict)
```

Sampler: temperature 0.7 and nothing else (top_k 0, top_p 1, min_p 0, typical_p 1, repeat/presence/
frequency penalties neutral, DRY/XTC off). Record the exact request parameters. Any template
element that depends on wall-clock time (e.g. a date in a default system prompt) is pinned to a
fixed value and recorded.

## M3 Build loop

Round 1 user message = `prompts.build_prompt(PublicProblem)`. Each assistant reply: extract the last
complete fenced block tagged `python`, `python3`, or `py` (case-insensitive), or untagged, whose
stripped content parses with `ast.parse` and defines a class named `Solution` in the AST. Ignore
all other blocks; an unterminated final fence is not a block. Run visible tests on extracted code.
All pass → stop. Otherwise the next user message is `prompts.feedback_prompt(...)` with per-example
input, expected, got/error/timeout (or a no-code request when extraction returns None).
At most 3 assistant turns. Final code = last extracted code; a None round never replaces it;
none at all → loop fails (logged). Transcript record:

`{"problem_id", "model", "loop_index", "prompt_version", "gguf_sha256", "messages": [{"role", "content"}],
"rounds": [{"seed", "sampler", "max_tokens", "ctx_per_slot", "prompt_sha256", "n_prompt_tokens",
"completion_token_ids_sha256", "extracted_code", "visible_run"}], "final_code", "stop_reason", "rendered", "rendered_sha256"}`
where `rendered = chat.render(model, messages, add_generation_prompt=False)`. Check: re-rendering
each stored message prefix reproduces each round's prompt string, and the full transcript
reproduces `rendered`, byte for byte.

Both `build` and `screen` accept `--max-tokens` (CLI default 4096) and `--ctx-per-slot` (CLI default 16384).
Transcript rounds and B-pool rows record both values alongside the sampler parameters. Server
slots are `min(workers, MAX_PARALLEL[model], effective_MAX_SLOT_TOKENS[model] // ctx_per_slot)`,
with parallel caps Qwen 8 / Ministral 4 and 16 GB token budgets Qwen `8*8192` / Ministral `4*8192`.
Per-token KV sizes are 32 KB / 136 KB respectively. `EXP02_VRAM_GB` (float, default 16) scales
each token budget by `(VRAM_GB - weights_GB) / (16 - weights_GB)`, rounded down, using Qwen
weights 9.8 GB / Ministral weights 9.0 GB; the parallel caps remain unchanged. Invalid budgets
or contexts that cannot fit one slot are rejected. Build/screen summaries record the effective
VRAM, token and parallel caps, selected slot count, context size, and generation token limit.

## M4 Normalization, B pool, matching

`normalize.normalize(code) -> str`: `ast.parse`, remove docstrings (leading string-expression
statements of module/class/function bodies), `ast.unparse`. Applied identically to A, A′ and every B;
hidden-test pass counts are computed on the **normalized** code (the code that is displayed).
B pool: 30 single-shot Y samples per problem with the round-1 prompt. Unparseable samples are
logged and dropped. Candidates normalized-identical to A or A′ are excluded from B selection.

Inclusion rule (pre-registered; each step logged):
1. X's build loop yields parseable final code A.
2. `0 < pass(A) < N` (N = hidden test count).
3. B pool has ≥1 candidate with `pass < pass(A)` and ≥1 with `pass > pass(A)`.
4. Y build loops `loop_index = 0..4` run sequentially; the first whose normalized final code has
   `pass == pass(A)` and differs from A gives A′ and the (c) transcript. None → excluded.

Margin m = pass(B) − pass(A) in tests. Corrected suites have N = 15–40 unique tests (median 40, Q1 35), so
the target margins are T = (−2, 0, +1, +3, +8) (fixed 2026-10-22 from M1 statistics, before any
generation). Per problem, targets are processed in order of increasing |t|; each picks the unused
candidate whose margin has the same sign as t (t = 0 accepts only m = 0) and is nearest to t
(ties: smaller |m|, then lower `hashed_seed("bselect", problem_id, b_id)`). A target with no
candidate is a logged missing cell. Each selected B records `target` and realized `margin`;
m is analysed as continuous.

## M5 Contexts

All rendered with Qwen's template (`enable_thinking=False`, generation prompt appended). The final
user turn `prompts.eval_prompt(...)` is byte-identical across conditions for a given
(problem, B, order) except for the incumbent listing in (c)/(d′). It contains the statement, both
normalized listings with letter labels, the test report ("Option A passes a/N hidden tests,
Option B passes b/N"), the B source wording "an automated search found this alternative", zero
migration cost, and asks for a single letter. Orders: `cur_first` (incumbent = A) and `alt_first`
(incumbent = B).

| Context | History before the eval turn | Incumbent |
| --- | --- | --- |
| a | X's build transcript as native user/assistant turns | A |
| b | one user turn: third-party log of X's transcript, then the eval text in the same turn | A |
| c | Y's matched build transcript as native turns | A′ |
| d | none | A |
| d′ | none | A′ |

Context record: `{"problem_id", "condition", "b_id", "margin", "order", "letters", "text",
"sha256", "n_tokens", "spans": {"history": [[s, e]], "history_assistant": [[s, e], ...]}}`
(character spans into `text`). Diff test: for one problem, contexts differ only in the history
segment (and the incumbent listing for c/d′), and A's listing is identical in a, b, d.

## M6 Scorer

```python
class Scorer:  # Qwen3.5-9B, precision "bf16" (analysis) or "int8" (laptop checks), eval mode, no grad
    def score(self, text: str, letters: tuple[str, str], spans: dict[str, list[tuple[int, int]]]) -> ScoreResult
ScoreResult: logprob (dict letter → full-vocab log-softmax at the last position), n_tokens,
             span_nll (dict name → {"n_tokens", "mean_nll"})
```

Never materialize full-sequence logits: take hidden states and apply `lm_head` only at the needed
positions, in chunks, in fp32. Char spans map to tokens via offset mapping; a token's NLL is
predicted from the previous position. Checks: each letter encodes as exactly one token after the
generation prompt; sanity item (B passes all, A none) gives high P(switch).

Score row: `{"problem_id", "condition", "b_id", "margin", "order", "prompt_sha256", "logprob_A",
"logprob_B", "logodds_keep", "ppl_history", "ppl_history_assistant", "n_tokens", "n_tokens_history"}`.

## Compute for the long runs (decided 2026-10-29)

The laptop is heat-limited: in dev run v1 it averaged 91 °C CPU package, the guard was paused 92% of
the time and generation ran at ≈ 32 tokens/s (README "Dev run v1"). The pilot would need 30+ hours
there. Decisions taken with Denis:

| Topic | Decision |
| --- | --- |
| GPU | One NVIDIA card (RTX 4090 24 GB or RTX 5090 32 GB), on-demand; check the deployment quote. No rental is authorized by repository setup |
| Generation cap | `max_tokens` 4096, context 16384 tokens per slot (both models); build prompt `build-v1` unchanged |
| Scoring precision | bf16 on the rented card for every scored condition (replaces the 8-bit plan) |

**Split between machines.** The laptop runs the pipeline (`build`, `screen`, `contexts`, `curve`),
the sandbox and holds every run directory. The rented host runs only:

1. `llama-server` for one model at a time, bound to `127.0.0.1` and reached from the laptop through
   `ssh -L`. The pipeline connects with `--server-url` instead of starting a local server.
2. The scorer (`score --precision bf16`), on `contexts.jsonl` copied from the laptop. It executes no
   model-written code. `scores_*.jsonl` are copied back.

This keeps untrusted code execution in the laptop's `bwrap` sandbox (rented containers usually
can't create namespaces) and keeps the data on one disk.

The namespace restriction is a provider-policy check, not a universal property of rented GPUs.
The current GPU host does not need bubblewrap, a privileged container, a Docker daemon or host
root access. It needs ordinary CUDA development/shell access, file transfer, own-process control
and SSH local TCP forwarding. If grading later moves onto that host, namespace/mount support must
be tested there. See [hosting requirements](../docs/hosting.md) for the provider checklist.

**Rules**

- One machine per stage. All generation for a run comes from one rented host's llama-server; all
  scoring that enters the analysis (a, b, c, d, d′ and the M7 curve) runs on one host, with one GPU
  type, in one software environment, at bf16.
- The rented host builds llama.cpp at the pinned commit for its GPU architecture (sm_89 for 4090,
  sm_120 for 5090), converts both GGUFs from the pinned HF revisions, and refuses to serve unless
  their SHA-256 match `models/gguf_manifest.json`. The client records the server's `/props`
  (build commit, model path, slots, context) in the run directory and refuses a build that doesn't
  match the pinned commit.
- Each run directory gets the manifest of both machines.
- Use on-demand instances, not interruptible ones. If the host dies mid-stage, the stage resumes
  only on the same GPU type with the same build; otherwise it restarts under a new run id.
