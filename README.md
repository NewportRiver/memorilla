# Memorilla-Lite — Android Associative Memory Research

**Newport River Company** · Open Research. Innovation. Imagination.

An experimental, resource-constrained adaptation of Stanford's [Memorilla](https://github.com/snap-stanford/memorilla) research, investigating trainable query-conditioned memory on Android ARM64 / Termux.

**Status (December 29, 2026):** CPU-only shared latent-memory optimization demonstrated on Android. R1 scientific acceptance failed; factual generalization and production readiness remain unqualified.

**Previous verified experimental snapshot:** [`56560bbf`](https://github.com/NewportRiver/memorilla/commit/56560bbf99e75d6ec23af35ce65ab06b550767f9) (December 4 report). See the [standalone mission report](docs/memorilla-lite/audits/MEMORILLA-LITE-STANDALONE-COMPLETION-REPORT-R2.md) and [mission checkpoint](docs/memorilla-lite/audits/MEMORILLA-LITE-MISSION-CHECKPOINT.json).

## Latest research milestone — December 29, 2026

Stage B R1 completed three accepted sequential corrective updates (0.01, 0.05, 0.10 effective displacement); the 0.20 candidate was rejected for exceeding the frozen individual degradation tolerance. This was sequential learning, not a valid common-point comparison.

| Result | Reported outcome |
|---|---|
| Isolated engineering regression suite | 314 passed (21 warnings, 18 subtests) |
| Accepted corrective updates | 3 |
| Training complete factual reversals | 1/4 |
| Fresh-confirmation complete factual reversals | 0/4 |
| Required threshold | 3/4 in each partition |
| Scientific decision | **FAIL — SCIENTIFIC_ACCEPTANCE_FAILURE** |

All eight training orientation margins improved relative to the reported zero-D baseline; five of eight confirmation margins improved. Absolute correct-answer probabilities remain very low. Candidate acceptance does not establish factual recall or generalization.

The selected checkpoint was unchanged during frozen evaluation. The report records no protected holdout access. The published decision contains three transaction entries rather than four, missing candidate identities/targets, and integrity checks rather than full scientific control results; final evaluation resource settlement also requires reconciliation.

**Next research direction:** offline failure analysis and comparison with upstream query-conditioned multi-slot memory. Representation capacity, objective alignment and optimization exposure remain competing hypotheses. No successor training is authorized by this README.

[Final decision and numerical results](docs/memorilla-lite/audits/LITE-008-STAGE-B-R1-FINAL-DECISION.json) · [Experiment report](docs/memorilla-lite/audits/LITE-008-STAGE-B-R1-EXPERIMENT-REPORT.md) · [Engineering checklist](docs/handover/R1_INTEGRATION_CHECKLIST.md)

## Research objective

Investigate whether a compact learned memory can compress evidence into a fixed number of query-conditioned latent slots, eventually providing useful conditioning to a local language model. This fork is not an official Stanford release or a reproduction of the original model's published results.

## Architecture

### Earlier associative-ranking research (LITE-001–007)

```mermaid
flowchart TD
 A[Authoritative evidence] --> B[Pinned MiniLM encoder]
 B --> C[Disposable SQLite embedding bank]
 C --> D[Eligibility and provenance checks]
 D --> E[Eight query-conditioned memory slots]
 E --> F[Experimental evidence ranking]
 E -. Future research .-> G[Local decoder latent conditioning]
```

The experimental associative model contains 429,312 parameters, uses 384-dimensional input embeddings and eight memory slots. Native NumPy reverse-mode differentiation covers all 27 tensors connected to the ranking objective. The output projections remain frozen because the current objective does not consume them.

### Current latent-conditioning research (LITE-008)

The current decoder experiment is a separate, one-slot research pathway. It does not yet implement the full upstream query-conditioned memory mechanism.

```mermaid
flowchart TD
 E[Authoritative evidence] --> M[Frozen MiniLM encoder]
 M --> R[SQLite retrieval and evidence references]
 R --> P[Immutable projection plus compact residual]
 P --> Z[External 576-dimensional memory slot]
 N[Native Instruct EOS] --> Z
 Q[Query without factual text] --> L[Frozen SmolLM Instruct decoder]
 Z --> L
 L --> S[Complete causal candidate scores]
 S --> F[Functional answer loss]
 F --> V[Layerwise memory gradient]
 V --> U[External memory parameter update]
 U --> Z
 U --> C[Experimental checkpoint and transaction evidence]
```

In Stage A, separately optimized memory embeddings are initialized from the same native Instruct EOS; evidence text is excluded from the latent decoder prompt. The proposed Stage B representation uses the frozen 384-dimensional MiniLM feature, immutable 576 × 384 projection and a trainable compact residual of rank at most eight. Shared residual training was executed in Stage B and R1; neither met scientific acceptance.

The Android scientific runtime uses frozen BF16 decoder weights with one temporary FP32 layer at a time, detached hidden-state checkpoints and backward recomputation. Only external memory parameters are trainable. Full-vocabulary probabilities are calculated at the required causal prediction positions.

## Historical scientific progress — December 5, 2026 (superseded status)

Latest continuation: [R3 consolidated report](docs/memorilla-lite/audits/MEMORILLA-LITE-STANDALONE-COMPLETION-REPORT-R3.md) and [measured evidence](docs/memorilla-lite/audits/MEMORILLA-LITE-STANDALONE-R3-EVIDENCE.json). CPU-consumption policy qualified; B resumed and exhausted its unchanged authorized schedule without reversal.

The latest experiment includes actual resumed learning. G1/G2 are retained; the updated learning and resource figures below come from R3. Historical R2 evidence remains available unchanged.

| Gate | Status |
|---|---|
| G1 — Tensor and runtime correctness | PASS |
| G2 — Independent Instruct gradient qualification | PASS |
| G3 — Individual memory learning | FAIL — authorized B schedule exhausted |
| G4 — Shared-memory numerical qualification | BLOCKED |
| G5 — Shared residual learning | NOT RUN |
| G6 — Independent-development generalization | NOT RUN |
| G7 — Unrestricted factual answer validation | NOT RUN |
| G8 — Incremental learning and retention | NOT RUN |
| G9 — Query-conditioned memory behavior | NOT RUN |
| G10 — Persistence and restart recovery | PARTIAL (individual embeddings only) |
| G11 — Standalone experimental interface | PARTIAL — read-only status/integrity CLI only |
| G12 — Production resource qualification | NOT RUN |

### Numerical qualification

| Measured check | Reported result |
|---|---:|
| Independent reduced-depth Instruct gradient relative L2 error, A | 2.8943e-6 |
| Independent reduced-depth Instruct gradient relative L2 error, B | 1.4317e-6 |
| Output-head equivalence: score, loss, selected logits and memory gradient | Zero observed difference |
| Representative attention/MLP residual VJP checks | 6/6 passed |
| Full-depth native EOS factual-B primary finite differences | 8/8 passed; max error 2.1711% |
| Full-depth native EOS factual-A primary finite differences | Passed (retained R3 evidence) |

The independent conventional-autograd comparison is reduced-depth. The native-EOS finite-difference checks use the full 30-layer decoder. These are separate forms of evidence, not a full-depth conventional-autograd claim. Projected-A's earlier numerical failure remains unresolved and the original R3 NO-GO remains preserved.

### Individual memory learning (Stage A)

Calibration question: "What color is the boat named Arven?" Candidates: `bright blue` and `bright green`. Ordinary-text controls favored the correct candidate in both directions. Latent learning uses the identical query without factual text.

| Measurement | A | B |
|---|---:|---:|
| Completed optimizer updates | 1 | 14 |
| Charged attempts including resource failures | 1 | 16 |
| Initial correct-answer margin | +2.746727 | -2.746727 |
| Latest correct-answer margin | +2.740974 | -2.227119 |
| Latest functional objective | 18.556829 | 20.553717 |
| Absolute correct-continuation probability | 9.00e-9 | 3.797388e-09 |

B's objective decreased, but the correct margin remained negative after its authorized schedule. Correct-answer NLL and the contrastive penalty are analyzed separately in R3. A was already favored initially. These results do not establish successful factual reversal, unrestricted recall or reusable memory generalization.

13 cross-process B restarts exactly reproduced the preceding objective, both scores and margin. Candidate checkpoints are accepted only after successful parent resource receipts; metadata points to immutable checkpoint generations. Original checkpoints and historical failures are preserved. Raw receipts/checkpoints remain local, not remotely backed up. The model-free operator CLI `python experiments/lite_mission_status.py --verify` validates accepted checkpoint hashes; it is not an inference interface.

### Android resource accounting

| Measurement | Result |
|---|---:|
| Mission peak observed RSS | 751013888 bytes |
| Scientific RSS ceiling | 1 GiB |
| Production RSS ceiling (not qualified) | 256 MiB |
| Cumulative scientific execution | 2538.055763 s |
| Retained historical reservation | 300 s |
| Cumulative scientific ceiling | 10,800 s |
| Remaining scientific allowance | 7961.944237 s |
| Charged optimizer attempts | 17 / 128 |
| Remaining B attempts | 0 |

**Qualified CPU policy:** normal scheduler migration; affinity telemetry only; ten-second rolling process CPU consumption limited to 1.05 core-equivalents; final wait4 accounting; two OS threads maximum; one numerical worker. This is monitored consumption, not hard physical single-core isolation. 11 policy tests and 7 receipt/integrity tests passed, followed by a zero-update frozen-Instruct confirmation. The preserved first confirmation failed on a redundant thread-setting call; its repaired retry passed.

**Historical blocker:** B exhausted its 16 charged attempts without the required +0.1 margin. Shared-memory qualification/training remains gated. The affinity blocker is resolved, but the mission is not complete.

**Historical next action:** preserve the failed schedule and checkpoints; establish a new prospective scientific design and authorization before any additional B training. Do not retrain A, refund failures, increase caps or launch Stage B. Production, unrestricted recall and generalization remain unqualified.

## Development roadmap

| Milestone | Status |
|---|---|
| LITE-001 Hardware assessment | Complete |
| LITE-002 Computational runtime | Complete |
| LITE-003 Semantic encoder | Complete |
| LITE-004 Persistent memory bank | Complete |
| LITE-005 Retrieval baseline | Complete, corrected audit retained |
| LITE-006 Neural memory architecture | Complete |
| LITE-007 Associative memory training | LITE-007L executed; engineering audit and scientific report recorded |
| LITE-008 Latent token injection | G4 PASS; Stage B and R1 executed; scientific acceptance FAIL; offline architectural review next |
| LITE-009 Resource optimization | Scientific CPU-consumption monitoring qualified; production qualification pending |
| LITE-010 Hierarchical scaling | Pending |
| LITE-011 Cognitive evaluation | Pending |
| LITE-012 Integration | Pending |

## Historical measured engineering results (LITE-007)

| Measurement | Reported result |
|---|---:|
| Development evidence records | 14,880 |
| Development queries | 1,200 |
| Associative optimizer updates | 240 |
| Direct bilinear optimizer updates | 240 |
| Completed training episodes | 60/60 |
| Peak associative training RSS | 119.0 MiB |
| Maximum associative episode duration | 1.19 s |
| LITE-007J regression baseline | 76 passing tests |

Measured in the Android/Termux research environment; not a general device compatibility or endurance certification. Historical direct-model phase telemetry is missing.

## Scientific findings and limitations

The [scientific comparison](docs/memorilla-lite/audits/LITE-007J-SCIENTIFIC-COMPARISON.md) reports higher complete-required-evidence top-5 retrieval for the trained associative model than the trained direct bilinear control (75% versus 25% at both 64 and 128 records), while the direct model has higher reported R@1. These are synthetic development results, not independent holdout results. Metric definitions and denominators must be considered when interpreting them.

The [final acceptance audit](docs/memorilla-lite/audits/LITE-007-FINAL-ACCEPTANCE.md) discovered that training repeated only eight unique examples. The experiment therefore does not establish broad generalization or associative superiority. Conventional retrieval remains the operational baseline. Decoder conditioning has subsequently progressed to the LITE-008 scientific experiments above. Final holdout evaluation and production acceptance remain outstanding.

### LITE-007L corrected comparative experiment

LITE-007L was owner-authorized from baseline `da0c3b3` and executed with fresh associative and explicit zero direct initialization. Each model consumed exactly 240 FP32 SGD updates across 30 eight-update episodes, using matched persistent scheduling and 240 unique eligible examples (80 at each training collection size 8, 16 and 32). The independent development corpus and larger development-validation corpus were evaluated separately at 0, 40, 80, 120, 160, 200 and 240 updates. See the LITE-007L audit artifacts under `docs/memorilla-lite/audits/`. Results remain synthetic development evidence; no latent language-model conditioning or holdout claim is made.

## Getting started

Clone the experimental branch:

```sh
git clone --branch feature/memorilla-lite-android --single-branch https://github.com/NewportRiver/memorilla.git
cd memorilla
```

The tested mobile runtime uses native Termux Python, NumPy, SQLite/FTS5 and a pinned MiniLM ONNX encoder. The earlier ranking experiments use NumPy; the later isolated LITE-008 scientific runtime uses PyTorch for frozen-decoder gradient verification and actual external-embedding learning on Android. Consult the runtime and encoder audits before provisioning dependencies or downloading models; the upstream GPU installation instructions below are not the Android installation procedure.

In an already provisioned environment, run the isolated LITE tests:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest tests/lite --confcutdir=tests/lite -q
```

Use bounded sequential batches if needed. Do not launch training automatically. The earlier LITE-007 protocol used eight updates per episode and a 30-second subprocess limit, with its original memory and storage thresholds. The separately authorized LITE-008 scientific mission uses its own cumulative time and update ledger, one scientific subprocess, two total OS threads maximum, one intra-op and inter-op numerical thread, batch size one, one external slot, 64-token total sequence limit, 240-second soft / 300-second hard subprocess deadlines, 512 MiB available-memory reserve and 1 GiB scientific RSS ceiling. The 256 MiB production limit is unchanged. Consult the current mission report and checkpoint before executing any scientific work; resource-policy changes require qualification.

## Documentation

- [Research background](docs/memorilla-lite/RESEARCH.md)
- [Development plan](docs/memorilla-lite/DEVELOPMENT_PLAN.md)
- [Architecture](docs/memorilla-lite/ARCHITECTURE.md)
- [Neural architecture](docs/memorilla-lite/NEURAL_ARCHITECTURE.md)
- [Training protocol](docs/memorilla-lite/TRAINING_PROTOCOL.md)
- [Evaluation protocol](docs/memorilla-lite/EVALUATION_PROTOCOL.md)
- [Milestones](docs/memorilla-lite/milestones/)
- [Engineering audits and benchmarks](docs/memorilla-lite/audits/)
- [Android runtime audit](docs/memorilla-lite/audits/LITE-002-RUNTIME.md)
- [Encoder audit](docs/memorilla-lite/audits/LITE-003-ENCODER.md)
- [Final training acceptance](docs/memorilla-lite/audits/LITE-007-FINAL-ACCEPTANCE.md)
- [Latent conditioning readiness (historical)](docs/memorilla-lite/audits/LITE-008-READINESS.md)
- [Historical standalone mission scientific report](docs/memorilla-lite/audits/MEMORILLA-LITE-STANDALONE-COMPLETION-REPORT-R3.md)
- [Current mission checkpoint](docs/memorilla-lite/audits/MEMORILLA-LITE-MISSION-CHECKPOINT.json)
- [R2 evidence manifest](docs/memorilla-lite/audits/MEMORILLA-LITE-STANDALONE-R2-EVIDENCE.json)

## Contributions and reproducibility

Contributions should preserve evidence provenance, deterministic evaluation, resource limits and negative results. Keep generated weights, credentials, private evidence and final holdout content out of public commits. Report measured results separately from hypotheses. Do not claim upstream endorsement.

## Attribution and licensing

This independent research fork builds on Stanford's Memorilla project. See the [original paper](https://arxiv.org/abs/2610.21375), [research website](https://memory.stanford.edu/) and [repository license](LICENSE). External model weights and datasets may have separate licensing terms.


## Historical December 9–17 continuation notes

The following notes preserve earlier gate decisions; their pending-work statements are superseded by the December 29 results above.

<!-- G4-CONTRASTIVE-STATUS -->
## Stage B runtime recovery — December 17, 2026

The qualified LITE-008D-R4 interpreter and LITE-008Y Instruct decoder were recovered and verified by revision and SHA-256. A metadata-only latent-memory manifest now separates query-only contextual prefixes from ordinary-text evidence prompts. The corrected latent zero-update receipt reproduces the accepted Stage B objective and records zero optimizer updates. Charged shared-memory learning remains gated on parent-issued reservation and promotion infrastructure.

## December 9 contrastive continuation

The new contrastive Stage A calibration-pair demonstration passed: fresh native-EOS A and B embeddings achieved their required margins and absolute-probability baselines. Original Stage A G3 remains FAIL and closed. G4 projected-memory numerical qualification then failed its frozen full-depth finite-difference gate at both projected operating points; shared Stage B learning was not launched. The mission remains incomplete.

[Contrastive protocol](docs/memorilla-lite/audits/LITE-008-STAGE-A-CONTRASTIVE-PROTOCOL.md) · [Contrastive decision](docs/memorilla-lite/audits/LITE-008-STAGE-A-CONTRASTIVE-DECISION.md) · [G4 decision](docs/memorilla-lite/audits/LITE-008-G4-CONTRASTIVE-DECISION.md)
<!-- /G4-CONTRASTIVE-STATUS -->

<!-- CONTRASTIVE-V1-STATUS -->
## December 9 contrastive continuation

Original Stage A remains **FAIL**. New contrastive gate: **PASS**. Targeted numerical qualification passed; B 17/24 and A 3/8 attempts charged. Absolute-probability acceptance remains mandatory. Mission incomplete; no generalization or production-readiness claim.

[Protocol](docs/memorilla-lite/audits/LITE-008-STAGE-A-CONTRASTIVE-PROTOCOL.md) · [Measured decision](docs/memorilla-lite/audits/LITE-008-STAGE-A-CONTRASTIVE-DECISION.md) · [All trajectories](docs/memorilla-lite/audits/LITE-008-STAGE-A-CONTRASTIVE-TRAJECTORIES.json)
<!-- /CONTRASTIVE-V1-STATUS -->


---

## Original upstream README (preserved)

The following original documentation is retained for attribution and reference. Its GPU setup and benchmarks describe upstream Memorilla, not this Android fork.

<h1 align="center">
  <img src="assets/gorilla.png" alt="" height="60" align="absmiddle" />
  &nbsp;Memorilla: Latent Semantic Memory for LLMs
</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2610.21375"><img src="https://img.shields.io/badge/paper-arXiv-blue?logo=arxiv&logoColor=white" alt="Paper"></a>
  <a href="https://memory.stanford.edu/"><img src="https://img.shields.io/badge/website-memory.stanford.edu-7E57C2?logo=googlechrome&logoColor=white" alt="Website"></a>
  <a href="https://huggingface.co/memorilla"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-memorilla-yellow" alt="Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green" alt="License: Apache-2.0"></a>
</p>

<p align="center">
 <a href="https://www.star-history.com/snap-stanford/memorilla">
  <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=snap-stanford/memorilla&type=trending&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=snap-stanford/memorilla&type=trending" />
   <img alt="GitHub Trending Repository of the Day" src="https://api.star-history.com/badge?repo=snap-stanford/memorilla&type=trending" />
  </picture>
 </a>
</p>

This repository provides code for training and evaluating Memorilla, a memory system that gathers information from an
entire document collection into a fixed number of query-dependent memory tokens for a frozen LLM. The code is based on
our paper *[Memorilla: Latent Semantic Memory for LLMs](https://arxiv.org/abs/2610.21375)*.

A frozen LLM can only use what fits in its context window, so Memorilla reads an entire document collection, such as a
user's past chats or a long book, and hands the LLM just 16 memory tokens that carry what each question needs. With this
small budget, it achieves the best average performance against methods such as Mem0 and MemoRAG, and on FactKG it is
even more accurate than giving the LLM every document (84.33% vs. 80.43%) while using 108× fewer tokens. Furthermore, Memorilla can also help an agent keep learning from its own history, raising its average
success rate on TextWorld games from 18.6% to 24.2%.

<p align="center">
  <img src="assets/architecture.png" alt="Memorilla architecture" width="100%" />
</p>

## Contents

- [Installation](#installation)
- [Getting started](#getting-started)
- [Efficiency](#efficiency)
- [Training and Evaluation](#training-and-evaluation)
- [Checkpoints](#checkpoints)
- [Using your own data](#using-your-own-data)
- [PersonalizationV4](#personalizationv4)
- [Reinforcement learning on TextWorld](#reinforcement-learning-on-textworld)
- [Documentation](#documentation)
- [Development](#development)
- [Security notes](#security-notes)
- [Citation](#citation)
- [License](#license)

## Installation

Memorilla needs Linux with CUDA GPUs and Python 3.11; the recipes were run on NVIDIA H100 80GB GPUs. Install it with
[uv](https://docs.astral.sh/uv/):

```bash
$ git clone https://github.com/snap-stanford/memorilla.git && cd memorilla
$ uv venv --python 3.11 && source .venv/bin/activate
$ uv pip install -e .
$ uv pip install --no-build-isolation flash-attn==2.7.4.post1
```

<details>
<summary>FlashAttention-2 and optional extras</summary>

The last command installs FlashAttention-2, which training uses by default. Evaluation does not need it, and training
can use PyTorch's attention instead:

```bash
$ scripts/train.sh configs/stage1_enwiki.yaml --attn_implementation sdpa
```

Optional extras:

```bash
$ uv pip install -e ".[dev]"                 # tests, linters and pre-commit
$ uv pip install -e ".[wandb]"               # Weights & Biases logging
$ uv pip install -e ".[personalizationv4]"   # OpenAI client for the PersonalizationV4 pipeline
$ uv pip install -e ".[rl]"                  # TextWorld, for the RL data tools
```

</details>

## Getting started

Here is an example from the PersonaMem-v2 test set. The user has had 107 earlier conversations with an assistant,
about 32,000 tokens in total, and now asks a new question. Memorilla reads all of the conversations and hands them to
a frozen Qwen3-8B as just 16 memory tokens, about 2,000 times fewer. You need one 80 GB GPU, and the first run
downloads about 25 GB of models and the 37 MB test set.

```python
from memorilla.benchmarks import PERSONA_PROMPT
from memorilla.data import ensure_data, load_split
from memorilla.vllm import MemoryVLLM

row = load_split("pmv2", "test", ensure_data("pmv2", ["test"]))[73]  # one user's question and past conversations

model = MemoryVLLM.from_pretrained("memorilla/Memorilla-Qwen3-8B", "pmv2")  # Qwen3-8B, the memory module and the encoder
answer = model.answer(row["question"], row["documents"], system_prompt=PERSONA_PROMPT)
print(f"Question: {row['question']}\nMemorilla: {answer}")
```

Output:

> **Question:** What are some easy breakfast ideas that will keep me full all morning?
>
> **Memorilla:** Since you’ve got a family history of type 2 diabetes, you might enjoy breakfasts that balance
> protein, healthy fats, and fiber to keep you full without spiking blood sugar—like scrambled eggs with avocado and a
> side of roasted veggies, or Greek yogurt with chia seeds and berries. These options give you steady energy while
> keeping your blood sugar in check.

> [!NOTE]
> The user never says that diabetes runs in their family. The only clue is in one of the 107 conversations, where they
> asked whether diabetes on the mother's side of the family raises a person's risk more than on the father's side.
> Memorilla connects that clue to a breakfast question that has nothing to do with it, while Qwen3-8B without the
> memory answers with a generic list of breakfasts.

This is just one example. Because the LLM always receives the same **16 memory tokens**, no matter how many documents
are stored, the approach can potentially scale to millions of tokens. In the paper, Memorilla compresses books and
movie scripts from NarrativeQA by **more than 4,000x**. On one H100, growing a collection from 1 to **512 documents
(about 128K tokens)** leaves Memorilla's response time at **0.74 seconds**, while putting all the documents in the
prompt slows the model down from 0.75 to **19.9 seconds, 27x slower**.

The other checkpoints listed under [Checkpoints](#checkpoints) load the same way.

## Efficiency

The decoder always reads the same 16 memory tokens, so its cost does not depend on the number of documents. Only the
memory module's cost grows with the collection. The figure shows it on one B200 GPU for up to four million documents,
about one billion tokens at 250 tokens per document.

<p align="center">
  <img src="assets/efficiency.png" alt="Memory module latency and GPU memory for 1 to 4 million documents" width="100%" />
</p>

By default, the memory module processes all document embeddings again for every question, which takes 74 ms for one
million documents. The memory cache instead computes the keys and values of its cross-attention layers once, when the
documents are written, so that each question only attends over them. A question then takes 8.1 ms for one million
documents and 33 ms for four million, and `torch.compile` brings the one-million case down to 5.0 ms. The cache
takes four times the memory of the embeddings, 80 GiB for four million documents, which still fits on one GPU. Its
memory tokens match the default up to bfloat16 rounding, and FactKG accuracy stays within 0.06 points of the default.

The cache is off by default. Continuing the example above, the following writes the collection once and then answers
questions from it.

```python
model = MemoryVLLM.from_pretrained("memorilla/Memorilla-Qwen3-8B", "pmv2", memory_cache=True, compile_memory=True)
collection = model.write(row["documents"])  # encodes the documents and caches the memory module's keys and values
answer = model.answer(row["question"], collection, system_prompt=PERSONA_PROMPT)
```

For evaluation, pass `--memory_cache` and `--compile_memory` to `evaluate.py`. The
[profiling guide](profiling/README.md) has the full results on B200 and A100 GPUs and the commands that produce the
figure.

## Training and Evaluation

The recipes below train the memory module from scratch, and evaluates it on benchmarks. The data and its precomputed embeddings are downloaded from
[`memorilla/Memorilla-Data`](https://huggingface.co/datasets/memorilla/Memorilla-Data) on first use.

```bash
# Train the three stages with the Qwen3-8B decoder on 4 GPUs.
$ scripts/train.sh configs/stage1_enwiki.yaml
$ scripts/train.sh configs/stage2_mixture.yaml
$ scripts/train.sh configs/stage3_multitask.yaml

# Continue on the personalisation benchmarks.
$ scripts/train.sh configs/personalization_pv4.yaml
$ scripts/train.sh configs/personalization_pmv2.yaml

# Evaluate a checkpoint on every benchmark (or name one, e.g. factkg).
$ scripts/evaluate.sh runs/stage3/epoch-04 all
$ scripts/evaluate.sh runs/personalization_pv4/epoch-04 pv4

# Text-only baselines: closed book, RAG over the top-5 documents, full context.
$ scripts/baselines.sh closed_book all
$ scripts/baselines.sh rag all --top_k 5
$ scripts/baselines.sh full_context triviaqa
```

On 4 H100 80GB GPUs, the three stages take about 19 hours and download about 310 GiB of data and embeddings, and
evaluating a checkpoint on all eight benchmarks takes about 15 minutes on one GPU. The [training](docs/training.md) and
[evaluation](docs/evaluation.md) guides describe the main options, and each script's `--help` lists all of them.

## Checkpoints

The trained memory modules are on Hugging Face at
[`memorilla/Memorilla-Qwen3-8B`](https://huggingface.co/memorilla/Memorilla-Qwen3-8B). All were trained with the
Qwen3-8B decoder and the Qwen3-Embedding-4B encoder, the defaults of `train.py` and `evaluate.py`.

| Checkpoint | Folder | Recipe |
| --- | --- | --- |
| Stage 1 | `stage1/` | `configs/stage1_enwiki.yaml` |
| Stage 2 | `stage2/` | `configs/stage2_mixture.yaml` |
| Stage 3 (`epoch-00`) | `stage3/` | `configs/stage3_multitask.yaml` |
| PersonalizationV4, from Stage 1 | `pv4/` | `configs/single_task.yaml` |
| PersonaMem-v2, from Stage 1 | `pmv2/` | `configs/single_task.yaml` |

```bash
$ hf download memorilla/Memorilla-Qwen3-8B --local-dir checkpoints
$ scripts/evaluate.sh checkpoints/pv4 pv4                                          # evaluate a checkpoint
$ scripts/train.sh configs/stage3_multitask.yaml --init_memory checkpoints/stage2  # continue from Stage 2
```

```python
from memorilla import MemoryModule

memory = MemoryModule.from_pretrained("checkpoints/stage3")
```

## Using your own data

Any collection of documents with questions and answers can be trained and evaluated without code changes. Write one
parquet file per split, named like `train-00000-of-00001.parquet`, under `my_data/data/my_task/`, with one row per
question and the columns `collection_id`, `question`, `answer` and `documents`, then pass the directory as the data
repository. The embeddings are computed on first use.

```bash
$ python train.py --config configs/single_task.yaml --data_repo my_data --datasets my_task --output_dir runs/my_task
$ python evaluate.py --data_repo my_data --config my_task --split test --scoring generation --checkpoint runs/my_task/epoch-04
```

The `single_task` recipe warm-starts from the Stage 2 checkpoint; pass `--init_memory ""` to train from scratch. The
[data guide](docs/data.md#using-your-own-data) covers the file layout, document chunking and scoring options.

## PersonalizationV4

PersonalizationV4 (PV4) is a synthetic personalisation benchmark released with Memorilla. Each of its 149 fictional
users has had 200 short conversations with an AI assistant, and each question places the user in a new scenario and
asks what they would most likely do or prefer. The questions are written to require combining at least two facts about
the user, which the conversations show but never state. The data is on
[Hugging Face](https://huggingface.co/datasets/memorilla/PersonalizationV4), and
[`personalizationv4/`](personalizationv4/README.md) documents the task, the data format and the generation pipeline.

## Reinforcement learning on TextWorld

Memorilla can also serve as the memory of an agent and learn from reward alone. [`rl/`](rl/README.md) trains the
memory module with GRPO on [TextWorld](https://github.com/microsoft/TextWorld) text adventures, using
[SkyRL-Memorilla](https://github.com/Adibvafa/SkyRL-Memorilla), a fork of [SkyRL](https://github.com/NovaSky-AI/SkyRL),
and documents its installation, data, training and evaluation.

<p align="center">
  <img src="assets/textworld_replay.gif" alt="Replay of a held-out TextWorld game with and without Memorilla" width="100%" />
</p>

A schematic replay of one held-out game (routes simplified, observations paraphrased). With only its full history in
context, the agent revisits explored rooms until the 50-turn limit; with 8 trained memory tokens added, it reaches the
goal.

## Documentation

| Guide | Contents |
| --- | --- |
| [Data](docs/data.md) | Released configs, row format, embedding layout, storage locations, using your own data |
| [Training](docs/training.md) | Options, recipes and stages, outputs and resuming, multiple GPUs and SLURM, single-task training |
| [Evaluation](docs/evaluation.md) | Benchmarks, metrics, outputs, and the closed-book, RAG and full-context baselines |
| [PersonalizationV4](personalizationv4/README.md) | Task and scoring, data format, generation pipeline, regeneration, license |
| [Reinforcement learning](rl/README.md) | TextWorld setup, installation, data, training and evaluation |
| [Profiling](profiling/README.md) | Memory cache for inference, latency and GPU memory of the memory module, results on B200 and A100 |
| [Troubleshooting](docs/troubleshooting.md) | Multi-GPU stalls, slow evaluation, offline machines |

## Development

```bash
$ uv pip install -e ".[dev]"
$ pytest                             # unit tests (CPU only, no network)
$ ruff check . && black --check .    # lint
$ pre-commit install                 # run the same checks on every commit
```

Set `MEMORILLA_TEST_CHECKPOINTS` to a directory of checkpoints to also check that each one loads strictly and runs.

## Security notes

Memorilla loads models and checkpoints from the Hugging Face Hub and from local paths. Load only those you trust, and
run untrusted ones in an isolated environment.

- Custom model code from a decoder's repository runs only with `--trust_remote_code` (or `trust_remote_code=True` in
  Python). The default Qwen3 models do not need it.
- Memory checkpoints (`memory.pt`) are loaded with `torch.load(..., weights_only=True)`. `rl/export_memory.py` reads
  SkyRL training checkpoints with `weights_only=False` and is meant for your own runs only.
- The pinned versions of vLLM (0.9.1), transformers (4.53.3) and PyTorch (2.7.0) have public advisories about
  crafted model configs and checkpoints ([GHSA-8fr4-5q9j-m8gm](https://github.com/advisories/GHSA-8fr4-5q9j-m8gm),
  [GHSA-29pf-2h5f-8g72](https://github.com/advisories/GHSA-29pf-2h5f-8g72),
  [GHSA-63cw-57p8-fm3p](https://github.com/advisories/GHSA-63cw-57p8-fm3p)). They apply only to untrusted models and
  checkpoints.

## Star History

<a href="https://www.star-history.com/?repos=snap-stanford%2Fmemorilla&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=snap-stanford/memorilla&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=snap-stanford/memorilla&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=snap-stanford/memorilla&type=date&legend=top-left" />
 </picture>
</a>

## Citation

```bibtex
@article{fallahpour2026memorilla,
  title={Memorilla: Latent Semantic Memory for LLMs},
  author={Fallahpour, Adibvafa and Idehpour, Parsa and Kothapalli, Vignesh and Mounier, Nikita and Wu, Shirley and Pardis, Shayan and Leskovec, Jure},
  journal={arXiv preprint arXiv:2610.21375},
  year={2026}
}
```

## License

The code is released under the [Apache 2.0 license](LICENSE). Each config of Memorilla-Data keeps the license of its
source dataset, and PersonalizationV4 is released under CC BY 4.0.
