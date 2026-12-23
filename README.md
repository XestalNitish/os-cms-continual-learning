# OS-CMS Continual Learning Engine for Spark-X2.6-4B

An **Orthogonal Sparse Continuum Memory System (OS-CMS)** built around a strictly frozen **Spark-X2.6-4B** backbone to eliminate catastrophic forgetting across sequential task learning with **100% task-free inference**.

## Hardware & Track Selection

This environment selected **Track B (Automatic Low-RAM Fallback)** per the threshold (`Free RAM < 10 GB` and no CUDA GPU >= 6 GB VRAM):

- **CPU:** Intel Core i5-10400 (6C/12T, AVX2 — no AVX-512)
- **RAM:** 15.87 GB total (~4.08–5.43 GB available before launch)
- **GPU:** GeForce GT 710 (2 GB VRAM, Kepler — unsupported by modern PyTorch CUDA)
- **Selected Model:** `bartowski/Spark-X2.6-4B-GGUF` (`Spark-X2.6-4B-Q4_K_M.gguf`, 2.441 GiB / 2.62 GB, GGUF v3, 290 tensors)
- **Python Env:** `.venv` (Python 3.12.13) with **`transformers==4.57.1`** pinned (`torch==2.16.0+cpu`, `accelerate`, `huggingface-hub`, `safetensors`, `psutil`, `numpy`, `llama-cpp-python==0.3.38`).
- **Runtime Note (Track B Windows AVX2):** The prebuilt `llama-cpp-python==0.3.38` Windows CPU wheel raises `0xc000001d` (`STATUS_ILLEGAL_INSTRUCTION`) on Comet Lake CPUs without AVX-512. Therefore `backbone.py` runs the official `ggml-org/llama.cpp` `b13640` Windows CPU binary (`tools/llama-cpp/llama-server.exe` with dynamic `ggml-cpu-haswell.dll` dispatch, `--embeddings --pooling mean`, and thinking mode OFF via `chat_template_kwargs: {"enable_thinking": false}`). Track A (`XHToken/Spark-X2.6-4B` BF16 safetensors via `transformers==4.57.1`) is also implemented in `download_model.py` and `backbone.py`.

## Architecture: OS-CMS

1. **Slow Core (Frozen `Spark-X2.6-4B` Backbone):**
   - Frozen weights (`requires_grad=False` in Track A, read-only inference in Track B) -> **0% base drift**.
   - Extracts L2-normalized **final-layer mean-pooled** hidden-state embeddings (dim `2560`).
   - *Key finding:* Switching from last-token (`</think>`) pooling to final-layer mean pooling removed the trailing-token bottleneck, boosting linear separability from `66.7% -> 100.0%` on Task 3 (symbolic logic/math) and `63.3% -> 100.0%` on Task 4 (new unseen API/entity mapping), and pure task-free top-3 prototype routing from `95.34% -> 100.00%`.

2. **Medium-Speed Routed Sparse Memory Banks (Task-Free):**
   - Per sequential task `T_k`, allocates `slots_per_bank=32` normalized prototype keys (`k-means++` / farthest-point seeding stratified per class) with `top_k_slots=8` sparse softmax retrieval.
   - Bank-local mean centering removes LLM embedding anisotropy (`global_mean_norm = 0.8786`) without any cross-bank coupling.
   - Memory values trained strictly with **plain SGD (`momentum=0.0, weight_decay=0.0`)**.
   - Frozen permanently after `T_k` with SHA-256 checksum verification (`verify_all_frozen_banks()`).
   - **Task-Free Routing:** Combines calibrated top-3 prototype-slot cosine similarity, mean/centroid cosine similarity, and standardized shrinkage diagonal Mahalanobis distance (`neg_maha_z`) across all active banks with no task ID at inference.

3. **Fast Orthogonal Plasticity & Surprise-Gated Micro-Replay:**
   - Per-bank low-rank residual adapter (`A_k, B_k`, `rank=32`) with unit-row-normalized `A_k` (preventing Bank 0 norm explosion from choking later banks), initialized in the orthogonal complement of `{A_j}_{j<k}` and trained strictly with **fresh AdamW** under explicit scale-invariant orthogonality loss:
     `L_ortho = lambda_ortho * sum_{j<k} ||A_k A_j^T||_F^2`
     Measured orthogonality overlap: `max_frob_overlap <= 2.6e-7`, `max_row_cosine <= 4e-8`.
   - **Surprise-Gated Episodic Buffer:** Stores ~5% per task (`2` samples/task via `round(0.05 * 50) = 2`, total `10` samples across 5 tasks: 50% highest-loss surprising + 50% diverse farthest-point) for periodic **Sleep Cycle** routing calibration (optimizing only regularized routing weights, temperature, and tiny per-bank biases while keeping every bank byte-identical).

## Verified 3-Seed Results (`seeds = [42, 123, 999]`)

![Phase 1: OS-CMS vs Baselines](assets/phase1_forgetting_comparison.png)

Benchmark: 5 sequential tasks x 5 distinct classes = **25 unified classes** (`250` train, `150` test, `0` exact overlap; audited by `benchmark_data.py`). Naive SeqLoRA, EWC, and OS-CMS are evaluated **task-free** over all seen classes. Zero-shot base `Spark-X2.6-4B` receives each task's 5 valid label options in the prompt (thinking OFF, greedy single-letter output). Task 1 & Task 4 use opaque proprietary labels with no answer spoilers.

| Method | Avg Final Acc | Forgetting (T0-T3) | BWT (T0-T3) | Task 0 Retention | Peak RAM (MB) | Infer (ms/sample) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot Base (Thinking OFF) | `66.67%` | `--` | `--` | `--` | `7009` | `3412.6` |
| Naive SeqLoRA | `18.89% +/- 0.63%` | `98.89% +/- 1.04%` | `-98.89% +/- 1.04%` | `0.00% +/- 0.00%` | `4189` | `0.012` |
| EWC (Fisher, tuned `lambda=5000`) | `26.67% +/- 3.31%` | `89.45% +/- 3.75%` | `-89.45% +/- 3.75%` | `13.52% +/- 7.30%` | `4189` | `0.013` |
| **OS-CMS (Task-Free)** | **`99.33% +/- 0.00%`** | **`0.00% +/- 0.00%`** | **`+0.00% +/- 0.00%`** | **`100.00% +/- 0.00%`** | `4189` | `0.139` |

*(Infer ms/sample for Naive, EWC, and OS-CMS measures the continual-learning head on frozen embeddings; live end-to-end Track B query latency includes ~850 ms CPU backbone embedding extraction.)*

### Zero-Shot Base Per-Task Accuracy
`T0: 100.00%` | `T1: 20.00%` | `T2: 100.00%` | `T3: 96.67%` | `T4: 16.67%` | **Mean: `66.67%`**

### OS-CMS — Mean 5x5 Retention Matrix (`R_{t,i}`)

| After \ Eval | T0 | T1 | T2 | T3 | T4 | Row Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| After T0 | `100.00%` | `--` | `--` | `--` | `--` | `100.00%` |
| After T1 | `100.00%` | `96.67%` | `--` | `--` | `--` | `98.34%` |
| After T2 | `100.00%` | `96.67%` | `100.00%` | `--` | `--` | `98.89%` |
| After T3 | `100.00%` | `96.67%` | `100.00%` | `100.00%` | `--` | `99.17%` |
| After T4 | `100.00%` | `96.67%` | `100.00%` | `100.00%` | `100.00%` | **`99.33%`** |

### Strict Pass/Fail Gates
- **Gate 1 (Task 0 Retention >= 98.0%):** `100.00%` across all 3 seeds -> **PASS**
- **Gate 2 (Forgetting <= 2.0%, target < 1.0%):** `0.00%` across all 3 seeds -> **PASS**
- **Gate 3 (BWT >= -1.5%):** `+0.00%` across all 3 seeds -> **PASS**
- **Gate 4 (New-Task Plasticity):** `99.33%` (`+80.44 pp` vs Naive, `+72.66 pp` vs EWC, `+32.66 pp` vs Zero-Shot) across all 3 seeds -> **PASS**

## Repository Layout

- `download_model.py` — Hardware inspection & automatic Track A / Track B model downloader with header verification.
- `backbone.py` — Unified frozen `Spark-X2.6-4B` backbone (`TransformersSparkBackbone` for Track A, `LlamaServerSparkBackbone` & `LlamaCppSparkBackbone` for Track B) with content-addressed embedding cache.
- `benchmark_data.py` — Reproducible 5-task, 25-class continual learning benchmark with overlap audit.
- `oscms_engine.py` — OS-CMS sparse memory banks, orthogonal low-rank adapters, task-free routing, 5% surprise-gated episodic buffer, Sleep Cycle calibration, and SHA-256 bank freezing.
- `baselines.py` — Naive SeqLoRA, cumulative diagonal Fisher EWC, and thinking-OFF zero-shot evaluator.
- `train_continual.py` — 3-seed continual learning runner producing `artifacts/results.json` and `artifacts/oscms_checkpoint.pt`.
- `eval_benchmark.py` — Standalone report printer and strict per-seed + mean Pass/Fail gate validator.
- `demo_cli.py` — Interactive CLI for live task-free querying, teaching a new rule/fact bank live, and verifying zero forgetting on earlier tasks.

## Phase 2: Gen-OS-CMS (Free-Form Generation & 15-Task Overlap Stress Test)

Phase 2 adds generative continual learning modules without modifying Phase 1 scripts:

- `gen_oscms.py` — Frozen `GenMemoryBank` storing compact `MemoryCapsule` entries + `routing_slot_mask`, `ContrastiveMetricHead` (balanced closed-form convex ridge init + orthogonal projection `P_k` + Hard-Negative Triplet Margin polish + strong `loss_b_reg=10.0`), OOD Base-Passthrough gate (`tau_ood = LOO_p5 - 0.10`), uncertainty-aware Top-2 blending (`delta=0.025`), and `<= 250`-token capsule injector.
- `benchmark_generative.py` — Benchmark A (5-task free-form generation: executable Python + QA, VexSys CLI runbooks, AST-verified fictional SDK calls, strict `json.loads` nested schemas, and Vespera Labs 2027 policies) -> outputs `results_phase2_gen.json` and `artifacts/gen_oscms_checkpoint.pt`.
- `stress_test_overlap.py` — Benchmark B (15 sequential tasks with 5 overlapping domain pairs across 3 seeds `42, 123, 999`) -> outputs `results_phase2_overlap.json`.
- `demo_gen_cli.py` — Interactive live generative CLI (`ask`, `teach`, `verify`, `status`, `save`, `--smoke-test`).
- `RESEARCH_REPORT.md` — Full publication-ready technical report covering both Phase 1 and Phase 2.

### Phase 2 Verified Summary (`results_phase2_gen.json`, `results_phase2_overlap.json`)

![Phase 2 Benchmark A: Generative Efficiency](assets/phase2_generative_efficiency.png)

![Phase 2 Benchmark B: 15-Task Overlap Stress Test](assets/phase2_overlap_stress_test.png)

- **Benchmark A (Gates 1–4 PASS):** Zero-Shot Base `21.33%` (`T1–T4=1.67%`) | Flat-Prompt Stuffing `88.00%` (`T0=93.33%`, `T4=46.67%`, `+3748` tokens) | **Gen-OS-CMS `97.33%`** (`T0–T3=100.00%`, `T4=86.67%`, **`T1–T4=96.67%`**, `+95.00 pp` vs. Zero-Shot, `0.00%` forgetting, `100.00%` OOD Passthrough, `+168.0` tokens = **`4.48%`** of Flat).
- **Benchmark B (Gate 5 PASS, all 3 seeds):** Phase 1 routing `99.17%` all-15 (`98.75%` overlap-10, `93.75%` on `Payment API v1 vs v2`) -> **Phase 2 Contrastive Margin `100.00%` all-15 (`100.00%` overlap-10, `+6.25 pp` on `Payment API v1 vs v2`, 0 intra-pair errors/seed)**.
- **Live Demo (`demo_gen_cli.py --smoke-test` PASS):** Taught live 4-capsule `ZephyrGraph v5 SDK` (Bank 4), generated exact AST-verified call `zephyr_graph.sync_edge_mesh(graph_id="gx-7", mode_flag="DELTA_PUSH", ttl_sec=180)`, and retained `{'T0': 0.0, 'T1': 0.0, 'T2': 0.0, 'T3': 0.0, 'T4': 0.0}` forgetting deltas.

## Phase 3.5: Dual-State Weight-OS-CMS (Zero Extra Prompt Tokens on `Spark-X2.6-4B-Q4_K_M.gguf`)

![Phase 3.5: Dual-State Weight-OS-CMS Zero-Prompt-Token Continual Learning](assets/phase3_weight_cl.png)

Phase 3 eliminates prompt-token injection completely (`0` extra prompt tokens evaluated by `Spark-X2.6-4B-Q4_K_M.gguf`) using **Route 3B Dual-State**: single-server `--pooling none --embd-normalize -1` extracts both the live step hidden state `h_t` and the mean-pooled prompt state `h_mean` (dim `2560`) in one pass (~4.2 GB RAM). Frozen per-task orthogonal low-rank `lm_head` residual banks (`A_k` rank `32`, `max_frob <= 2.8e-7`, SHA-256 verified) condition on `z_t = normalize([normalize(h_t - h_mu_k), 4.0 * normalize(h_mean - m_mu_k)])` with step-factored readout `B_pos[s]` and `h_t` swap regularization (`ht_swap_p=0.50`), eliminating both the `</think>` step-0 branching bottleneck and post-hyphen `h_t` collapse. OOD Base-Passthrough disables all residual banks (`logit_bias=None`) so raw `Spark-X2.6-4B` runs untouched.

- `weight_oscms.py` — `SparkRawActivationServer` (`--pooling none`), `OrthogonalLogitBank` (Dual-State + `B_pos[s]` + `h_mu`/`m_mu` centering), `WeightOSCMS`, and fair `NaiveSharedLogitAdapter`.
- `benchmark_weight_cl.py` — 4-task sequential evaluation (`T0` Base QA/Python + `T1–T3` multi-token runbooks, custom SDK calls, and policy codes) -> outputs `results_phase3_weight_cl.json`.
- `run_spark4b_track_a.py` — Ready-to-run BF16 GPU scaling launcher for `XHToken/Spark-X2.6-4B` (`transformers==4.57.1`).
- `generate_charts.py` — Regenerates all 300-DPI PNG charts under `assets/`.

| Method (0 Extra Prompt Tokens) | T0 (Base) | T1 | T2 | T3 | All-4 Mean | Forgetting (T0–T2) | Extra Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot Base | `100.00%` | `0.00%` | `0.00%` | `0.00%` | `25.00%` | `--` | **`0`** |
| Naive Shared Sequential (Fair Dual-State + `B_pos`) | `0.00%` | `0.00%` | `0.00%` | `100.00%` | `25.00%` | `94.44%` | **`0`** |
| Weight-OS-CMS Phase 3 (`h_t` only) | `100.00%` | `91.67%` | `75.00%` | `33.33%` | `75.00%` | `0.00%` | **`0`** |
| **Weight-OS-CMS Phase 3.5 (Dual-State + `B_pos` + `ht_swap`)** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`0.00%`** | **`0`** |

*All 4 Phase 3.5 gates PASS:* Gate 1 (`0` extra tokens), Gate 2 (`100.00%` T0 retention, `100.00%` OOD Passthrough), Gate 3 (`0.00%` forgetting), Gate 4 (`T3=100.00%`, `All-4=100.00%`, `strict_exact=[100.0, 100.0, 100.0]`, `+75.00 pp` vs. fair Naive Sequential, `+100.00 pp` vs. Zero-Shot on T1–T3). Peak RAM: `4401.6 MB`.

## Quickstart

```powershell
# Phase 1: Hardware check, download, benchmark & CLI
.venv\Scripts\python.exe download_model.py
.venv\Scripts\python.exe train_continual.py
.venv\Scripts\python.exe eval_benchmark.py
.venv\Scripts\python.exe demo_cli.py --smoke-test

# Phase 2: Generative OS-CMS, 15-task overlap stress test & live CLI
.venv\Scripts\python.exe benchmark_generative.py
.venv\Scripts\python.exe stress_test_overlap.py
.venv\Scripts\python.exe demo_gen_cli.py --smoke-test
.venv\Scripts\python.exe demo_gen_cli.py

# Phase 3: Zero-prompt-token Weight-OS-CMS & charts
.venv\Scripts\python.exe benchmark_weight_cl.py
.venv\Scripts\python.exe generate_charts.py

# Optional Track A BF16 GPU scaling (VRAM >= 6 GB or Free RAM >= 10 GB)
.venv\Scripts\python.exe run_spark4b_track_a.py --check-only
```
