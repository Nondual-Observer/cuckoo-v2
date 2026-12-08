# Cuckoo v2: 4-Bit Spherical Build of Qwen3.8-27B

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Release Date:** December 9, 2026  
**Document:** Main Cuckoo v2 Release Article (architecture overview, memory and speed up to 256K, benchmark summary)  
**Technical Articles:** [Compression & SGNE-49](COMPRESSION_EN.md) · [Inference, CAT(0) v2 & MTP](INFERENCE_AND_CAT0_EN.md) · **Container Spec:** [SPH_V35_V40_READER_SPEC.md](../docs/SPH_V35_V40_READER_SPEC.md) · **Русская версия:** [ARTICLE_RU.md](ARTICLE_RU.md)  
**Repositories:** [GitHub: Nondual-Observer/cuckoo-v2](https://github.com/Nondual-Observer/cuckoo-v2) · [Hugging Face: Nondual-Observer/Qwen3.8-27B-DOT-Cuckoo-v2](https://huggingface.co/Nondual-Observer/Qwen3.8-27B-DOT-Cuckoo-v2)  
**Theoretical Foundation (DOT):** *Distinction-Observable Theory* ([Hexagon Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
**Patent Applications (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007.

---

## 1. Introduction

Cuckoo v2 implements second-generation spherical 4-bit compression without external calibration datasets and without fine-tuning on the text core of the hybrid reasoning model Qwen3.8-27B. The first release, [Cuckoo v1](https://github.com/Nondual-Observer/cuckoo-v1) ([DOI: 10.5281/zenodo.24706353](https://doi.org/10.5281/zenodo.24706353)), targeted a 9B model where `<think>...</think>` closure failures are especially acute. Larger 16-bit 27B models get trapped in loops less often, yet conventional 4-bit quantization reintroduces accuracy drops and inflates reasoning length.

The goal of the project is to build a compact quantized model that outperforms standard 4-bit quantization in both quality and speed while staying as close as possible to the 16-bit original.

In this article, we evaluate Cuckoo v2 directly against the post-trained 2-bit model **Bonsai 2.5** against the 16-bit Qwen3.8-27B baseline: both compact builds operate well above standard 4-bit quantization in reasoning quality (while logit fidelity to 16-bit is additionally checked against calibrated 4-bit GGUF builds). The core difference lies in what each build compresses: Bonsai 2.5 compressed static weights down to 2 bits (7.2 GiB) while leaving a 16-bit KV-cache, whereas Cuckoo v2 keeps accurate 4-bit weights without fine-tuning and compresses the context cache together with long-range retrieval.

Paired evaluation against Bonsai 2.5 covers only 600 identical tasks (full Cuckoo v2 coverage spans 773 tasks), so accuracy estimates carry a statistical margin of roughly ±3 pp overall and ±4..8 pp on individual suites. The primary aim of the comparison is to assess overall intelligence, response length, and runtime speed under realistic time and compute budgets.

---

## 2. Architecture and Compression Overview

Cuckoo v2 replaces the standard compression and execution pipeline of the hybrid Qwen3.8-27B model. Instead of conventional block quantization, it uses a custom `.sph` binary container and standalone zero-unpack engines without expanding weights to FP16. The vision encoder is removed during packing to minimize memory footprint.

Cuckoo v2 differs from the baseline and conventional 4-bit builds in four design choices:

1. **Data-free spherical 4-bit weight compression.** Weight matrices are rotated orthogonally and mapped onto a symmetric 4-bit spherical grid (main weights occupy 14.79 GiB including sensitive layers kept in 8 bits). All normalization weights and recurrent memory gates stay in full FP32 to prevent drift across long contexts.
2. **Localized upper-layer reasoning correction.** Forty-nine norm-preserving geodesic rotations are applied in seven upper layers without fine-tuning and without touching the first 56 layers or attention matrices. They trim redundant self-verification and suppress most reasoning loops.
3. **4-bit spherical KV-cache and hyperbolic index.** Compressing the far cache by 3.67x lowers long-context memory consumption, while a two-pole hyperbolic index selects relevant semantic blocks without scanning the entire history linearly.
4. **MTP accelerator and zero-unpack execution.** The 8-bit multi-token prediction module (418 MiB) is preserved, and standalone engines for Apple Silicon (Pure Julia + Metal without MLX, plus Python + MLX) and NVIDIA GPUs (Python + CUDA/Triton) multiply directly on packed weights through the unified [`run_cuckoo_v2.py`](../run_cuckoo_v2.py) CLI.

Full compression math, ablations, and quantization comparisons are detailed in [COMPRESSION_EN.md](COMPRESSION_EN.md); the CAT(0) v2 hyperbolic index, MTP acceleration, and GPU engines are covered in [INFERENCE_AND_CAT0_EN.md](INFERENCE_AND_CAT0_EN.md); the binary layout is specified in [SPH_V35_V40_READER_SPEC.md](../docs/SPH_V35_V40_READER_SPEC.md).

| Release Artifact | Value |
| :--- | :--- |
| Main weights | `Qwen38_27B_v35_148G_SGNE49.sph` (14.79 GiB, 15,884,354,496 B) |
| Main weights SHA-256 | `cdb73b472a0a1426724af86cd3a4818d2842371facc73be33390f43cc349868d` |
| MTP accelerator | `MTP_Qwen38_27B_v35_S255_FP16.sph` (417.8 MiB, 438,052,288 B) |
| MTP SHA-256 | `17756f24672f9ae191a99c55271c9aff676c16a30d1edb97c2a5c3e5028cd7cc` |
| External calibration texts | 0 (no fine-tuning and no external datasets) |

---

## 3. Memory, Cache, and Speed up to 256K

On long documents, local memory and speed become bottlenecked by context-cache growth because most quantized builds compress only the weights and leave the KV-cache in 16 bits. Such models look light on short prompts, but at 64K..128K the cache rapidly fills RAM and slows decoding by several times, and near 256K on a 32 GB laptop forces the system into disk swap.

Cuckoo v2 compresses both the weights and the context cache alongside a hyperbolic block index: prefill stays flat from 4K to 256K (95.7 to 93.1 tok/s, under 3% drop), and across the no-swap 0.5K..128K zone decoding slows roughly 7x less than Bonsai 2.5 (-10.8% vs. -75.1%), remaining interactive all the way to 256K inside 20.4 GiB without swap collapse.

![Speed vs Context up to 256K on Apple M1 Max (EN)](../cards/graph_cuckoo_v2_vs_bonsai_ctx_speed_en.png)

*Fig. 1. Prefill and decode speed from 0.5K to 256K on Apple M1 Max (32 GB, 3-run average): Cuckoo v2 keeps prefill flat to 256K and slows far more gradually on decode, whereas Bonsai 2.5 loses three quarters of its decode speed by 128K and collapses into swap at 256K.*

A clean comparison occurs at **128K**, where both models still fit entirely in RAM without swap: Cuckoo v2 with the 8-bit MTP module uses **18.0 GiB**, sustains **94 tok/s** prefill, and decodes at **22.4 tok/s** median (17.9 tok/s on prose and 24.6 tok/s on math; only 10.8% below its 0.5K rate). At the same 128K depth, Bonsai 2.5 peaks at **19.0 GiB** during prefill (15.2 GiB active in decode), while its decode speed drops 75.1% to **5.2 tok/s** (**4.3x slower** than Cuckoo v2). At **256K**, Cuckoo v2 remains interactive at **15.7 tok/s** median (**93 tok/s** prefill, 20.4 GiB total), while Bonsai 2.5 collapses into swap at **0.01 tok/s** (roughly 70.5 s/token).

| Context | Cuckoo v2: Memory, GiB ↓ | Bonsai 2.5: Memory, GiB ↓ | Cuckoo v2: Decode (Prefill), tok/s ↑ | Bonsai 2.5: Decode (Prefill), tok/s ↑ |
| :---: | ---: | ---: | :---: | :---: |
| 4K | 15.7 | 7.5 *(8.6)* | **24.8** (96) | 19.5 (123) |
| 64K | 16.8 | 11.2 *(13.5)* | **22.5** (94) | 10.1 (72) |
| 128K | 18.0 | 15.2 *(19.0)* | **22.4** (94) | 5.2 (36) |
| 256K | **20.4** *(no net swap growth)* | 23.2 *(30.0, swap)* | **15.7** (93) | 0.01 (3.5) |

*Measurement setup: single Apple M1 Max (32 GB), batch size 1, 3-run average on an incompressible non-repeating token stream; Cuckoo v2 on the primary Pure Julia + Metal engine with MTP ([`audit_cuckoo2_julia_incompressible_256k.json`](../benchmarks/audit_cuckoo2_julia_incompressible_256k.json)), Bonsai 2.5 on MLX (2-bit, FP16 KV; peak prefill memory in parentheses, recorded in [`METRICS_CERTIFICATE.json`](../verification/METRICS_CERTIFICATE.json)). The 16-bit baseline requires roughly 67 GiB at 256K. On math prompts, Cuckoo v2 decode averages 27.2 tok/s at 4K, 24.6 tok/s at 128K, and 17.2 tok/s at 256K; Python + MLX (up to 19.8 tok/s) and NVIDIA CUDA/Triton (with batching) engines are also included.*

### 3.1. Dispersed Fact Retrieval at 65K and 229K

A fast long-context index only helps if it does not miss scattered facts. We tested real multi-document prose containing five dispersed numerical constants, one chronological overwrite, a distractor, and a final arithmetic calculation:

- **At 65K tokens:** Cuckoo v2 retrieves all **5/5** facts and produces the exact answer in **12.1 min** (16.9 GiB memory, 26 tok/s decode). Bonsai 2.5 also scores 5/5 but takes **23.6 min** (nearly twice as long, with 17.4 GB swap and 4.1 tok/s decode), whereas the coordinate min-max Quest index [Tang et al., 2024] fails the same check (**0/5**).
- **At 229K tokens:** Cuckoo v2 again passes **5/5** with the exact answer, staying within 19.9 GiB memory at 23 tok/s decode.

*Benchmark log and ablations: [`cat0_v2_multi_needle_65k_229k_report.json`](../benchmarks/cat0_v2_multi_needle_65k_229k_report.json), Apple M1 Max (32 GB).*

---

## 4. Compression Quality and Benchmark Comparison

### 4.1. Logit Fidelity to the 16-Bit Original

Before running reasoning suites, we measured output closeness to the 16-bit original via Kullback-Leibler divergence (KLD) and Top-1 token agreement: this check directly quantifies how much quantization perturbs the base probability distribution prior to long generation. Without external texts, Cuckoo v2 stays **37% closer** to 16-bit than the calibrated 4-bit `UD-Q4_K_S` build, and turning on the 4-bit KV-cache leaves the distribution virtually unchanged.

| Build (Qwen3.8-27B) | Calibration | Weights, GB ↓ | KLD vs. 16-bit ↓ | Top-1, % ↑ |
| :--- | :--- | ---: | ---: | ---: |
| 16-bit (BF16) | original | 51 | 0.0000 | 100 |
| **Cuckoo v2 (4-bit, dense KV)** | **no external texts** | **16** | **0.0065** | **97.2** |
| **Cuckoo v2 (4-bit + 4-bit KV)** | **no external texts** | **16** | **0.0067** | **97.2** |
| UD-Q4_K_S (GGUF 4-bit) *(StillDeadcode)* | imatrix (external corpus) | 15 | 0.0106 | n/a |
| UD-IQ4_XS (GGUF 4-bit) *(StillDeadcode)* | imatrix (external corpus) | 14 | 0.0150 | n/a |
| Bonsai 2.5 (2-bit QAT) | QAT post-training | 8 | n/a *(QAT)* | n/a *(QAT)* |

*Setup: public 12-document StillDeadcode slice (43,897 positions, documents up to 15.8K); reports [`v35_s1_kld12_dense.json`](../benchmarks/v35_s1_kld12_dense.json), [`v35_s1_kld12_k4v4_rope192_s63.json`](../benchmarks/v35_s1_kld12_k4v4_rope192_s63.json), and the public StillDeadcode summary. Weight sizes are rounded to whole GB.*

### 4.2. Accuracy and Response Length

Across 600 identical tasks spanning four domains (long-document reasoning, strict instructions, PhD science, and competitive coding), Cuckoo v2 without fine-tuning holds weighted accuracy parity with both the 16-bit original and post-trained 2-bit Bonsai 2.5: all three builds lie within **±1 pp**, well inside the sampling margin of error.

![Paired Accuracy across 4 Benchmarks and 600-Task Total (EN)](../cards/card_cuckoo_v2_vs_bonsai_scores_en.png)

*Fig. 2. Accuracy on 600 identical tasks and weighted total: data-free Cuckoo v2 (83.0%, 498/600) matches 16-bit (83.0%) and maintains parity with post-trained Bonsai 2.5 (82.2%, 493/600).*

A second practical metric for reasoning models is response length: extra thousands of self-verification tokens directly slow down work and consume context. At equal accuracy, Cuckoo v2 answers shorter than Bonsai 2.5 across all four domains: roughly **23% shorter** overall (ranging from -13% to -31%) and **26% shorter** on cleanly completed responses without cutoffs. On instruction-following and science tasks, Cuckoo v2 is even shorter than the 16-bit original (7.5k vs. 8.3k on IFBench and 14.2k vs. 17.4k on GPQA from public 16-bit traces).

![Paired Response Length across 600 Tasks and Total (EN)](../cards/card_cuckoo_v2_vs_bonsai_response_length_en.png)

*Fig. 3. Average generation length on the same 600 tasks (muted top segment isolates tokens spent on cutoffs) and weighted total: 9.2k vs. 12.1k tokens per task.*

*Evaluation setup: official Qwen3.8-27B passport profile ($T = 1$, zero presence penalty, unconstrained `<think>`, external tools disabled; unclosed `<think>` traces scored strictly as 0). Exact certified metrics are stored in [`METRICS_CERTIFICATE.json`](../verification/METRICS_CERTIFICATE.json).*

### 4.3. Full Suites (773 Tasks) and Reasoning Stability

Across the full suites of all four benchmarks (773 tasks: LiveCodeBench v6 [Jain et al., 2024], GPQA Diamond [Rein et al., 2023], AllenAI IFBench [Pyatkin et al., 2025], and AA-LCR v1.1 [Artificial Analysis, 2025]), Cuckoo v2 preserves the same parity with 16-bit and Bonsai 2.5. Out of 773 tasks, 758 closed cleanly; genuine pre-`</think>` loops occurred in only **2 of 773 traces (0.26%)** (one on GPQA, one on IFBench), while the other 13 unfinished traces were productive long reasoning attempts reaching the 81K ceiling without looping. On the 600 paired tasks, total unfinished counts match between Cuckoo v2 and Bonsai 2.5 (8 of 600 each, or 1.3%), with fewer unfinished traces for Cuckoo v2 on the harder GPQA and LiveCodeBench v6 suites (5 vs. 7). Further reducing these residual repetition loops remains an active focus for upcoming releases.

*Individual per-benchmark cards and JSON reports are included in the repository: [LiveCodeBench v6](../cards/card_cuckoo_v2_b02_livecodebench_v6_80k_en.png) ([report](../benchmarks/v35_livecodebench_v6_175_FINAL_report.json)), [GPQA Diamond](../cards/card_cuckoo_v2_b01_gpqa_diamond_81k_en.png) ([report](../benchmarks/v35_81k_gpqa_diamond_198_FINAL_report.json)), [AllenAI IFBench](../cards/card_cuckoo_v2_b04_ifbench_81k_en.png) ([report](../benchmarks/v35_81k_ifbench_300_FINAL_report.json)), and [AA-LCR v1.1](../cards/card_cuckoo_v2_b05_aalcr_128k_en.png) ([report](../benchmarks/v35_aalcr_100_128k_report.json)).*

---

## 5. Limitations and Conclusion

Four limitations apply to these results:

1. **Single-run finite sample.** Evaluation ran once per task (600 paired tasks, 773 full coverage), so differences of 1..3 tasks represent parity rather than proven intelligence separation.
2. **Residual loops.** Upper-layer rotations curb repetition loops but do not eliminate them completely (0.26% across the full 773-task run).
3. **Text-only weights.** The model runs text only (the vision encoder is excluded during packing).
4. **Custom `.sph` container.** Standard GGUF and vLLM loaders do not read `.sph` directly; use the repository's standalone engines (`run_cuckoo_v2.py`) or [SPH_V35_V40_READER_SPEC.md](../docs/SPH_V35_V40_READER_SPEC.md).

**Conclusion.** Cuckoo v2 meets its target: without fine-tuning or external datasets, a 4-bit build of Qwen3.8-27B stays 37% closer to 16-bit logits than calibrated 4-bit GGUF, matches 16-bit and 2-bit Bonsai 2.5 accuracy within ±1 pp, shortens responses by roughly 23% on average, and runs 4.3x faster than Bonsai 2.5 at 128K (22.4 vs. 5.2 tok/s, 3-run average) while keeping 256K interactive inside 20.4 GiB.

### Verification and License

- Offline verification of checksums, links, and the 773-task certificate on CPU (0 GPU): `python3 verification/verify_repo_integrity.py` and `python3 verification/verify_paley2_hadamard_and_gates_cpu.py`
- License: **Cuckoo Non-Commercial Research License v1.0** ([`LICENSE`](../LICENSE)). **No patent license is granted for commercial use.**

### References

Technical references on quantization methods, Paley matrices, KV compression, CAT(0) indexing, and speculative decoding are listed in [COMPRESSION_EN.md](COMPRESSION_EN.md) and [INFERENCE_AND_CAT0_EN.md](INFERENCE_AND_CAT0_EN.md).

1. Qwen Team. *Qwen3.8-27B Model Card and Weights* ([Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Apache-2.0, Hugging Face, 2026).
2. I. M. Zhuk. *Distinction-Observable Theory (DOT), Parts I and II*. [Hexagon Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643), 2026.
3. I. M. Zhuk. *Cuckoo v1: 4-Bit Spherical Model on Qwen3.5-9B*. [GitHub](https://github.com/Nondual-Observer/cuckoo-v1) · [DOI: 10.5281/zenodo.24706353](https://doi.org/10.5281/zenodo.24706353), 2026.
4. J. Tang et al. (2024). *Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference*. ICML 2024. [arXiv:2406.10774](https://arxiv.org/abs/2406.10774).
5. N. Jain et al. (2024). *LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code*. [arXiv:2403.07974](https://arxiv.org/abs/2403.07974).
6. D. Rein et al. (2023). *GPQA: A Graduate-Level Google-Proof Q&A Benchmark*. [arXiv:2311.12022](https://arxiv.org/abs/2311.12022).
7. V. Pyatkin et al. (AllenAI, 2025). *Generalizing Verifiable Instruction Following (IFBench)*. NeurIPS 2025. [arXiv:2507.02833](https://arxiv.org/abs/2507.02833).
8. Artificial Analysis (2025). *AA-LCR v1.1: Long Context Reasoning Benchmark* ([ArtificialAnalysis/AA-LCR](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR), Hugging Face).
