# Datasets, Base Model, and Licensing

## License Scope (Cuckoo Non-Commercial Research License v1.0)
The [Cuckoo Non-Commercial Research License v1.0](LICENSE) applies to all original engine code (`engine/`, `codec/`, `verification/`), documentation and release articles (`README*.md`, `article/`, `docs/`), visualization cards (`cards/`), and benchmark audit reports (`benchmarks/`) produced by the author (**No patent license is granted for commercial use.**).

## Base Model
- **Model:** Qwen/Qwen3.8-27B by the Qwen Team (Alibaba Cloud), originally licensed under **Apache-2.0**. Raw 16-bit weights are not redistributed here; the quantized Cuckoo v2 weights are hosted on Hugging Face ([Nondual-Observer/Qwen3.8-27B-DOT-Cuckoo-v2](https://huggingface.co/Nondual-Observer/Qwen3.8-27B-DOT-Cuckoo-v2)).

## Evaluated Public Benchmarks

| Benchmark | N | Upstream Source | Upstream License |
| :--- | :---: | :--- | :--- |
| **LiveCodeBench v6** (competitive code, 81.9K) | 175 | livecodebench/code_generation_lite (v6) | MIT License |
| **GPQA Diamond** (PhD science, 81.9K) | 198 | idavidrein/gpqa | CC BY 4.0 |
| **AllenAI IFBench** (verifiable instructions, 81.9K) | 300 | allenai/IFBench | Apache-2.0 / ODC-BY |
| **AA-LCR v1.1** (long-context reasoning, 88K to 122K) | 100 | Artificial Analysis AA-LCR | Apache-2.0 |
| **StillDeadcode** (KLD / Top-1 logit parity) | 12 docs (43,897 pos.) | Multi-domain public text & code benchmark | Public research corpora |
