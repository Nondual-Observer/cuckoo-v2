# Cuckoo v2 (Qwen/Qwen3.8-27B)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Qwen3.8-27B-DOT-Cuckoo-v2) [![Zenodo Compression](https://zenodo.org/badge/DOI/10.5281/zenodo.24959653.svg)](https://doi.org/10.5281/zenodo.24959653) [![Zenodo CAT(0)](https://zenodo.org/badge/DOI/10.5281/zenodo.24959721.svg)](https://doi.org/10.5281/zenodo.24959721) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Сжатие и SGNE-49 (RU)](article/COMPRESSION_RU.md)** · **[Инференс и CAT(0) (RU)](article/INFERENCE_AND_CAT0_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Спецификация `.sph`](docs/SPH_V35_V40_READER_SPEC.md)** · **[Датасеты и лицензии](DATASETS_AND_LICENSES.md)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Базовая модель:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0)  
> **Веса:** [Hugging Face](https://huggingface.co/Nondual-Observer/Qwen3.8-27B-DOT-Cuckoo-v2) · **Препринты релиза (Zenodo):** [Сжатие весов и KV: 10.5281/zenodo.24959653](https://doi.org/10.5281/zenodo.24959653) · [Индекс CAT(0) и префилл: 10.5281/zenodo.24959721](https://doi.org/10.5281/zenodo.24959721)  
> **Теория (ТНР):** [Том I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Том II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Предыдущие релизы:** [Cuckoo v1 (Qwen3.5-9B)](https://github.com/Nondual-Observer/cuckoo-v1) ([DOI: 10.5281/zenodo.24706353](https://doi.org/10.5281/zenodo.24706353)) · SGNE-CC ([v1](https://doi.org/10.5281/zenodo.24235218) · [v2](https://doi.org/10.5281/zenodo.24398165))  
> **Лицензия:** Cuckoo Non-Commercial Research License v1.0 ([`LICENSE`](LICENSE)). **No patent license is granted for commercial use.**  
> **Патентные заявки РФ (ФИПС):** № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007.

Cuckoo v2 представляет второе поколение сферического 4-битного сжатия текстового ядра Qwen3.8-27B без дообучения и без внешних датасетов: 4-битные веса (14,79 ГиБ), 4-битный сферический KV-кэш (в 3,67 раза компактнее FP16), двухполюсный гиперболический индекс CAT(0) v2, 49 локальных поворотов SGNE-49 в верхних слоях и 8-битный ускоритель MTP (417,8 МиБ). Подробное описание опубликовано в [основной статье релиза](article/ARTICLE_RU.md), а также в технических статьях по [сферическому сжатию и SGNE-49](article/COMPRESSION_RU.md) и по [инференсу, CAT(0) v2 и MTP](article/INFERENCE_AND_CAT0_RU.md).

![Спецификации моделей: 16-bit, Bonsai 2.5 и Cuckoo v2](cards/card_cuckoo_v2_01_specs_3way_ru.png)

- **Память и скорость на Apple M1 Max (32 ГБ, среднее по 3 прогонам):** на 128K занимает 18,0 ГиБ при префилле 94 ток/с и декоде 22,4 ток/с (в 4,3 раза быстрее Bonsai 2.5 с 5,2 ток/с; просадка декода от 0,5K до 128K примерно в 7 раз слабее); кроме того, Cuckoo v2 комфортно работает на 32 ГБ и на полном контексте 256K (20,4 ГиБ), где Bonsai 2.5 с 16-битным кэшем уже не помещается в память; многоигольная проверка пройдена 5/5 на 65K и 229K.

![Скорость от контекста до 128K на Apple M1 Max (RU)](cards/graph_cuckoo_v2_vs_bonsai_ctx_speed_ru.png)

- **Качество и длина ответа:** KLD к 16-bit 0,0067 (Top-1 97,2%, на 37% ближе к оригиналу, чем калиброванная 4-битная `UD-Q4_K_S`); паритет по точности с 16-bit и 2-битной Bonsai 2.5 в пределах ±1 п.п. на 600 парных задачах при сокращении длины ответа примерно на 23% (-13%..-31%); реальные петли до `</think>` на 773 задачах: 2/773 (0,26%).

![Точность на 4 парных бенчмарках и взвешенный итог на 600 задачах (RU)](cards/card_cuckoo_v2_vs_bonsai_scores_ru.png)

## Сводка бенчмарков (600 парных задач)

| Бенчмарк | Задач | 16-bit | Bonsai 2.5 (2-bit) | **Cuckoo v2 (4-bit)** | Короче |
| :--- | :---: | :---: | :---: | :---: | :---: |
| AA-LCR v1.1 (107K) | 100 | 78% | 83% (3,5k) | **80% (2,8k)** | **-19%** |
| AllenAI IFBench (0,1K) | 300 | 81% | 79% (8,6k) | **81% (7,5k)** | **-13%** |
| GPQA Diamond (0,3K) | 111 | 90% | 86% (20,3k) | **88% (14,2k)** | **-30%** |
| LiveCodeBench v6 (0,7K) | 89 | 88% | 89% (23,3k) | **87% (16,1k)** | **-31%** |
| **Итог взвешенный** | **600** | **83,0%** | **82,2% (12,1k)** | **83,0% (9,2k)** | **-23,6%** |

*Паспортный режим Qwen3.8-27B (T = 1, нулевой штраф за повторы, без обрезки `<think>`, без инструментов; незакрытые `<think>` строго в 0; сертификат [`METRICS_CERTIFICATE.json`](verification/METRICS_CERTIFICATE.json)).*

## Итог для локальной работы

На обычном ноутбуке MacBook с 32 ГБ памяти исходная 16-битная модель не помещается в ОЗУ, а 2-битная сборка с несжатым 16-битным KV-кэшем теряет три четверти скорости декодирования уже к 128K (5,2 ток/с), а дальше перестаёт помещаться в 32 ГБ. В Cuckoo v2 без дообучения сжаты и веса, и сам контекстный кэш вместе с гиперболическим индексом: на том же MacBook можно загрузить крупную кодовую базу или пачку документов на 64K..128K токенов и работать интерактивно на скорости 22,5..22,4 ток/с в 16,8..18,0 ГиБ памяти (а при необходимости комфортно работать на 32 ГБ и вплоть до полного окна 256K в 20,4 ГиБ), сохраняя точность уровня 16-bit при ответах почти на четверть короче (например, поиск и расчёт по пяти разбросанным фактам в тексте на 65K токенов занимает 12,1 мин вместо 23,6 мин у Bonsai 2.5).

## Файлы весов

| Файл | Назначение | Точный размер | SHA-256 |
| :--- | :--- | ---: | :--- |
| `Qwen38_27B_v35_148G_SGNE49.sph` | Основные 4,25-битные веса | 14,79 ГиБ (15 884 354 496 Б) | `cdb73b472a0a1426724af86cd3a4818d2842371facc73be33390f43cc349868d` |
| `MTP_Qwen38_27B_v35_S255_FP16.sph` | Ускоритель MTP (обязателен в Julia, опционален в MLX/CUDA) | 417,8 МиБ (438 052 288 Б) | `17756f24672f9ae191a99c55271c9aff676c16a30d1edb97c2a5c3e5028cd7cc` |

## Движки и быстрый старт

- **Julia + Metal (кастомные MSL-ядра, основной для Mac, без Python/MLX):** Apple Silicon от 24..32 ГБ RAM, Julia 1.10+ ([`Project.toml`](engine/julia_metal/Project.toml); оркестрация на Julia + встроенные MSL-ядра + автономные unit-тесты), полный 256K в 20,4 ГиБ (15,7..25,2 ток/с, среднее по 3 прогонам).
- **Python + MLX:** Apple Silicon от 24..32 ГБ RAM, `pip install -r requirements-mlx.txt`, кастомные Metal-ядра и 4-битный KV.
- **Python + CUDA / Triton:** NVIDIA SM80+ от 24 ГБ VRAM (Linux), `pip install -r requirements-cuda.txt`, Triton `W4A16`, `CUDAGraph` и батчинг B = 12..64.

```bash
# 1. Автономная проверка репозитория, SHA-256 и CPU-гейтов (0 GPU)
python3 verification/verify_repo_integrity.py
python3 verification/verify_paley2_hadamard_and_gates_cpu.py
python3 run_cuckoo_v2.py --self-gate

# 1b. Автономные unit-тесты MSL-ядер Julia + Metal без весов (Apple Silicon)
julia --project=engine/julia_metal -e 'using Pkg; Pkg.instantiate()'
julia --project=engine/julia_metal engine/julia_metal/test/runtests.jl

# 2. Загрузка весов и токенизатора с Hugging Face
huggingface-cli download Nondual-Observer/Qwen3.8-27B-DOT-Cuckoo-v2 --local-dir ./weights

# 3a. Apple Silicon (Julia + Metal/MSL, основной быстрый режим)
julia --project=engine/julia_metal -e 'using Pkg; Pkg.instantiate()'
python3 run_cuckoo_v2.py --backend julia \
  --sph ./weights/Qwen38_27B_v35_148G_SGNE49.sph \
  --mtp ./weights/MTP_Qwen38_27B_v35_S255_FP16.sph \
  --tokenizer ./weights/tokenizer.json \
  --prompt "Вычисли 17 * 23 и кратко поясни."

# 3b. Apple Silicon (Python + MLX) или NVIDIA GPU (замените --backend mlx на cuda)
python3 run_cuckoo_v2.py --backend mlx --kv-mode k4v4_s63 \
  --sph ./weights/Qwen38_27B_v35_148G_SGNE49.sph \
  --mtp ./weights/MTP_Qwen38_27B_v35_S255_FP16.sph \
  --tokenizer ./weights/tokenizer.json \
  --prompt "Вычисли 17 * 23 и кратко поясни."
```

Для диалогового режима добавьте `--interactive`. Прямой запуск потокового Julia-воркера без Python: `julia --project=engine/julia_metal engine/julia_metal/cuckoo_27b_chat_worker.jl --sph=./weights/Qwen38_27B_v35_148G_SGNE49.sph --mtp=./weights/MTP_Qwen38_27B_v35_S255_FP16.sph --init-seq=16384`. Локальный OpenAI/Ollama API-сервер (tool calls, потоковый SSE): `python3 engine/cuckoo_v2_server.py --sph ./weights/Qwen38_27B_v35_148G_SGNE49.sph --mtp ./weights/MTP_Qwen38_27B_v35_S255_FP16.sph --tokenizer ./weights/tokenizer.json --port 8000`.

## Содержимое репозитория

- `article/`: основная статья релиза ([RU](article/ARTICLE_RU.md), [EN](article/ARTICLE_EN.md)) и две технические статьи: сжатие и SGNE-49 ([RU](article/COMPRESSION_RU.md), [EN](article/COMPRESSION_EN.md)), инференс и CAT(0) v2 ([RU](article/INFERENCE_AND_CAT0_RU.md), [EN](article/INFERENCE_AND_CAT0_EN.md)).
- `run_cuckoo_v2.py` и `requirements-*.txt`: единый CLI для всех трёх бэкендов (`julia`, `mlx`, `cuda`).
- `engine/` и `codec/`: автономные движки (Julia + Metal/MSL, Python + MLX, Python + CUDA/Triton) и библиотека преобразований Пэли II.
- `cards/`, `benchmarks/`, `docs/`, `verification/`: 16 карточек и графиков (RU/EN), JSON-отчёты, [спецификация `.sph`](docs/SPH_V35_V40_READER_SPEC.md) и CPU-проверки.

## Цитирование

```bibtex
@misc{zhuk2026cuckoov2,
  author       = {Zhuk, Igor M.},
  title        = {Cuckoo v2: Data-Free 4-Bit Spherical Weight, RoPE-Split KV-Cache, and Hyperbolic CAT(0) Compression for Qwen3.8-27B},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24959653},
  url          = {https://github.com/Nondual-Observer/cuckoo-v2}
}
```

## Поддержка исследования

Проект развивается как независимое открытое исследование. Поддержка идёт на вычислительные ресурсы и дальнейшую работу по сферическому сжатию, длинноконтекстному инференсу и открытым проверкам.

| Валюта | Сеть | Адрес |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## Лицензия и патентное уведомление

Код движка, формат `.sph` и сжатые веса распространяются по лицензии **Cuckoo Non-Commercial Research License v1.0** ([`LICENSE`](LICENSE)) исключительно для некоммерческих исследований и личной оценки. **No patent license is granted for commercial use.** Приоритет защищён патентными заявками РФ (ФИПС) № 2026137954, № 2026137952, № 2026138012, № 2026138010 и № 2026138007. Уведомление об исходной базовой модели `Qwen3.5 / Qwen3.8` (Alibaba Cloud, Apache-2.0) сохранено согласно разделу 4.
