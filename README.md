# disease-ner-qlora

Does QLoRA fine-tuning help a small instruction-tuned LLM extract disease mentions? This repo measures it for
Qwen3-4B-Instruct-2507 on the NCBI Disease corpus, on consumer GPUs: the base-model dev runs used an RTX 3050 (6 GB),
and training and everything after it run on an RTX 5050 Laptop GPU (8 GB). See deviation D1 in
[docs/DEVIATIONS.md](docs/DEVIATIONS.md).

**This is not a state-of-the-art attempt.** BERT-family token classifiers reach much higher F1 on this corpus. The
question here is narrower: base model (zero-shot and 3-shot) against the same model after QLoRA, under one
pre-registered protocol.

**Status:** pre-registered, no results yet. See [docs/PLAN.md](docs/PLAN.md) and the
[pre-registration](docs/PREREGISTRATION.md), which was committed before any data download, model output or score, in
commit `6909410ee1031ddedbffa448194ca6515b3a0c70` (2026-11-26).

## Task

The model reads one sentence and returns the disease mentions as a JSON list of exact strings. Scoring is
entity-level micro-F1 on exact span match against the gold BIO spans, with precision, recall and the invalid-output
rate. Unparseable output counts as a failed prediction.

## Pre-run checks (2026-11-26, before any model output)

These come from `scripts/prerun_checks.py`, and the full output is in
[docs/prerun_checks.json](docs/prerun_checks.json). The rules are in pre-registration §2 and Amendments 1–2.

- **Files:** all 7 downloaded files match the git blob hashes at commit `5a266c6`. Their SHA-256 hashes are in
  [data/SHA256SUMS](data/SHA256SUMS).
- **Sentences:** 5,432 / 923 / 940, as expected under Amendment 2. The HF dataset card's 5,433 / 924 / 941 include one
  empty end-of-file example per split.
- **Documents:** 593 / 100 / 100 abstracts, matching the authors' counts. Train has 592 unique PMIDs plus the
  documented duplicate, PMID 8528200.
- **PMID leakage:** none. No PMID appears in more than one split.
- **Gold mentions:** 5,145 / 787 / 960 (6,892 in all), matching the mention counts in Doğan et al. 2014. Sentences
  with no mention: 2,502 / 434 / 401.
- **Identical sentences across splits:** they are reported here, and the splits are not modified.

  | Splits | Distinct | Sentences |
  |---|---|---|
  | train & dev | 5 | `1 1 .`, `2 2 .`, `3 .`, `METHODS .`, `RESULTS .` (section labels and fragments; no disease mention) |
  | train & test | 1 | `Hereditary deficiency of the fifth component of complement in man .` |
  | dev & test | 1 | `5 of embryogenesis .` (fragment; no disease mention) |

  The train and test sentence is the start of the titles of two different papers, part I (PMID 932197, test) and
  part II (PMID 777027, train), cut at "man." by sentence splitting. Its gold label is the same in both splits:
  "Hereditary deficiency of the fifth component of complement".
- **Duplicates within a split:** train has 32 repeated sentences, including the duplicated document, and test has 3.
  This is reported, not changed.
- **Amendment 1:** 1 test sentence also appears in train, so test F1 will also be reported on the remaining 939 test
  sentences as a sensitivity check. The main result stays on the full 940.
- **String-output ceiling (§3):** this is what a perfect answer, the gold strings themselves, scores under the
  mapping rule.

  | Split | Extra FPs | Sentences affected | Max micro-F1 |
  |---|---|---|---|
  | train | 22 | 20 | 0.9979 |
  | dev | 1 | 1 | 0.9994 |
  | test | 9 | 9 | 0.9953 |

  The FPs come from a gold string repeated unlabelled elsewhere in the same sentence. The oracle has no false
  negatives.

## Results

Everything is reported exactly as measured, including failures and deviations. **Test has not been run.**

### Dev: base model (2026-11-26)

Full dev split, 923 sentences, from clean commit `47592fa`, greedy decoding with the pre-registered prompt. Run
summaries are in [docs/runs_dev.json](docs/runs_dev.json).

| System | Precision | Recall | **Micro-F1** | TP / FP / FN | Invalid | Mean s/sentence | Peak VRAM (alloc / reserved) |
|---|---|---|---|---|---|---|---|
| B0 zero-shot | 0.342 | 0.418 | **0.376** | 329 / 632 / 458 | 0 (0.0%) | 0.78 | 2.75 / 2.79 GiB |
| B3 3-shot | 0.312 | 0.437 | **0.364** | 344 / 757 / 443 | 0 (0.0%) | 1.03 | 2.79 / 2.85 GiB |

- **Base comparator** (§5): **B0**, which has the higher dev micro-F1. It is fixed here, before any test run.
- **VRAM:** 5.05 GiB was free at start and 2.33 GiB after loading the model.
- **Where the false positives come from** (descriptive, dev only):

  | Kind of false positive | B0 | B3 |
  |---|---|---|
  | Span that doesn't overlap any gold mention, mostly genes and proteins such as "APC" or "betacatenin" | 440 | 582 |
  | Span that overlaps a gold mention, with the wrong boundary | 95 | 86 |
  | String that matches no tokens in the sentence, e.g. "(APC)" written without the sentence's spaces | 97 | 89 |

- **Sentences with no mention:** of the 434 in dev, B0 answered `[]` to 305 and B3 to 188.

### Dev: hardware check, B0 on the RTX 5050 (2026-12-04)

Descriptive only, decided by the owner in D1. B0 stays the base comparator, and the RTX 3050 numbers above stay the
results of record. Same code and settings; full dev, 923 sentences.

| GPU | Commit | Precision | Recall | Micro-F1 | TP / FP / FN | Invalid | Mean s/sentence | Peak VRAM (alloc / reserved) |
|---|---|---|---|---|---|---|---|---|
| RTX 3050 | `47592fa` | 0.3424 | 0.4180 | 0.3764 | 329 / 632 / 458 | 0 | 0.776 | 2.749 / 2.791 GiB |
| RTX 5050 Laptop | `f1703c9` | 0.3357 | 0.4180 | 0.3724 | 329 / 651 / 458 | 0 | 0.450 | 2.770 / 2.822 GiB |

The number of sentences whose prediction differs between the two GPUs isn't reported yet: it needs the RTX 3050's
per-sentence output, which is kept outside git on the other PC.

### Dev: QLoRA candidates and the selected Q (2026-12-04)

Trained on the train split only, at clean commit `2625732`, on the RTX 5050, with the pre-registered §5 settings
(effective batch 16 as per-device 2 × accumulation 8). One 2-epoch run per learning rate, with a cosine schedule over
the 2 epochs; the adapter after epoch 1 and after epoch 2 are the candidates. Each is scored on the full dev split
with B0's prompt. Summaries are in [docs/runs_dev.json](docs/runs_dev.json) and
[docs/train_runs.json](docs/train_runs.json).

| Candidate | Precision | Recall | **Micro-F1** | TP / FP / FN | Invalid | Mean s/sentence | Peak VRAM (alloc / reserved) |
|---|---|---|---|---|---|---|---|
| lr 1e-4, epoch 1 | 0.8622 | 0.8590 | **0.8606** | 676 / 108 / 111 | 0 (0.0%) | 0.678 | 2.893 / 3.027 GiB |
| lr 1e-4, epoch 2 | 0.8690 | 0.8767 | **0.8729** | 690 / 104 / 97 | 0 (0.0%) | 0.807 | 2.893 / 3.027 GiB |
| lr 2e-4, epoch 1 | 0.8494 | 0.8310 | **0.8401** | 654 / 116 / 133 | 0 (0.0%) | 0.664 | 2.893 / 3.027 GiB |
| lr 2e-4, epoch 2 | 0.8697 | 0.8818 | **0.8757** | 694 / 104 / 93 | 0 (0.0%) | 0.688 | 2.893 / 3.027 GiB |

- **Selected Q** (§5, highest dev micro-F1): **lr 2e-4, epoch 2** (`adapters/lr2e-04-ep2`). No tie-break was needed.
  It is fixed here, before any test run.
- **Training** (RTX 5050):

  | Learning rate | Steps | Wall time | Final mean train loss | Peak VRAM (alloc / reserved) |
  |---|---|---|---|---|
  | 1e-4 | 680 | 8,418 s (epoch 1: 6,502.5 s; epoch 2: 1,915.8 s) | 0.0911 | 3.999 / 8.504 GiB |
  | 2e-4 | 680 | 3,841 s (epoch 1: 1,921.4 s; epoch 2: 1,919.2 s) | 0.0808 | 3.999 / 8.504 GiB |

  Peak reserved VRAM was above the GPU's 7.93 GiB in both runs, so the driver used shared system memory. Epoch 1 at
  lr 1e-4 took about 3.4 times as long as every other epoch. See deviation D2.

## Data

NCBI Disease corpus: R. Islamaj Doğan, R. Leaman, Z. Lu. "NCBI disease corpus: A resource for disease name
recognition and concept normalization." *Journal of Biomedical Informatics* 47 (2014): 1–10.
doi:10.1016/j.jbi.2013.12.006.

- **Files used:** the CoNLL conversion in [spyysalo/ncbi-disease](https://github.com/spyysalo/ncbi-disease), pinned to
  commit `5a266c6fc76fb2b5184cfa397ff0a5ecdb133aec`. SHA-256 hashes are in `data/SHA256SUMS` once downloaded.
- **Licence:** public domain, United States Government Work, per NCBI's
  [Public Domain Notice](https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/disclaimer.html). The same notice
  ships as `original-data/LICENSE` at the pinned commit.
- **Other citations:** the notice also asks for two more works to be cited, which it lists by link:
  - [An improved corpus of disease mentions in PubMed citations](https://aclanthology.org/W12-2411/) (BioNLP 2012);
  - Disease Name Normalization with Pairwise Learning to Rank (PubMed 23969135).
- **Conversion repo:** it has no licence file. Only its data files are downloaded, and none of its code is used.

## Reproduce

These steps are for Windows with an NVIDIA GPU, with git, uv and Python 3.12 available. The data, model weights and
`runs/` aren't in git.

1. **Install and set up the hook:** `uv sync --frozen --all-groups`, then `uv run pre-commit install`.
2. **Get the data:** `uv run python -I scripts/get_data.py`. It downloads from the pinned commit and checks every file
   against its git blob hash. Then `git diff --exit-code data/SHA256SUMS` must show no change.
3. **Download the model once,** from the pinned revision. `infer.py` loads with `HF_HUB_OFFLINE=1`.

   ```text
   set HF_HUB_DISABLE_TELEMETRY=1
   uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B-Instruct-2507', revision='cdbee75f17c01a7cc42f958dc650907174af0554', allow_patterns=['*.json', '*.safetensors', '*.txt'])"
   ```

   The allowed patterns cover the safetensors weights and the config and tokenizer files. No code is downloaded.
4. **Run the checks:** `uv run pytest -q`, then `uv run python -m scripts.prerun_checks`. The second must reproduce
   `docs/prerun_checks.json`.
5. **Run inference:** `uv run python -m ner.infer run <B0|B3|Q> <smoke|dev|test>`. See the docstring in
   `ner/infer.py`. Scored runs need a clean git tree. Outputs are never overwritten, and test needs `--test-once`.
6. **Train and select Q:** `uv run python -m ner.train run --lr 1e-4` and `--lr 2e-4`, then score each of the four
   adapters with `uv run python -m ner.infer run Q dev --adapter adapters/lr<lr>-ep<n>`, then
   `uv run python -m ner.train select`. See the docstring in `ner/train.py`.

## Model

[Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) at revision
`cdbee75f17c01a7cc42f958dc650907174af0554` (Apache-2.0). It is loaded from safetensors only, with
`trust_remote_code=False`, in 4-bit NF4 with bf16 compute.
