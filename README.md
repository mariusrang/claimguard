# ClaimGuard

Evidence-based claim verification with abstention.
NLP final project, topic 2: *Fact Verification with Evidence Retrieval*.

[![CI](https://github.com/mariusrang/claimguard/actions/workflows/ci.yml/badge.svg)](https://github.com/mariusrang/claimguard/actions/workflows/ci.yml) ![tests](https://img.shields.io/badge/tests-97%20passing-brightgreen) ![coverage](https://img.shields.io/badge/coverage-85%25-green) ![docstrings](https://img.shields.io/badge/docstrings-100%25-green) ![mypy](https://img.shields.io/badge/mypy-clean-blue) ![python](https://img.shields.io/badge/python-3.10%2B%20(lock%3A%203.11)-blue) ![license](https://img.shields.io/badge/license-MIT-lightgrey) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mariusrang/claimguard/blob/main/notebooks/01_colab_run_all.ipynb)

Report: [`report.pdf`](report.pdf): 10 pages of main text, then references and appendix, which the
guidelines leave out of the 5 to 10 page limit. Video: sent by email.

**Live demo:** https://claimguard-330747217556.europe-west1.run.app (the full system of the
report on Google Cloud Run, CPU only: the first visit after a pause takes up to a minute while
the models load, then a few seconds per claim).

**At a glance** (SciFact test, 300 claims):

| Macro-F1, 3 seeds | Macro-F1 on abstracts never seen in training (123 claims) | Time per claim |
| --- | --- | --- |
| **0.693 ± 0.012** | **0.607** [0.511, 0.690], zero-shot NLI 0.595 | 0.42 s on a T4 GPU, 5.9 s on a laptop CPU |

The second number is the honest estimate for new documents: 59% of the test claims cite an
abstract that a training claim also cites, and most of the fine-tuning gain is on those claims.

After the hand-in, a sentence picker fine-tuned on SciFact and a verifier retrained with it give
**0.714 ± 0.011** (5 seeds) and **0.676 ± 0.023** on unseen abstracts, and an official SciFact
abstract-level F1 of **0.611**, next to 0.597 for ParagraphJoint trained on SciFact only: see
[session 7](#after-the-hand-in-session-7-21-22-december).

**Contents:** [Overview](#overview) · [Installation](#installation) · [Dataset](#dataset) ·
[Model Architecture](#model-architecture) · [Training](#training) · [Evaluation](#evaluation)
([main results](#main-results-scifact-test-300-claims), [session 7](#after-the-hand-in-session-7-21-22-december),
[error analysis](#error-analysis)) · [Demo](#demo) ([MCP](#mcp-server-use-claimguard-inside-claude)) ·
[Docker](#docker) ([live demo](#live-demo-on-google-cloud-run)) · [Project Structure](#project-structure) ·
[Future Work](#future-work) · [References](#references)

## Overview

Language models write fluent text that is sometimes wrong, and a reader cannot tell which
sentences the sources back. ClaimGuard takes a claim, or a whole answer written by an LLM, and
searches for evidence in a set of documents. For each claim it says whether the claim is
**SUPPORTED**, **REFUTED** or **NEI** (not enough information), and shows the evidence passage
and a confidence. When it should not decide, it says so: **UNSURE** when the confidence is low or
when a number of the claim is missing from the passage, and **CONFLICT** when two passages
disagree.

The system is a pipeline whose stages are evaluated one by one:

1. first-stage retrieval: BM25, dense, or a hybrid of the two with Reciprocal Rank Fusion;
2. reranking and sentence selection with a cross-encoder;
3. verification with a DeBERTa-v3 model fine-tuned on SciFact;
4. a decision step: combining the passages, calibrating with a temperature, abstaining below a
   threshold, and the quantity and conflict checks.

The project is diagnostic: its goal is to find which stage limits the pipeline. Oracle conditions
change one thing at a time, every setting is chosen on dev, and every comparison is paired and
tested. Some conclusions of my first draft did not survive this treatment, and the report says so:

- combining passages gives no measurable gain over reading only the best one;
- most errors are not sentence-selection errors.

The system is also deployable: a Gradio demo, a Docker image, and an MCP server through which
Claude can call the verifier as a tool. Every verdict is written to an audit log.

ClaimGuard measures **faithfulness to the documents**, not truth. If a document is wrong, a claim
that repeats it is SUPPORTED. No commercial API is used; pre-trained open models are only
starting points.

## Installation

Requirements: Python 3.10 or later, and a CUDA GPU for training (a free Kaggle T4 is enough).
Everything else runs on CPU.

```bash
git clone https://github.com/mariusrang/claimguard.git && cd claimguard
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
make install          # pip install -r requirements-dev.txt && pip install -e .
make test             # 97 tests, no download needed
```

Exact versions on which the tests pass (Python 3.11, the version of the Docker image):

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # or your GPU build
pip install -r requirements-lock.txt && pip install --no-deps -e .
```

To get the full system (my fine-tuned verifier, about 740 MB), run `make weights`. It downloads
the checkpoint from the Hugging Face hub ([mariusrang/claimguard-verifier](https://huggingface.co/mariusrang/claimguard-verifier)) and checks its SHA-256 against `models/verifier.sha256`.
To try the demo without downloading any model, run `make demo-offline`.

## Dataset

| Dataset | Source | Use | Size |
| --- | --- | --- | --- |
| SciFact | Wadden et al., 2020 (AllenAI release) | main benchmark | 5,183 abstracts; 1,109 labelled claims |
| Climate-FEVER | Diggelmann et al., 2020 | other domain; conflict test | 1,535 claims × 5 evidence sentences |
| VitaminC | Schuster et al., 2021 (hub: `tals/vitaminc`) | numeric contrast pairs | test split, pairs with a quantity and a unit |
| Numeric contrast v2 (Climate-FEVER part) | `src/claimguard/contrast.py`, checked by hand | quantity edits | 39 pairs; only 6 survive the hand check, so no score is reported |
| French bank set | `data/french_bank/` | French + numbers | 60 claims, 20 per label |
| HoVer | Jiang et al., 2020 | multi-hop extension | 600 dev claims sampled |
| LLM-AggreFact | Tang et al., 2024 | sentences written by LLMs | 100 claims per sub-dataset |

```bash
make data    # download (sha256 checked) -> preprocess -> contrast set; same as python src/preprocessing.py
```

**Preprocessing.** The official SciFact test labels are hidden. I therefore use the official dev
set (300 claims) as my **test** set, and split the official train set 85/15 into train and dev,
stratified by label (seed 13). A claim is SUPPORTED or REFUTED if it has gold evidence with that
label, NEI otherwise. Abstracts come already split into sentences.

| Split | Claims | SUPPORTED | REFUTED | NEI |
| --- | --- | --- | --- | --- |
| train | 687 | 282 | 147 | 258 |
| dev | 122 | 50 | 26 | 46 |
| test (official dev) | 300 | 124 | 64 | 112 |

`notebooks/exploration.ipynb` gives the statistics: claim length, number of rationale sentences,
how often claims contain numbers and negations, and the train/test overlap.

**About the French set.** The documents and claims were first drafted with an AI assistant and
then reviewed (`data/french_bank/README.md`). The set is small, and it only shows that the
pipeline runs on French text.

## Model Architecture

![ClaimGuard pipeline](results/figures/architecture.png)

What I wrote and what comes from a library. No copied implementation and no hosted API: the
libraries give pre-trained weights and basic tensor operations; the methods around them are in
this repository.

| Step | Written by me | From a library | File |
| --- | --- | --- | --- |
| Lexical retrieval | BM25 Okapi: tokenizer, inverted index, scoring | numpy only | `src/claimguard/retrieval/bm25.py`, `text.py` |
| Dense retrieval | pooling, normalisation, exact cosine search, cached index | `BAAI/bge-small-en-v1.5` weights (transformers) | `retrieval/dense.py` |
| Hybrid | Reciprocal Rank Fusion (k = 60) | none | `retrieval/hybrid.py` |
| Reranking + sentence selection | scoring loop, choice of the 3 sentences per passage | `cross-encoder/ms-marco-MiniLM-L-6-v2` weights (transformers) | `retrieval/rerank.py` |
| Verifier (184M) | training loop (AdamW, warmup, mixed precision, dev selection), training pairs | DeBERTa-v3-base weights from `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (transformers) | `verify/nli.py`, `verify/train.py` |
| Decision | aggregation (mean / most decisive / noisy-OR), temperature fitting, threshold | scipy `minimize_scalar` for the temperature | `aggregate.py`, `calibrate.py` |
| Checks | quantity check (bounds, rounding), conflict check | none | `guards.py` |
| Statistics | McNemar, paired bootstrap, permutation test, Holm | scipy `binomtest` | `stats.py`, `metrics.py`, `scripts/final_review.py` (Holm) |
| Delivery | Gradio app, MCP tools, audit log, Docker image | Gradio, MCP SDK | `app.py`, `mcp_server.py`, `audit.py`, `Dockerfile` |

**Tuning.** Everything is chosen on dev only:

- learning rate × epochs, 6 runs, in `results/sweep.json`;
- k, the aggregation and the temperature, for each (k, aggregation), in `results/calibration.json`;
- the abstention threshold.

The best training setting beat the default by 0.003 on dev, which is less than the seed noise, so I
kept the default (2e-5, 5 epochs, batch 16). For the main system, dev picked k = 3, noisy-OR,
T = 2.42 and a threshold of 0.5.

## Training

```bash
make weights                                     # or train it yourself:
python src/training.py                           # one seed  (= scripts/train_verifier.py)
python src/training.py --all-seeds               # the 3 seeds of the report
python src/training.py --sweep                   # learning rate x epochs on dev
```

The training loop is in `src/claimguard/verify/train.py`. It uses AdamW, a linear warm-up and
decay, and gradient clipping, and keeps the best epoch on dev macro-F1. One run takes about 4
minutes on a T4.

All the GPU results come from Kaggle notebooks (T4, unattended):

- notebook 03: the main run;
- notebooks 04 and 05: reruns and session 3;
- notebook 06: multi-hop;
- notebook 07: session 5;
- notebook 08: LLM judge latency;
- notebook 09: session 6, the checks asked by the second review.

`notebooks/01_colab_run_all.ipynb` is the same pipeline for Colab. It was not used for any result.

## Evaluation

```bash
python src/evaluation.py retrieval   --config configs/config.yaml   # = scripts/evaluate.py
python src/evaluation.py calibration --config configs/config.yaml   # every choice made on dev
python src/evaluation.py pipeline    --config configs/config.yaml   # main table, ablations, McNemar
make reanalysis      # CPU: fair aggregation, what the verifier read, train/test overlap, checks,
                     #      and the in-domain abstention threshold (results/abstention_transfer.json)
make tables          # results/tables.md + results/figures/
```

The per-claim predictions of every system are versioned (`results/predictions*.jsonl`). Every
table can therefore be recomputed on CPU without the weights.

**Where each result of the report comes from**

| Report | File | Command (CPU unless stated) |
| --- | --- | --- |
| Table 1, retrieval | `results/retrieval.json` | `python src/evaluation.py retrieval` (GPU) |
| Table 2, main results; Table 3, ablations | `results/pipeline*.json`, `results/paired_tests.json` | `python src/evaluation.py pipeline` (GPU), then `make reanalysis` |
| Table 4, what the verifier read; overlap | `results/reanalysis.json`, `results/session6.json` | `make reanalysis` |
| Table 5, calibration and abstention | `results/calibration.json`, `results/abstention_transfer.json`, `results/dev_unseen.json` | `make reanalysis`; `python scripts/dev_unseen.py analyse` |
| Table 6, quantities; negations | `results/quantity_check.json`, `results/negation_review.json` | `python scripts/quantity_check_eval.py`; `python scripts/negation_review.py score` |
| Table 7, HoVer | `results/multihop.json` | `python scripts/run_multihop.py` (GPU) |
| Table 8, error analysis; κ | `results/errors_two_axis.json`, `results/kappa.json` | `python scripts/annotation_kit.py tables` / `kappa` |
| Tables A2 to A5 (confusion, FEVER-style variants, deployed system, unseen abstracts, Holm) | `results/final_review.json` | `python scripts/final_review.py` |
| A7 / Table A6, sentences per passage | `results/sentences_ablation.json`, `results/predictions_sentences*.jsonl` | `python scripts/sentences_ablation.py collect` (full system), then `analyse` |
| Demo cases of the video | `results/demo_check_<date>.json` | `python scripts/demo_check.py` |
| Docker and weights on a clean machine | `results/ci/` | GitHub Actions, job `docker-full` |

| Part | Metrics | Why |
| --- | --- | --- |
| Retrieval | recall@k, precision@k, MRR, paired permutation test | retrieval is judged on its own |
| End to end | accuracy, macro-F1, FEVER-style score, evidence-sentence F1 | macro-F1 because the classes are unbalanced |
| Calibration | ECE, risk-coverage (AURC), alert precision / recall | whether "unsure" is useful |
| Statistics | 3 seeds, bootstrap 95% CI, McNemar, paired bootstrap | 300 test claims: wide intervals |

### Main results (SciFact test, 300 claims)

| System | Macro-F1 [95% CI] | Time per claim (T4) |
| --- | --- | --- |
| Majority class | 0.195 [0.176, 0.212] | - |
| Claim only (TF-IDF + LR) | 0.401 [0.345, 0.457] | - |
| Rules (numbers, negation, overlap) | 0.475 [0.422, 0.533] | - |
| BM25 + zero-shot NLI | 0.570 [0.515, 0.625] | 0.05 s |
| Full retrieval + zero-shot NLI | 0.609 [0.550, 0.667] | 0.37 s |
| Full retrieval + LLM judge (Qwen2.5-7B, 4-bit) | 0.671 [0.612, 0.722] | 1.72 s |
| **ClaimGuard**, 3 seeds | **0.693 ± 0.012** | 0.42 s (5.9 s on CPU) |

The main system (seed 13, T = 2.42), used for every analysis below, gets 0.676 [0.620, 0.726].

**Retrieval** (188 claims with evidence):

| Retriever | R@5 | P@1 | P@3 | MRR |
| --- | --- | --- | --- | --- |
| BM25 (mine) | 0.859 | 0.729 | 0.285 | 0.798 |
| Hybrid (RRF) | 0.912 | 0.766 | 0.301 | 0.836 |
| Dense + cross-encoder | **0.935** | **0.782** | **0.312** | **0.856** |

**What I found** (details and tests in the report):

1. **Fine-tuning helps, and I see no evidence of a difference with a 7B judge.** The main system
   beats zero-shot NLI by +0.067 macro-F1 (p ≤ 0.02 for each of the 3 seeds). Against the Qwen-7B
   judge the difference is +0.005 [−0.055, +0.064] (McNemar p = 1.0), and the judge is 4 times
   slower.
2. **Combining passages gives no measurable gain.** With each method at its own k and T chosen on
   dev, the scores are: mean (k = 1) 0.678, most decisive passage 0.681, noisy-OR 0.676. Reading
   only the best passage gives 0.678 (McNemar p = 1.0). The 0.369 of my first draft compared the
   mean at noisy-OR's own settings.
3. **Errors happen after retrieval, and the reranker adds nothing measurable.** On the 188 claims
   with evidence there are 47 errors. In 22 of them the verifier had read every gold sentence.
   Keeping the same passages but cutting the gold one down to its gold sentences fixes 10 of these
   22. Also removing the other passages fixes only 2 more. So the verifier is misled by the extra
   sentences read next to the right one, not by the other passages. A gold abstract is missing for
   only 9 errors. Removing the document reranker gives 0.697 against 0.676 (p = 0.34).
4. **Calibration lowers the ECE but abstention barely acts.** Temperature scaling takes the ECE
   from 0.260 to 0.141, while the AURC moves from 0.142 to 0.153
   ([risk-coverage curve](results/figures/risk_coverage.png)). At the threshold chosen on dev,
   the system abstains on 2% of the test claims, and 43 of the 95 errors have a confidence of 0.8
   or more.
5. **Train/test overlap.** 59% of the test claims cite an abstract that a training claim also
   cites. These claims get 0.72 macro-F1, the others 0.61.

**Ablations** (A1 is Table 1 of the report, A2 to A6 Table 3, A7 Table A6; macro-F1 on test unless stated; each line is one change to the main system):

| # | What changes | Result | What it shows |
| --- | --- | --- | --- |
| A1 | Retriever: BM25 / dense / hybrid, with or without reranking | R@5 0.859 to 0.935 (Table 1) | dense + rerank finds more gold abstracts (p = 0.0007) |
| A2 | Reranker × sentence picker (2 × 2) | 0.676 / 0.680 / 0.697 / 0.676 | the reranker's retrieval gain does not reach the verdicts (p ≥ 0.34) |
| A3 | Passages read, k = 1 / 3 / 5 / 10 | 0.678 / 0.676 / 0.675 / 0.667 | k barely matters |
| A4 | Aggregation, each tuned on dev | 0.678 / 0.681 / 0.676 | combining passages gives no measurable gain |
| A5 | Starting checkpoint: plain DeBERTa / NLI | 0.509 / 0.693 | NLI pretraining is worth about 0.18 with 687 training claims |
| A6 | Evidence given (accuracy, 188 claims) | 0.750 / 0.851 / 0.851 | the extra sentences next to the gold ones mislead the verifier |
| A7 | Sentences per passage, 1 / 2 / 3 / 5 | 0.514 / 0.639 / 0.676 / 0.709 | fewer sentences break NEI; 5 is not chosen on dev (p = 0.08) |

### After the hand-in: session 7 (21-22 December)

Everything above is the project as handed in on 15 December. Afterwards I compared ClaimGuard
with the SciFact papers and tried the changes my error analysis pointed to
(`scripts/session7.py`, `notebooks/10_kaggle_session7.ipynb`, `results/session7.json`, details in
`DECISIONS.md`). Every setting is chosen on dev, the test set is read once at the end.

**The new recipe.** (1) The sentence picker, a MiniLM cross-encoder trained on web search, is
fine-tuned on the SciFact rationales of my train split. (2) The verifier is retrained with it, and
with hard negatives taken from the gold abstract itself: its non-rationale sentences that the
picker likes best, labelled NEI (2,066 training pairs instead of 1,567). (3) Five seeds, and the
average of their logits. (4) The number of sentences per abstract (2, 3 or 5) is chosen on dev
with k and the aggregation.

| System (same 300 test claims) | Macro-F1 | Unseen abstracts (123) |
| --- | --- | --- |
| Report, main run (seed 13) | 0.676 [0.620, 0.726] | 0.607 |
| Report, 3 seeds | 0.693 ± 0.012 | – |
| Report verifier, number of sentences chosen on dev | 0.697 [0.639, 0.748] | 0.679 |
| **New recipe, 5 seeds** | **0.714 ± 0.011** | **0.676 ± 0.023** |
| **New recipe, ensemble of the 5 seeds** | **0.715 [0.659, 0.766]** | **0.684** |

Every seed of the new recipe beats the main run of the report (0.698 to 0.727), and the gain is
largest on abstracts never seen in training (+0.07). None of the single comparisons is
significant on 300 claims (McNemar p = 0.21 for the ensemble, 0.056 for the best seed), so I
read it as a consistent but modest gain, not a proven one. On its own, the picker finds the
rationales much better (F1@3 on the gold abstracts 0.487 → 0.588, at least one rationale in the
3 picked sentences for 97 % of the claims instead of 89 %), but the old verifier does not use it
better (0.671): the picker and the verifier had to be trained together. bge-base instead of
bge-small does not help after reranking (dev recall@5 0.974 for both), so I kept bge-small.

**Official SciFact metrics.** The papers report abstract-level and sentence-level F1, not
macro-F1, so I added them (`claimguard.metrics.scifact_metrics`). Same 300 claims (the official
dev set), open setting (the system retrieves the abstracts itself); not leaderboard numbers:

| System | Abstract, label only | Abstract, label + rationale | Sentence, selection + label |
| --- | --- | --- | --- |
| VeriSci (Wadden et al., 2020), as reported by Li et al. (2021) | 0.521 | 0.500 | 0.431 |
| ParagraphJoint trained on SciFact only (Li et al., 2021) | 0.597 | 0.553 | 0.502 |
| ParagraphJoint, full model (Li et al., 2021) | 0.651 | 0.599 | 0.552 |
| ClaimGuard, main run of the report | 0.545 | 0.478 | 0.252 |
| ClaimGuard, new recipe (ensemble), up to 3 abstracts as evidence | 0.567 | 0.544 | 0.336 |
| **ClaimGuard, new recipe (ensemble), 1 abstract as evidence** | **0.611** | **0.584** | **0.375** |

![session 7](results/figures/session7.png)

The last line does not change any verdict: it only changes what is given as evidence. Each
extra abstract that the verifier does not call NEI counts as a prediction, and a wrong one costs
precision, so I chose on dev how many to give (1, 2 or 3) and whether to cut the sentences with a
threshold on the picker probability (`python scripts/session7.py rationale`, chosen on the average
of the three metrics so that none is bought with another). Dev picked one abstract and the 3
picked sentences. With it, ClaimGuard is above ParagraphJoint trained on SciFact only at the
abstract level (0.611 / 0.584 vs 0.597 / 0.553), but still behind at the sentence level (0.375 vs
0.502): it gives 3 sentences where the rationale often has 1 or 2, and cutting them with a
threshold raised the sentence F1 but lost more at the abstract level.

**French set, blind human review (22 December).** I labelled the 60 claims again without seeing
the stored labels (`scripts/french_review.py`): agreement 0.98, Cohen's kappa 0.97. The one
disagreement (`fr-16-r`) is a real ambiguity: "strong authentication is required above 300 euros"
is marked REFUTED because the document says 30 euros, but read literally it is also true. I kept
the label and noted it in the data card.

**Stress tests** (verifier given the evidence):

| Test set | Fine-tuned | Zero-shot DeBERTa | Rules |
| --- | --- | --- | --- |
| Climate-FEVER, macro-F1 (1,381) | **0.522** | 0.405 | 0.386 |
| VitaminC quantity pairs (200): correct claims kept / changes caught | 0.95 / 0.69 | 0.74 / 0.92 | 0.10 / 0.90 |
| Rule-made negation / direction edits caught | 0.97 / 0.88 | 0.92 / 0.98 | 0.94 / 0.63 |
| LLM-AggreFact, balanced accuracy (1,100) | 0.709 | **0.721** | 0.634 |

My first contrast set edited any digit, so it also edited the digits inside names (GATA-3 became
GATA-5.5). I withdrew it for numbers. Version 2 only uses quantities that have a unit, mostly from
VitaminC's real contrast pairs. The fine-tuned verifier lets 32% of the changed quantities
through.

My first quantity check required the same value in the passage. It caught 93% of the changes but
rejected 90% of the correct claims, because those claims are bounded or rounded ("less than 30
million" for 21,811,600). Version 2 compares values with their bound, scale and precision. I
refined it on VitaminC dev pairs only, then scored it once on test: it catches 83% of the changes
instead of 69%, and keeps 90% of the correct claims instead of 95%.

**Multi-hop claims (HoVer, gold articles given).** The fair comparison uses the zero-shot NLI
reader, since nothing in it was trained on HoVer. Reading the articles together instead of one by
one raises its accuracy from 0.613 to 0.723 (p < 0.001). A joint reader fine-tuned on HoVer reaches
0.857, but this is an upper bound: it was trained on claims written with the same templates. End to
end, with iterative retrieval, the best setting reaches 0.648, against 0.538 for one-by-one reading.

### Error analysis

The 95 SciFact test errors and 15 Climate-FEVER errors are annotated by hand on two axes:

- the **stage** where the pipeline went wrong;
- the **phenomenon** that made the claim hard.

The annotation sheet shows the three passages the verifier read and the gold sentences
(`results/annotation/`). `make annotation` rebuilds the tables. My first, single-axis annotation
was withdrawn; `results/annotation/README.md` explains why.

| Stage \ phenomenon | Quantity | Negation / direction | Specificity | Vocabulary | Several sentences | Causal / hedge | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Not retrieved | 0 | 2 | 3 | 0 | 1 | 0 | 6 |
| Sentences missed | 3 | 1 | 1 | 0 | 0 | 0 | 5 |
| Verifier, gold sentences read | 2 | 13 | 3 | 3 | 1 | 0 | 22 |
| No-evidence distractor | 4 | 0 | 41 | 0 | 0 | 6 | 51 |
| Questionable gold label | 3 | 7 | 10 | 0 | 3 | 3 | 26 |
| **Total** | 12 | 23 | 58 | 3 | 5 | 9 | 110 |

- Almost half of the errors (51) are claims with no evidence where a passage on the right topic is
  taken as proof, mostly about a different population or outcome (41).
- When the verifier fails with the gold sentences in front of it, it is mostly negation or the
  direction of an effect (13 of 22).
- I find 26 gold labels debatable; as the only annotator, I do not correct the scores with them.
- Stability: a second pass on 30 errors, first labels hidden, three days later (4 December), gives
  Cohen's κ = 0.86 for the stage (27 of 30 identical) and 0.58 for the phenomenon (22 of 30), in
  `results/kappa.json`. One annotator and a short gap: memory may inflate the agreement.
- 95 of the 110 errors are SciFact test errors, which is all of them; the 15 Climate-FEVER errors
  bring the total over 100.

## Demo

```bash
make demo            # full system, http://localhost:7860
make demo-offline    # no download: rule-based verifier on a 12-document sample
```

![ClaimGuard demo](results/figures/demo.png)

The demo has three tabs:

- **Check one claim** (the core task) checks one sentence against the 5,183 SciFact abstracts or
  your own documents. It shows the three probabilities, the passages read and the decision. The
  example menu also has six hard cases against the mortgage sheet: a changed number, a rounded
  bound, a negation, a claim not in the sources, two sources that disagree, and a French claim.
  Their names say what makes them hard, not what the system answers; `python scripts/demo_check.py`
  records the answers of the full system in `results/demo_check_<date>.json`.
- **Check an AI answer** (extension) splits an answer into sentences, with one claim per bullet
  of a list, and underlines each one. The line style depends on the decision, so colour is not
  needed to read it. A note in the margin shows the passage read; for a contradicted claim it also
  shows a word diff (`4.35%` vs `3.45%`). Nothing is dropped silently: questions and courtesy
  sentences are listed as skipped. A sentence that only *starts* politely, such as "Thanks to a
  new policy, ...", is still checked. The summary never says "all supported" while a sentence was
  skipped.
- **Audit log** lists the last verdicts with their exact setup: weights fingerprint, temperature,
  threshold and k.

Every result shows the inference time and the model size. Invalid inputs give a clear message.
The page loads no external fonts and listens on 127.0.0.1 unless `SERVER_NAME` is set.
**Shared instance.** The audit log stores the claims and passages people type. On an instance used
by several people, set `CLAIMGUARD_AUDIT_TEXT=0` to keep only a SHA-256 fingerprint of each text and
`CLAIMGUARD_AUDIT_TAB=0` to hide the audit tab (for Docker: `docker run -e CLAIMGUARD_AUDIT_TEXT=0 -e
CLAIMGUARD_AUDIT_TAB=0 ...`), and set a retention period for `logs/audit.jsonl`.

**Command line:**

```bash
python src/inference.py "Statins reduce LDL cholesterol."
python src/inference.py "Fees are 9,000 euros." --source "Application fees are 900 euros."
```

### MCP server (use ClaimGuard inside Claude)

```bash
make mcp                                          # python -m claimguard.mcp_server (stdio)
claude mcp add claimguard -- python -m claimguard.mcp_server        # Claude Code
```

For Claude Desktop, add this to `claude_desktop_config.json`:

```json
{"mcpServers": {"claimguard": {"command": "/absolute/path/to/python",
  "args": ["-m", "claimguard.mcp_server"], "env": {"CLAIMGUARD_HOME": "/absolute/path/to/claimguard"}}}}
```

The server offers four tools:

- `verify_claim`;
- `verify_answer`;
- `verify_citations`, which takes `sentence`, `cited_text` and an optional `source`. A quotation
  that is not in the source gives INVALID. A bad item does not stop the other items.
- `get_audit_log`.

If the fine-tuned verifier is missing, the server stops with a clear error. It does not switch
silently to another model. To allow the public zero-shot model instead, set
`CLAIMGUARD_ALLOW_PUBLIC_VERIFIER=1`; every verdict then carries a warning.

## Docker

```bash
# light image: rule-based baseline on the sample, builds in about a minute
docker build -t claimguard .
docker run --rm -p 7860:7860 claimguard                 # http://localhost:7860

# full image: SciFact, my verifier (sha256 checked) and the retrieval models baked in at build time
docker build -t claimguard-full --build-arg FULL=1 .
docker run --rm -p 7860:7860 claimguard-full
```

The image uses Python 3.11 and the CPU version of torch, installs the exact versions of
`requirements-lock.txt`, and runs as a non-root user (`app`). A health check pings the page every
30 s. The light image says at the top of the page that it runs the offline baseline.

You can also run the full system with your own folders mounted:

```bash
docker run --rm -p 7860:7860 -v "$(pwd)/models:/app/models" -v "$(pwd)/data/processed:/app/data/processed" claimguard
```

On Windows PowerShell, use `${PWD}` instead of `$(pwd)`.

Tested on Windows 11 with Docker Desktop, 3 Dec 2026: the light image builds in 2 minutes, reports *healthy* and runs as `app`. The full image builds in about 17 minutes (mostly the dense index on CPU), then starts with the fine-tuned verifier and the SciFact corpus, without the offline banner.
Tested again on 5 Dec 2026 from a fresh `git clone` of this repository (nothing else on disk): the
full image built in 11 minutes, downloaded the weights from Hugging Face with the sha256 check, ran
*healthy* as `app`, and answered the insomnia example *Supported* at 94%, as in the report.
The same check runs on every push to `main` on a clean GitHub machine (job `docker-full` in
`.github/workflows/ci.yml`): full build with the sha256 check of the weights, container healthy,
user `app`, and the insomnia claim answered SUPPORTED by the fine-tuned verifier (not the public
fallback).
The logs of run #36 (5 Dec 2026), with the lines that prove each point, are in
[`results/ci/`](results/ci/README.md).

### Live demo on Google Cloud Run

The live demo is the full image above (`FULL=1`), built with Cloud Build and served by Cloud Run
(europe-west1, 2 vCPU, 4 GiB, scaled to zero when nobody uses it, at most one instance). The
audit log of this public instance stores fingerprints, not what visitors type
(`CLAIMGUARD_AUDIT_TEXT=0`). Deployed on 8 Dec 2026 from a fresh clone of this repository:

```bash
git clone https://github.com/mariusrang/claimguard.git && cd claimguard
sed -i 's/^ARG FULL=0/ARG FULL=1/' Dockerfile
IMG=europe-west1-docker.pkg.dev/<project>/cloud-run-source-deploy/claimguard:v1
gcloud builds submit --region=europe-west1 --tag "$IMG" --timeout=3600s --machine-type=e2-highcpu-8 .
gcloud run deploy claimguard --image "$IMG" --region europe-west1 --port 7860 --memory 4Gi --cpu 2 \
  --cpu-boost --min-instances 0 --max-instances 1 --concurrency 4 --timeout 300 \
  --set-env-vars CLAIMGUARD_AUDIT_TEXT=0 --allow-unauthenticated
```

The build took 14 minutes; during it the verifier was downloaded with its SHA-256 check and
answered the build-time test claim. The deployed page answers the insomnia example *Supported* at
94%, as in the report.

`scripts/make_space.py` builds the same image as a Hugging Face Docker Space. Since mid-2026,
Hugging Face only hosts Docker and Gradio Spaces for paid accounts, which is why the live demo runs
on Cloud Run instead.

## Project Structure

```
claimguard/
├── data/
│   ├── raw/  processed/      # downloaded / generated (not committed)
│   ├── scripts/              # download.py, preprocess.py, build_contrast_set.py
│   ├── sample/               # 12-document toy corpus (tests, offline demo)
│   └── french_bank/          # French test set + data card
├── models/                   # baseline.py, advanced.py, utils.py; calibration.json, verifier.sha256
├── src/
│   ├── preprocessing.py  training.py  evaluation.py  inference.py   # entry points (guidelines)
│   └── claimguard/           # the package
│       ├── retrieval/        # bm25.py, dense.py, hybrid.py, rerank.py
│       ├── verify/           # nli.py, train.py, lexical.py, llm_judge.py
│       ├── pipeline.py  decompose.py  guards.py  aggregate.py  calibrate.py
│       ├── metrics.py  stats.py  contrast.py  multihop.py  aggrefact.py  selector.py
│       └── mcp_server.py  audit.py  data.py  text.py  efficiency.py  utils.py
├── scripts/                  # evaluate.py, train_verifier.py, reanalysis.py, session5/6/7.py,
│                             # annotation_kit.py, french_review.py, download/upload_weights.py, ...
├── notebooks/                # exploration.ipynb, analysis.ipynb, 01 + 03-10 (Kaggle / Colab runs)
├── configs/                  # config.yaml (= default.yaml), offline.yaml, train_verifier.yaml, ...
├── tests/                    # 97 tests: test_model.py, test_preprocessing.py, test_metrics.py, ...
├── results/                  # every JSON result, per-claim predictions, figures, annotation/
├── report/                   # report_draft.md, figures_src/ -> report.pdf
├── docs/                     # model card of the verifier (Hugging Face page)
├── app.py  Dockerfile  Makefile  requirements.txt  requirements-lock.txt  pyproject.toml
└── README.md  PLAN.md  DECISIONS.md  LICENSE
```

## Future Work

- ~~Hard negatives drawn from the gold abstract itself~~: done after the hand-in (session 7), together
  with a picker fine-tuned on SciFact: 0.714 ± 0.011 macro-F1 over 5 seeds. Next: predict the exact
  rationale instead of 3 sentences, which is where ClaimGuard is still weak (sentence-level F1
  0.375); a threshold on the picker was not enough, a model that labels each sentence (like
  ParagraphJoint or MultiVerS) would be the next step.
- Calibration per claim type: a confidence on an amount does not mean the same as on a description.
- A small LLM to split answers into claims and resolve pronouns.
- Multi-hop dense retrieval: my iterative search finds all the articles of a 4-hop HoVer claim
  for only 4% of the claims.
- MiniCheck on the full LLM-AggreFact benchmark.

## References

1. Wadden et al. (2020). *Fact or Fiction: Verifying Scientific Claims.* EMNLP.
2. Thorne et al. (2018). *FEVER: a Large-scale Dataset for Fact Extraction and VERification.* NAACL.
3. Diggelmann et al. (2020). *CLIMATE-FEVER.* arXiv:2012.00614.
4. Schuster, Fisch & Barzilay (2021). *Get Your Vitamin C! Robust Fact Verification with Contrastive Evidence.* NAACL.
5. Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* FnTIR.
6. Karpukhin et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering.* EMNLP.
7. Xiao et al. (2023). *C-Pack: Packaged Resources To Advance General Chinese Embedding.* arXiv:2309.07597.
8. Cormack, Clarke & Büttcher (2009). *Reciprocal Rank Fusion.* SIGIR.
9. Nogueira & Cho (2019). *Passage Re-ranking with BERT.* arXiv:1901.04085.
10. He, Gao & Chen (2023). *DeBERTaV3.* ICLR.
11. Wadden et al. (2022). *MultiVerS.* Findings of NAACL.
12. Guo et al. (2017). *On Calibration of Modern Neural Networks.* ICML.
13. Geifman & El-Yaniv (2017). *Selective Classification for Deep Neural Networks.* NeurIPS.
14. Gardner et al. (2020). *Evaluating Models' Local Decision Boundaries via Contrast Sets.* Findings of EMNLP.
15. Schuster et al. (2019). *Towards Debiasing Fact Verification Models.* EMNLP.
16. Min et al. (2023). *FActScore.* EMNLP.
17. Tang, Laban & Durrett (2024). *MiniCheck.* EMNLP.
18. Laban et al. (2022). *SummaC.* TACL.
19. Laurer et al. (2024). *Less Annotating, More Classifying.* Political Analysis.
20. Jiang et al. (2020). *HoVer.* Findings of EMNLP.
21. Qwen Team (2024). *Qwen2.5 Technical Report.* arXiv:2412.15115.
22. Li, Burns & Peng (2021). *A Paragraph-level Multi-task Learning Model for Scientific Fact-Verification.* SDU workshop, AAAI.

**Tools.** PyTorch, Hugging Face Transformers, scikit-learn, Gradio, and the Model Context
Protocol Python SDK.
