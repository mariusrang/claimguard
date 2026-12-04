---
title: "ClaimGuard: Evidence-Based Claim Verification with Abstention"
author: "Marius Rang — NLP final project, topic 2 (Fact Verification with Evidence Retrieval)"
geometry: margin=2.2cm
fontsize: 10.5pt
---

> **Draft status (remove before export).** Values marked **[S6c]** come from Kaggle session 6c
> (`results/session6.json`), **[HAND CHECK]** from my check of `results/contrast_v2_review.xlsx`. Values marked **[ANN]** come from my own annotation
> (`results/annotation/pass1.xlsx`, then `make annotation`). Every sentence of this draft must be
> reread and rewritten in my own words before export.

## Abstract

Language models write fluent answers that their sources do not always support. I built
ClaimGuard, a pipeline that checks a claim against a document collection. It returns SUPPORTED,
REFUTED or NOT ENOUGH INFO, with the evidence passage and a confidence. It can also abstain
(UNSURE) or report that two sources disagree (CONFLICT). The pipeline has four stages: hybrid
retrieval, cross-encoder reranking, a DeBERTa-v3 verifier fine-tuned on SciFact, and a calibrated
decision step. On my SciFact test split it reaches 0.693 ± 0.012 macro-F1 over 3 seeds. This is
above a zero-shot NLI verifier (0.609). I find no evidence of a difference with a 7B LLM judge
(0.671), which is four times slower.

Three results matter more than the headline score:

- Combining several passages brings no measurable gain over reading only the best one, once each
  method is tuned on dev. Reading one passage gives 0.678, noisy-OR 0.676.
- 22 of the 47 errors on claims with evidence happen although the verifier read every gold
  sentence. Keeping the same passages but cutting the gold one down to its gold sentences fixes 10
  of them; also removing the other passages fixes only 2 more. The verifier is misled by the
  extra sentences read next to the right one, not by the other passages.
- Temperature scaling halves the calibration error (0.260 → 0.141). But at the threshold chosen on
  dev the system abstains on only 2% of the claims, and the risk-coverage area gets slightly worse.

On real contrast pairs from VitaminC, where only a quantity changes, the fine-tuned verifier
misses 32% of the changes. My first rule-based quantity check catches almost all of them, but it
also rejects 90% of the correct claims. A second version, refined on dev pairs only, halves the
missed changes (32% → 17%) and keeps 90% of the correct claims, against 95% without it. On HoVer multi-hop claims, reading the gold articles
together instead of one by one raises zero-shot accuracy from 0.61 to 0.72.

## 1. Introduction

Retrieval-augmented generation is now the usual way to make a language model answer from a
company's documents. The open problem is trust. The answer reads well whether or not each sentence
is backed by the documents, and checking every sentence by hand removes most of the benefit. Fact
verification with evidence retrieval is the research task behind this problem. Given a claim, a
system must find evidence in a corpus and decide if the evidence supports the claim, refutes it,
or is not enough to decide.

Small specialised verifiers can match large language models on this task for a fraction of the
cost (Tang et al., 2024). I do not try to show this again. Instead I study four questions that come
up when such a verifier is deployed:

- **RQ1. Which stage limits the pipeline?** Retrieval, sentence selection, the verifier itself, or
  the way the passages are combined?
- **RQ2. Can the confidence be trusted for abstention?** Does calibration make "unsure" useful?
- **RQ3. Does the verifier catch small edits that change the meaning?** A changed amount, an
  added negation, an opposite word: these are the errors that hurt most in practice.
- **RQ4. Does reading passages one at a time break on multi-hop claims?** These are claims that no
  single document proves.

The project delivers:

- a tested pipeline where every stage can be swapped and measured on its own;
- five baselines, ablations with significance tests, and a search of the training settings on dev;
- a calibration and abstention study that reports alert precision, a metric a non-technical
  reader can follow;
- numeric and negation stress tests, and an evaluation on Climate-FEVER;
- an analysis of 110 errors on two axes;
- a joint reader for multi-hop claims;
- a demo, a Docker image and an MCP server with an audit log.

One limit frames everything below: the system measures whether a claim is supported **by the
documents**. It cannot tell whether the documents are right.

## 2. Related Work

**Fact verification.** FEVER (Thorne et al., 2018) defined the task at scale, with a score that
needs both the right label and the right evidence. SciFact (Wadden et al., 2020) moved it to
scientific abstracts with sentence-level rationales. Climate-FEVER (Diggelmann et al., 2020) moved
it to real climate claims. Claims alone already predict FEVER labels well above chance (Schuster
et al., 2019), so I include a claim-only baseline. VitaminC (Schuster et al., 2021) builds
contrastive claim pairs from Wikipedia revisions, often around a changed number. I use it to test
quantities.

**Retrieval and verification.** BM25 (Robertson and Zaragoza, 2009) remains a strong lexical
baseline. Dense bi-encoders (Karpukhin et al., 2020) such as BGE (Xiao et al., 2023) match meaning.
Reciprocal Rank Fusion (Cormack et al., 2009) combines rankings using only the ranks.
Cross-encoders trained on MS MARCO (Nogueira and Cho, 2019; Nguyen et al., 2016) are the usual
second stage. Verification is close to natural language inference: models trained on MultiNLI and
ANLI (Williams et al., 2018; Nie et al., 2020) transfer well (Laurer et al., 2024). DeBERTa-v3
(He et al., 2023) is a strong encoder for sentence pairs. On SciFact, MultiVerS (Wadden et al.,
2022) reads the whole abstract instead of selected sentences.

**Multi-hop verification.** HoVer (Jiang et al., 2020) turned HotpotQA questions (Yang et al.,
2018) into claims that need 2 to 4 articles. Models that match the claim with one passage at a time
degrade as the number of hops grows. Multi-hop dense retrieval (Xiong et al., 2021) builds each
query from the passages found before.

**Checking LLM outputs, calibration.** FActScore (Min et al., 2023) checks the atomic facts of a
generated text. SummaC (Laban et al., 2022) applies NLI to summaries. MiniCheck (Tang et al., 2024)
trains small checkers that match GPT-4-class judges. Temperature scaling corrects over-confidence
(Guo et al., 2017). Selective classification studies abstention (Geifman and El-Yaniv, 2017).
Contrast sets test small edits that change the meaning (Gardner et al., 2020).

**Where this project stands.** My verifier belongs to the MiniCheck family, but it is smaller in
ambition. It is trained on 687 SciFact claims and not on synthetic data, so I do not expect it to
beat MultiVerS or MiniCheck on their benchmarks. My aim is diagnostic. I evaluate each stage
separately, I compare oracle conditions that change one thing at a time, and I test abstention and
small edits. Published SciFact systems report abstract-level scores on the hidden test set, while
mine are claim-level scores on the official dev set (Section 3.1), so they are not comparable.

## 3. Methodology

### 3.1 Task and data

A claim must be labelled SUPPORTED, REFUTED or NEI using a corpus of 5,183 abstracts. The official
SciFact test labels are hidden. I therefore use the official dev set (300 claims) as my test set.
I split the official train set 85/15 into train and dev, stratified by label (seed 13). A claim is
SUPPORTED or REFUTED if it has gold evidence with that label, and NEI if it has none. This is a
claim-level, three-way setup.

| Split | Claims | SUPPORTED | REFUTED | NEI |
| --- | --- | --- | --- | --- |
| train | 687 | 282 | 147 | 258 |
| dev | 122 | 50 | 26 | 46 |
| test (official dev) | 300 | 124 | 64 | 112 |

Abstracts have 8.9 sentences on average, and claims about 13 words. Only 6% of the gold rationales
need more than one sentence, and only 4% of the test claims contain a quantity with a unit
(`notebooks/exploration.ipynb`). 59% of the test claims cite an abstract that is also cited by a
training claim. Section 4.4 measures the effect of this overlap.

### 3.2 Pipeline

![Figure 1 – The ClaimGuard pipeline. Every stage is evaluated alone in Section 4.](../results/figures/architecture.png){width=100%}

**Retrieval.** I use three interchangeable retrievers over title and abstract:

- BM25 (k1 = 1.5, b = 0.75), with my own inverted index;
- a dense bi-encoder, BGE-small-en-v1.5 with exact cosine search;
- a hybrid that fuses the two top-50 lists with RRF, score(d) = Σ 1 / (60 + rank(d)).

**Reranking and sentence selection.** A MiniLM cross-encoder trained on MS MARCO scores the 50
candidates and keeps the top k. It then scores the sentences of each kept abstract, and the 3 best
become the passage given to the verifier.

**Verification.** DeBERTa-v3-base reads (passage, claim) as an NLI pair. I start from a public
checkpoint trained on MNLI, FEVER-NLI and ANLI, and fine-tune it on pairs built from SciFact:

- the gold rationale sentences, with the claim's label;
- for NEI claims, sentences of the cited abstracts, labelled NEI;
- one hard negative per claim: an abstract retrieved by BM25 that is not gold, labelled NEI.

Training uses AdamW with 10% warm-up and linear decay, and keeps the epoch with the best dev
macro-F1. One mismatch matters for Section 4.4: these training pairs pick their sentences with a
lexical overlap score, while at test time the cross-encoder picks them.

**Decision.** Each of the k passages gives a probability vector, computed after dividing the logits
by a temperature T. I compare three ways to combine them:

- the mean of the k vectors;
- the most decisive passage;
- a noisy-OR: P(S) = 1 − Π(1 − pᵢ(S)), P(R) = 1 − Π(1 − pᵢ(R)), P(NEI) = Π pᵢ(NEI), renormalised.

The confidence is the largest combined probability. Under a threshold τ the system answers UNSURE.
Two checks were added after the error analysis, and Section 5.4 tests them:

- *Quantity check.* If the verdict is SUPPORTED but a quantity of the claim is not backed by the
  supporting passage, the decision becomes UNSURE and the note names the number. A quantity is
  checked if it has a unit, a scale ("million") or a bound ("at least"). It is backed by a passage
  value with a compatible unit that is equal at the precision of the claim ("21.8 million" for
  21,811,600), within 10% for "about", or on the right side of the bound. A bound must not meet
  the opposite bound on the same value ("at most 10%" against "a minimum of 10%").
- *Conflict check.* If one passage supports the claim and another contradicts it, each with
  probability ≥ 0.5, the decision becomes CONFLICT.

Neither check changes the label used for the metrics, only the decision shown to the user.

### 3.3 Baselines

1. Majority class.
2. Claim only: TF-IDF and logistic regression on the claim, no evidence.
3. Rules: word overlap, number mismatch and negation mismatch.
4. Minimal system: BM25, no reranker, the NLI checkpoint without fine-tuning.
5. LLM judge: Qwen2.5-7B-Instruct in 4-bit (Qwen Team, 2024) reads the same evidence and answers
   with one letter. I read the logits of the three letters.

### 3.4 Stress tests

**Numeric contrast set (v2).** My first contrast set edited any digit of a claim. A hand check
showed that 15 of its 20 "number" edits were not quantity edits: for example, GATA-3 became
GATA-5.5. I withdrew it for numbers. Version 2 only uses quantities with a unit, from two sources:

- *VitaminC.* Real contrast pairs (Schuster et al., 2021): the same evidence with one claim it
  supports and one it refutes, written by annotators. I keep the pairs where the two claims differ
  in a quantity with a unit, and draw 200 of them at random (seed 13).
- *Climate-FEVER.* Rule-made edits of 39 supported claims: a value changed or a bound flipped,
  only for quantities that the evidence also contains. I checked every edit by hand
  (`results/contrast_v2_review.xlsx`) and kept **[HAND CHECK]** valid pairs.

**Negation and direction edits.** These come from the first contrast set (64 negation and 41
direction edits). They are made by rules and were not checked by hand.

**French banking set.** 60 claims on 20 invented documents, 20 per label. The documents and
claims were first drafted with an AI assistant and reviewed once with it (one label corrected);
**[only if done: I then checked every item by hand]** (`data/french_bank/README.md`). The set only shows that the pipeline runs on French text.

**Climate-FEVER.** 1,381 claims (DISPUTED removed), each with its five evidence sentences given.
There is no fine-tuning on this domain.

### 3.5 Evaluation protocol and tuning

**What was tuned, and on what.** All of these were tuned on dev only (`results/calibration.json`):

- the training learning rate and number of epochs (6 settings, one seed each);
- the number of passages k ∈ {1, 3, 5, 10};
- the aggregation method;
- T, fitted for each (k, aggregation) on the claim-level probabilities;
- the threshold τ, the smallest value that reaches an alert precision of 0.9 on dev.

One choice was revised after I saw test numbers. An early run showed that fitting T on passage
pairs made the test ECE worse, so T is now fitted on the claim-level probabilities. No value was
tuned on test after that. Two settings were never tuned: the 3 sentences per passage, and the RRF
constant 60, taken from Cormack et al. (2009). The baselines and the three seeds go through the
same dev selection with T = 1.

**Metrics.** Retrieval is evaluated alone on the 188 test claims that have evidence, with
recall@k, precision@k and MRR. End to end I report:

- accuracy and macro-F1;
- a FEVER-style score: the right label, and a gold abstract among the evidence;
- evidence-sentence F1.

Calibration uses ECE with 10 bins, the risk-coverage curve and its area (AURC), and the precision
and recall of alerts.

**Statistics.** Intervals are 95% bootstrap intervals (1,000 resamples). Paired systems are
compared with McNemar's exact test and a paired bootstrap of the macro-F1 difference.

The report contains about 40 tests, and I give raw p-values. I treat p < 0.01, or a result that
holds for all 3 seeds, as evidence. A p-value near 0.05 is only an indication. A large p-value
means I see **no evidence of a difference** on 300 claims, not that the systems are equal: the
interval of a difference is about ±0.06 macro-F1.

### 3.6 Multi-hop extension

ClaimGuard reads each passage on its own, which cannot work when no single document proves a claim
("the director of film X was born in Y"). I added two components and tested them on HoVer
(Jiang et al., 2020):

- a *joint reader*, which concatenates the articles into one premise and gives each the same share
  of the 512-token window;
- an *iterative retriever*, which adds the title and first sentence of the two best articles to
  the claim and searches again.

I sample 600 HoVer dev claims, 100 per number of hops (2, 3, 4) and per label. HoVer test labels
are not public, so this sample is my test set and nothing is tuned on it. The retrieval pool
(49,903 articles) is built from these claims only. I compare three readers:

- the zero-shot NLI model;
- my SciFact verifier;
- a joint reader fine-tuned from my SciFact verifier on 3,780 HoVer training claims (3 seeds).

## 4. Experiments

All GPU runs used a free Kaggle T4 in six unattended sessions. All per-claim predictions are saved,
so every table below can be recomputed on CPU (`scripts/reanalysis.py`, `scripts/paired_tests.py`).

### 4.1 Retrieval

Table 1 – Retrieval on the 188 test claims with gold evidence (1.1 gold abstracts per claim, so
P@3 cannot exceed about 0.37).

| Retriever | R@1 | R@5 | R@20 | P@1 | P@3 | MRR |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 (mine) | 0.712 | 0.859 | 0.943 | 0.729 | 0.285 | 0.798 |
| BM25 + rerank | 0.750 | 0.913 | 0.945 | 0.771 | 0.307 | 0.840 |
| Dense (BGE-small) | 0.744 | 0.898 | **0.979** | 0.766 | 0.309 | 0.834 |
| Dense + rerank | **0.760** | **0.935** | 0.975 | **0.782** | **0.312** | **0.856** |
| Hybrid (RRF) | 0.741 | 0.912 | 0.966 | 0.766 | 0.301 | 0.836 |
| Hybrid + rerank | 0.755 | 0.934 | 0.972 | 0.777 | 0.312 | 0.850 |

BM25 is already strong (R@5 = 0.859), which is expected because SciFact claims reuse the words of
their abstract. Dense + rerank gains +0.076 R@5 over BM25 (paired permutation test, p = 0.0007).
With the reranker, dense and hybrid are almost equal. With k = 3, the verifier sees a gold abstract
for 92% of the claims that have one. The rest of the paper shows that what limits the pipeline is
what happens after retrieval.

### 4.2 Main results and baselines

Table 2 – End to end, SciFact test (300 claims). The time is the median per claim for the whole
pipeline on a T4, each system at its own k chosen on dev.

| System | Accuracy | Macro-F1 [95% CI] | FEVER | Ev. F1 | Time |
| --- | --- | --- | --- | --- | --- |
| Majority class | 0.413 | 0.195 [0.176, 0.212] | – | – | – |
| Claim only (TF-IDF + LR) | 0.437 | 0.401 [0.345, 0.457] | – | – | – |
| Rules | 0.517 | 0.475 [0.422, 0.533] | 0.473 | 0.273 | – |
| BM25 + zero-shot NLI | 0.580 | 0.570 [0.515, 0.625] | 0.543 | 0.253 | 0.05 s |
| Full retrieval + zero-shot NLI | 0.617 | 0.609 [0.550, 0.667] | 0.583 | 0.340 | 0.37 s |
| Full retrieval + LLM judge (Qwen-7B) | 0.687 | 0.671 [0.612, 0.722] | 0.643 | 0.350 | 1.72 s |
| **ClaimGuard**, 3 seeds (T = 1) | 0.701 ± 0.012 | **0.693 ± 0.012** | 0.672 | 0.329 | – |
| ClaimGuard main (seed 13, T = 2.42) | 0.683 | 0.676 [0.620, 0.726] | 0.663 | 0.308 | 0.42 s |

The claim-only baseline reaches 0.401 without any evidence, twice the majority class, as reported
for FEVER. Fine-tuning helps:

- Against zero-shot NLI, the main system gains +0.067 macro-F1 (paired interval [+0.009, +0.124],
  McNemar p = 0.04). Each of the 3 seeds is above zero-shot with p ≤ 0.02, so I count this as
  evidence.
- Against the 7B judge, I see no evidence of a difference: +0.005 [−0.055, +0.064], McNemar
  b = 41, c = 42, p = 1.0.

The judge is 4 times slower end to end and 30 times slower for the verification step alone
(1.36 s vs 0.04 s). On CPU (2 threads) the main system takes 5.9 s per claim, 5.1 s of which is
reranking.

### 4.3 Ablations

Table 3 – Ablations of the main system (macro-F1 on test unless stated).

| Ablation | Conditions | Result |
| --- | --- | --- |
| A2 reranker × sentence picker | rerank + cross-encoder / rerank + lexical / no rerank + cross-encoder / no rerank + lexical | 0.676 / 0.680 / 0.697 / 0.676 |
| A3 passages k | 1 / 3 / 5 / 10 | 0.678 / 0.676 / 0.675 / 0.667 |
| A4 aggregation, each tuned on dev | mean (k=1) / most decisive (k=3) / noisy-OR (k=3) | 0.678 / 0.681 / 0.676 |
| A5 starting checkpoint | plain DeBERTa-v3 / NLI checkpoint, both fine-tuned on SciFact | 0.509 / 0.693 (3 seeds) |
| A6 evidence (accuracy, 188 claims with evidence) | retrieved / gold sentences + same distractors / gold sentences only | 0.750 / 0.851 / 0.851 |

**A2. The reranker brings no measurable end-to-end gain.** In my first draft, removing the
reranker also switched the sentence picker from the cross-encoder to the lexical one, so two things
changed at once. The 2 × 2 design separates them. None of the three variants differs from the main
system:

- lexical sentence picker: 0.680 (McNemar b = 17, c = 17, p = 1.0);
- no document reranker: 0.697 (b = 17, c = 11, p = 0.34);
- both removed: 0.676 (p = 1.0).

So the reranker's gain in retrieval (+0.02 to +0.05 R@5, Table 1) does not reach the verdicts.
With k = 3 and a hybrid first stage, the gold abstract is usually among the passages anyway. The
reranker costs 5.1 of the 5.9 s per claim on CPU, so a CPU deployment could drop it. I keep it in
the main system because that system was chosen on dev before this test.

**A4. No measurable gain from combining passages.** My first draft compared the three methods at
the k and T tuned for noisy-OR. The mean then scored 0.369, and I called aggregation "the biggest
lesson". That comparison was unfair: the mean is best at k = 1, where it is the same as reading
only the best passage. With each method at its own dev choice of k and T, the three are within
0.005 of each other and of the k = 1 reference. McNemar against k = 1 gives p = 1.0 for both
noisy-OR (b = 18, c = 18) and the most decisive passage (b = 16, c = 15). Noisy-OR was chosen on
dev by 0.003, which is noise. What the first draft really showed is that averaging many neutral
passages hurts, not that noisy-OR helps.

**A5.** The fine-tuned NLI checkpoint has seen MNLI, FEVER-NLI and ANLI, while plain DeBERTa has
not. This ablation therefore measures what prior NLI training brings: +0.18 macro-F1 with 687
training claims. It is not a fair comparison of two models trained on the same data, and I do not
present it as one.

**A6.** NEI claims have no gold evidence, so perfect evidence cannot change them; I compare on the
188 claims that have some. Gold sentences alone fix 24 of the 47 errors and create 5 (0.851,
p = 0.0005). My first oracle changed two things at once: it gave the gold sentences and removed the
other passages. The middle condition keeps the same k passages and only replaces each gold
abstract's passage by its gold sentences (or puts the gold sentences in place of the last passage
when no gold abstract was retrieved). It reaches the same 0.851 (21 errors fixed, 2 created,
p < 0.001). Removing the other passages therefore adds nothing.

### 4.4 Where the remaining errors come from (RQ1)

Table 4 – The 188 claims with evidence, grouped by what the verifier actually read (k = 3).

| Group | Claims | Accuracy | Errors | Fixed by gold sentences alone |
| --- | --- | --- | --- | --- |
| Read all gold sentences | 95 | 0.768 | 22 | 12 |
| Read some gold sentences | 62 | 0.839 | 10 | 2 |
| Read the gold abstract, no gold sentence | 16 | 0.625 | 6 | 5 |
| Gold abstract not retrieved | 15 | 0.400 | 9 | 5 |

On average the verifier reads 67% of the gold sentences. The largest group of errors, 22 of 47,
comes from claims where it had **every** gold sentence. Missing sentences explain only 15 errors
(6 + 9). For the 22, the three oracle conditions separate the causes:

- Keeping the same passages but cutting the gold passage down to its gold sentences fixes 10 of
  them (accuracy 0.768 → 0.874 on the 95 claims of the group).
- Also removing the other two passages fixes only 2 more (0.895).

So the verifier is not mainly distracted by the other passages. It is misled by the one or two
sentences that the picker adds **next to** the gold sentence in the same passage. My first draft
said "the errors are in sentence selection" because the gold-only oracle helps; that was half
right. The picker finds the right sentences, but it also adds sentences that change the verdict.
Two consequences:

- Precision of the picked sentences matters as much as their recall. A smaller passage, or the
  verifier scoring each sentence before they are joined, is the most promising fix.
- Retraining with the cross-encoder as the sentence picker, as at test time, gives 0.700 and
  0.739 against 0.685 and 0.707 for the same seeds trained with the lexical picker (McNemar
  p = 0.34 and 0.26). **[S6c: seed 2026]** Both seeds go up, but neither difference is
  significant, so the train/test mismatch of Section 3.2 costs at most a few points.

**Train/test overlap.** 177 of the 300 test claims cite an abstract that a training claim also
cites. They get 0.723 macro-F1, against 0.607 for the others. 76 claims have a near-duplicate
training claim (word Jaccard ≥ 0.7); they get 0.721 against 0.659. The verifier may partly
recognise abstracts it was trained on, or these abstracts may simply be easier. With this split I
cannot tell the two apart. In either case, 0.61 is the more honest estimate for claims about
unseen abstracts.

### 4.5 Calibration and abstention (RQ2)

Before scaling, the verifier is over-confident (ECE 0.260). Temperature scaling (T = 2.42) cuts
the ECE to 0.141, but the area under the risk-coverage curve gets slightly worse (0.142 → 0.153).
Scaling before noisy-OR changes how the claims are ranked by confidence, so the confidences are
better calibrated but no better at sorting right answers from wrong ones.

Table 5 – Abstention after scaling. An alert is a REFUTED or NEI decision. Only the 0.5 row was
chosen on dev; the other rows are read on test and are only indicative.

| Threshold | Coverage | Selective accuracy | Alert precision | Alert recall |
| --- | --- | --- | --- | --- |
| 0.0 | 1.000 | 0.683 | 0.841 | 0.750 |
| 0.5 (dev) | 0.980 | 0.694 | 0.850 | 0.739 |
| 0.7 | 0.823 | 0.753 | 0.876 | 0.642 |
| 0.8 | 0.697 | 0.794 | 0.905 | 0.540 |

The threshold chosen on dev does not transfer. Dev is easier than test (macro-F1 0.83 vs 0.68), so
0.5 already reached the target there. On test the system abstains on 2% of the claims only. Right
answers have a mean confidence of 0.86 and wrong ones 0.75, but 43 of the 95 wrong answers still
have a confidence of at least 0.8. A confidence threshold alone will not catch confident errors.

### 4.6 Stress tests (RQ3)

Table 6 – Numeric contrast set v2, verifier given the evidence. "Originals" is the share of
supported claims still SUPPORTED; "edits" is the share of edited claims no longer SUPPORTED.
VitaminC: 200 human-written pairs (95% interval about ±0.06 on edits).

| System | VitaminC: originals | VitaminC: edits caught | Climate: originals | Climate: edits caught |
| --- | --- | --- | --- | --- |
| Fine-tuned | 0.945 | 0.685 [0.615, 0.750] | [HAND CHECK] | [HAND CHECK] |
| Fine-tuned + quantity check v1 | 0.100 | 0.930 | [HAND CHECK] | [HAND CHECK] |
| Fine-tuned + quantity check v2 | 0.900 | 0.830 [0.780, 0.880] | [HAND CHECK] | [HAND CHECK] |
| Zero-shot NLI | 0.740 | 0.915 [0.875, 0.950] | [HAND CHECK] | [HAND CHECK] |
| Rules | 0.095 | 0.895 | [HAND CHECK] | [HAND CHECK] |

On real pairs, the fine-tuned verifier keeps 95% of the correct claims but lets 32% of the changed
quantities through. Zero-shot NLI catches more changes (92%) but rejects 26% of the correct claims.
Counting a pair as right only when both claims are, the two are close (0.63 vs 0.66). Fine-tuning on
SciFact made the verifier more willing to say SUPPORTED, which helps on SciFact and hurts here.

My first quantity check (v1) failed on VitaminC. Most VitaminC claims state a bound or a rounded
value ("less than 30 million speakers" for 21,811,600). v1 looked for the same number in the
passage, so it rejected 90% of the correct claims. I wrote v2 (Section 3.2) after reading these
failures, then refined it on 200 VitaminC **dev** pairs only:

- bare numbers are skipped, because they were mostly dates and titles ("March 20, 2020",
  "The Equalizer 2");
- counted nouns (cases, deaths, people) share one unit;
- a lower bound accepts any larger value.

On dev it keeps 0.94 of the correct claims (0.96 without it) and catches 0.855 of the edits (0.67).
I froze it and scored it once on the test pairs: it keeps 0.90 of the correct claims and catches
0.83 [0.78, 0.88] of the edits, against 0.945 and 0.685 for the verifier alone. So it recovers
about half of the missed changes, for 4.5 points of correct claims.

On the rule-made negation and direction edits, the fine-tuned model flags 97% and 88%
(zero-shot: 92% and 98%). These edits were not checked by hand, so I only report them as an
indication. On Climate-FEVER, a new domain, the fine-tuned verifier keeps a clear lead (macro-F1
0.522 vs 0.405 zero-shot and 0.386 rules). On LLM-AggreFact, fine-tuning does not help on average
(Table A1). On the French set the verifier gets 57 of 60 right.

### 4.7 Multi-hop claims (RQ4)

Table 7 – HoVer, 600 dev claims, gold articles given (chance = 0.5). The interval is about ±0.04 on
All.

| Reader | One by one | Together | 2 / 3 / 4 hops (together) |
| --- | --- | --- | --- |
| Zero-shot NLI | 0.613 | **0.723** | 0.815 / 0.690 / 0.665 |
| My SciFact verifier | 0.620 | 0.677 | 0.740 / 0.660 / 0.630 |
| Fine-tuned on HoVer (upper bound, 3 seeds) | 0.556 | 0.857 ± 0.003 | 0.865 / 0.862 / 0.843 |
| Claim only (TF-IDF + LR) | 0.562 | – | – |

The fair comparison is the zero-shot reader, because nothing in it was trained on HoVer. Reading the
articles together raises its accuracy from 0.613 to 0.723 (McNemar b = 144, c = 78, p < 0.001).
Read one by one, accuracy falls from 0.68 at 2 hops to 0.58 at 3 and 4: per-article scores cannot
recover a link that no single article states. Cutting each article to the joint-reader length
gives the same one-by-one accuracy, so the gain does not come from shorter inputs.

The HoVer-tuned reader (0.857) is an upper bound, not a headline. It is trained on HoVer claims
written with the same templates as the test claims. The claim-only control already reaches 0.562,
so part of its gain may come from wording patterns, not from reading. With 3 distractor articles
it drops to 0.744.

End to end, retrieval is the bottleneck. All the needed articles are in the top 10 for 74%, 21%
and 3% of the 2-, 3- and 4-hop claims. The best end-to-end setting (iterative retrieval, joint
reading, top 5) reaches 0.648 [0.608, 0.687], against 0.538 for ClaimGuard's one-by-one reading.
The second retrieval round adds +0.016 (p = 0.11), which is no evidence of a gain.

## 5. Error Analysis

### 5.1 Protocol

I analyse 110 errors: all 95 errors of the main system on the SciFact test split, and 15
Climate-FEVER errors drawn at random among 604. My first analysis was made on a sheet that showed
only the most decisive passage and no gold sentence. Several of its labels could not be true: of
the 25 SciFact errors labelled "wrong sentences", 9 are NEI claims, which have no gold sentence at
all, and 8 had all their gold sentences read. Its provenance also could not be shown to be mine
alone. I withdrew it (`results/annotation/withdrawn/`) and annotated again, from scratch.

The new sheet shows, for each error:

- the claim, the gold label and the prediction;
- the three passages the verifier read, with its probabilities for each;
- the gold sentences;
- a computed column saying how many gold sentences were read.

I gave each error two labels from closed lists, with the definitions in the sheet:

- **stage**, where the pipeline went wrong: not retrieved, sentences missed, verifier, NEI
  distractor, or questionable gold label;
- **phenomenon**, what made the claim hard: quantity, negation or direction, specificity (a related
  but different population or outcome), vocabulary, several sentences needed, causal or hedged
  wording, or other.

I annotated the 110 errors on **[ANN: date]**. One week later (**[ANN: date]**), I annotated 30 of
them again, drawn at random and shown in another order without the first labels. Cohen's κ is
**[ANN]** for the stage and **[ANN]** for the phenomenon (`results/kappa.json`, bootstrap
intervals included). One annotator cannot measure how well another person would agree.

### 5.2 Quantitative breakdown

Table 8 – Errors by stage and phenomenon (110 errors, my first pass; `results/errors_table.md`).

| Stage \ phenomenon | Quantity | Negation/direction | Specificity | Vocabulary | Several sentences | Causal/hedge | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Not retrieved | 0 | 2 | 3 | 0 | 1 | 0 | 6 |
| Sentences missed | 3 | 1 | 1 | 0 | 0 | 0 | 5 |
| Verifier (gold read) | 2 | 13 | 3 | 3 | 1 | 0 | 22 |
| NEI distractor | 4 | 0 | 41 | 0 | 0 | 6 | 51 |
| Questionable label | 3 | 7 | 10 | 0 | 3 | 3 | 26 |
| **Total** | 12 | 23 | 58 | 3 | 5 | 9 | 110 |

These facts do not depend on my labels:

- **NEI claims fail most.** On SciFact the error rate is 43% for NEI claims (48 of 112), 34% for
  REFUTED (22 of 64) and 20% for SUPPORTED (25 of 124). The most frequent confusion is
  NEI → SUPPORTED.
- **The gold sentences were read in about half of the errors with evidence.** In 22 of the 47
  errors on claims with evidence, every gold sentence was in what the verifier read (Table 4).
  These errors cannot be sentence-selection errors.
- **The errors are confident.** 43 of the 95 SciFact errors have a confidence of at least 0.8, so
  they would pass the threshold of Table 5.
- **Quantities are rare in natural errors.** Only 12 of the 110 errors are labelled "quantity", and
  only 4% of the test claims contain a quantity with a unit. The contrast set (Section 4.6) tests
  the opposite question: does the verdict change when only the value changes?

**[ANN: 4–6 sentences reading Table 8. Which stage × phenomenon cells dominate? Does "verifier" go
with "specificity"? Do the NEI distractor errors share one phenomenon? How do the 15 Climate-FEVER
errors differ?]**

### 5.3 Qualitative analysis: one example per category

**[ANN: for each phenomenon category, choose one error from your sheet and describe it in 2–3
sentences: the claim, what the verifier read, why it failed. Check every fact in the sheet: the decisive passage is the one with the highest
probability for the predicted label, not always the first one.]**

- *Quantity.* [ANN]
- *Negation or direction.* [ANN]
- *Specificity.* [ANN]
- *Vocabulary.* [ANN]
- *Several sentences.* [ANN]
- *Causal or hedged wording.* [ANN]
- *Questionable gold label.* [ANN]

### 5.4 A fix tested before and after

The error analysis points to confident SUPPORTED verdicts that the passage does not fully back, and
the contrast set to quantities. So I added the two checks of Section 3.2 and measured them on the
saved predictions, with no new training:

- **Quantity check, SciFact test.** v2 turns 1 SUPPORTED verdict into UNSURE, and it was an error
  (claim 491, "by the age of 14 years", gold NEI). No correct verdict is lost. The effect is small
  because SciFact rarely hinges on a value.
- **Quantity check, VitaminC test pairs.** v1 raises the edits caught from 0.685 to 0.93 but drops
  the correct claims kept from 0.945 to 0.10, so it is unusable. v2, tuned on dev only, gives
  0.83 and 0.90 (Table 6).
- **Conflict check, SciFact test.** It fires on 7 claims, all predicted SUPPORTED. 5 of them were
  errors (3 gold REFUTED, 2 gold NEI). The decision tells the user to read both passages instead of
  showing a confident SUPPORTED.
- **Conflict check, Climate-FEVER.** On DISPUTED claims, given one supporting and one refuting
  sentence, it fires for 23% (36 of 154). With two sentences of the same label it fires for 3.4%
  (SUPPORTS, 471 claims) and 1.2% (REFUTES, 165 claims). It is specific but misses most conflicts,
  because the verifier often reads the refuting sentence as NEI.

Neither check changes the macro-F1, which is computed on the labels. They change what the user is
told.

### 5.5 What the errors tell me

1. **The verifier takes the right topic for proof.** For NEI claims it reads a related passage as
   support; for claims with evidence, extra sentences next to the gold one change its verdict
   (Section 4.4). Both point to the same fix, still open: train with hard negatives taken from the
   gold abstract itself, so that the model learns that the right topic is not enough.
   **[ANN: support with Table 8.]**
2. **Confident errors need evidence shown, not a threshold.** The demo always shows the passage
   behind the verdict.
3. **Quantities are a hidden risk, and a naive rule does not fix them.** They are rare in SciFact
   errors but central in banking documents. The verifier lets a third of real quantity changes
   through. An exact-match rule rejects correct rounded claims; a rule that reads bounds and
   precision recovers about half of the missed changes for a small cost.

## 6. Discussion

**What the project shows.** Retrieval works well on SciFact. The verifier has the right abstract
for 92% of the claims that have one, and the reranker brings no measurable end-to-end gain. The
remaining errors happen after retrieval: extra sentences around the right one, and passages on the
right topic read as proof. Fine-tuning a 184M-parameter
NLI model on 687 claims gives a verifier that I cannot separate from a 7B LLM judge on this test
set, at a quarter of the time. Two results of my first draft did not survive a fair comparison:
aggregation gives no measurable gain, and the oracle gain is not about finding the gold sentences,
since the picker usually finds them. It comes from removing the sentences read next to them.

**Ethical considerations.** **[Your text, kept word for word. Two things to fix yourself: it says
"we" while the rest says "I", and "we wrote the 60 claims ourselves" is not accurate, because the
French set was drafted with an AI assistant.]** When ClaimGuard says SUPPORTED, it means the documents we gave it back
up the claim. If a product sheet lists the wrong rate, a claim that repeats that rate can still get
a SUPPORTED verdict. It's easy to read that label as proof that the rate is correct, especially when
the score is high. In our review, 44 of the 110 wrong answers had a confidence score of at least
0.8. Someone should always read the original passage before making a decision based on the result.
SciFact uses English biomedical texts, and we wrote the 60 claims in our French banking set
ourselves. We'd need more testing before we could expect similar results in other languages or
fields. ClaimGuard runs locally without calling any external APIs, but the audit log still saves the
claims people enter. A company using it should decide how long to keep those claims and delete them
when that time is up.

**Limitations.**

1. The system measures faithfulness to the documents, not truth.
2. With 300 test claims, a difference must be about 0.06 macro-F1 to be detected.
3. 59% of the test claims share an abstract with a training claim (Section 4.4).
4. Dev is easier than test, so values tuned on dev, the threshold above all, are optimistic.
5. SciFact annotations are incomplete, so some hard negatives may be real evidence.
6. The French set is small and was drafted with an AI assistant.
7. The negation and direction edits are rule-made and not checked by hand.
8. There is one annotator. The κ measures my own consistency over a week, not agreement between
   two people.
9. The demo and the MCP server read passages one by one, which fits single-document claims only.
10. Pronouns are not resolved when an answer is split into sentences.

## 7. Conclusion

- **RQ1.** Retrieval is not the bottleneck on SciFact, and the reranker adds nothing measurable end
  to end (A2). Giving the verifier exactly the gold sentences fixes half of its errors, even with
  the same distractor passages: what limits it is the extra sentences picked next to the gold
  ones, and passages on the right topic taken as proof (Section 4.4). Combining passages brings no
  measurable gain over reading the best one (A4).
- **RQ2.** Calibration helps the numbers (ECE −46%) but not the decision. The dev threshold
  abstains on 2% of test claims, and half of the errors are made with a confidence of 0.8 or more.
  Showing the passage is more useful than a threshold.
- **RQ3.** Partly. The verifier catches most negation and direction edits, but lets 32% of real
  quantity changes through. A quantity check that reads bounds and precision brings this down to
  17%, and keeps 90% of the correct claims instead of 95%.
- **RQ4.** Yes. Reading the articles one by one fails on multi-hop claims. Reading them together
  raises zero-shot accuracy from 0.61 to 0.72, but end to end, retrieval of the 3rd and 4th article
  remains the limit.

**Future work.** Smaller passages, or scoring each sentence before joining them; training with hard
negatives drawn from the gold abstract; calibration per claim
type (a confidence on an amount is not the same as on a description); a small LLM to split answers
into claims and resolve pronouns; multi-hop dense retrieval (Xiong et al., 2021); and a comparison
with MiniCheck on the full LLM-AggreFact benchmark.

## References

1. Cormack, G., Clarke, C., Büttcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR.
2. Diggelmann, T., Boyd-Graber, J., Bulian, J., Ciaramita, M., Leippold, M. (2020). CLIMATE-FEVER: A Dataset for Verification of Real-World Climate Claims. arXiv:2012.00614.
3. Gardner, M., et al. (2020). Evaluating Models' Local Decision Boundaries via Contrast Sets. Findings of EMNLP.
4. Geifman, Y., El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. NeurIPS.
5. Guo, C., Pleiss, G., Sun, Y., Weinberger, K. (2017). On Calibration of Modern Neural Networks. ICML.
6. He, P., Gao, J., Chen, W. (2023). DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing. ICLR.
7. Jiang, Y., Bordia, S., Zhong, Z., Dognin, C., Singh, M., Bansal, M. (2020). HoVer: A Dataset for Many-Hop Fact Extraction And Claim Verification. Findings of EMNLP.
8. Karpukhin, V., et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. EMNLP.
9. Laban, P., Schnabel, T., Bennett, P., Hearst, M. (2022). SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization. TACL.
10. Laurer, M., van Atteveldt, W., Casas, A., Welbers, K. (2024). Less Annotating, More Classifying: Addressing the Data Scarcity Issue of Supervised Machine Learning with Deep Transfer Learning and BERT-NLI. Political Analysis.
11. Min, S., et al. (2023). FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation. EMNLP.
12. Nguyen, T., et al. (2016). MS MARCO: A Human Generated MAchine Reading COmprehension Dataset. arXiv:1611.09268.
13. Nie, Y., Williams, A., Dinan, E., Bansal, M., Weston, J., Kiela, D. (2020). Adversarial NLI: A New Benchmark for Natural Language Understanding. ACL.
14. Nogueira, R., Cho, K. (2019). Passage Re-ranking with BERT. arXiv:1901.04085.
15. Qwen Team (2024). Qwen2.5 Technical Report. arXiv:2412.15115.
16. Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval.
17. Schuster, T., et al. (2019). Towards Debiasing Fact Verification Models. EMNLP.
18. Schuster, T., Fisch, A., Barzilay, R. (2021). Get Your Vitamin C! Robust Fact Verification with Contrastive Evidence. NAACL.
19. Tang, L., Laban, P., Durrett, G. (2024). MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents. EMNLP.
20. Thorne, J., Vlachos, A., Christodoulopoulos, C., Mittal, A. (2018). FEVER: a Large-scale Dataset for Fact Extraction and VERification. NAACL.
21. Wadden, D., et al. (2020). Fact or Fiction: Verifying Scientific Claims. EMNLP.
22. Wadden, D., et al. (2022). MultiVerS: Improving Scientific Claim Verification with Weak Supervision and Full-Document Context. Findings of NAACL.
23. Williams, A., Nangia, N., Bowman, S. (2018). A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference. NAACL.
24. Xiao, S., Liu, Z., Zhang, P., Muennighoff, N. (2023). C-Pack: Packaged Resources To Advance General Chinese Embedding. arXiv:2309.07597.
25. Xiong, W., et al. (2021). Answering Complex Open-Domain Questions with Multi-Hop Dense Retrieval. ICLR.
26. Yang, Z., et al. (2018). HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering. EMNLP.

## AI use statement

**[Rewrite this so it matches exactly what happened.]** I used Claude (Anthropic) as a coding
assistant for most of the code, the Kaggle notebooks and the evaluation scripts. I also used it to
draft parts of this report, which I then rewrote, and to review the project. It wrote the first
draft of the French banking set **[say whether you then checked every item yourself]**. The error annotation of Section 5
and the hand check of the numeric contrast set are my own work, done without AI. The first
annotation, whose provenance I could not show, was withdrawn. The only language models in the
results are the systems being evaluated.

## Appendix

Table A1 – LLM-AggreFact, balanced accuracy, 100 claims per sub-dataset.

| Sub-dataset | Fine-tuned | Zero-shot NLI | Rules |
| --- | --- | --- | --- |
| AggreFact-CNN | 0.583 | **0.739** | 0.522 |
| AggreFact-XSum | 0.603 | 0.666 | **0.677** |
| TofuEval-MediaS | 0.638 | **0.686** | 0.610 |
| TofuEval-MeetB | **0.796** | 0.795 | 0.762 |
| Wice | 0.659 | **0.712** | 0.512 |
| ExpertQA | 0.574 | 0.539 | **0.586** |
| ClaimVerify | **0.732** | 0.695 | 0.657 |
| FactCheck-GPT | 0.733 | **0.740** | 0.584 |
| Lfqa | **0.860** | 0.800 | 0.716 |
| RAGTruth | **0.769** | 0.748 | 0.680 |
| Reveal | **0.850** | 0.812 | 0.664 |
| **Mean** | 0.709 | **0.721** | 0.634 |

Table A2 – Verifier on CPU (5 passages per claim, 30 runs); accuracy on 209 gold-evidence pairs.
INT8 broke the accuracy for 11% of speed, so I kept FP32.

| Version | Size | p50 | Accuracy |
| --- | --- | --- | --- |
| FP32 (184M parameters) | 738 MB | 1,037 ms | **0.856** |
| INT8 dynamic, all linear layers | 481 MB | 918 ms | 0.407 |
| INT8 dynamic, feed-forward only | 568 MB | 949 ms | 0.455 |

Table A3 – Dev macro-F1 of the verifier (gold evidence), batch size 16, one seed. The best setting
beats the default (2e-5, 5 epochs) by 0.003, less than the seed noise, so I kept the default.

| Learning rate | 3 epochs | 5 epochs |
| --- | --- | --- |
| 1e-5 | 0.824 | 0.842 |
| 2e-5 | 0.829 | 0.855 |
| 5e-5 | **0.858** | 0.855 |

![Figure A1 – Reliability diagram before and after temperature scaling (left), risk-coverage curve (right).](../results/figures/calibration.png){width=90%}

![Figure A2 – Errors by stage and phenomenon (110 errors). [ANN: regenerated by make tables]](../results/figures/errors.png){width=85%}

![Figure A3 – The demo: each claim of an answer is underlined by decision; the margin shows the passage read and, for a contradicted claim, the words that differ.](../results/figures/demo.png){width=100%}
