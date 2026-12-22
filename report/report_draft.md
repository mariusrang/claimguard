---
title: "ClaimGuard: Evidence-Based Claim Verification with Abstention"
author: "Marius Rang — NLP final project, topic 2 (Fact Verification with Evidence Retrieval)"
geometry: margin=2.2cm
fontsize: 10.5pt
---

## Abstract

Language models write fluent answers that their sources do not always support. ClaimGuard checks a
claim against a document collection and returns SUPPORTED, REFUTED or NOT ENOUGH INFO with its
evidence, abstains (UNSURE), or flags sources that disagree (CONFLICT). It combines hybrid
retrieval, cross-encoder reranking, a DeBERTa-v3 NLI verifier fine-tuned on SciFact and a
calibrated decision step. On my SciFact test split it reaches 0.693 ± 0.012 macro-F1 over three
seeds (0.676 for the calibrated main run), against 0.609 for a zero-shot NLI verifier and 0.671 for
a 7B LLM judge that is four times slower. The gain over zero-shot comes from abstracts seen in
training: on the 123 test claims about unseen abstracts the two are close (0.607 vs 0.595). Most
errors happen after retrieval: in 22 of 47 errors on claims with evidence the verifier read every
gold sentence, and removing the extra sentences picked around them fixes 10. Calibration halves the
calibration error, but no threshold I tested reliably reaches 90% alert precision. A quantity
check cuts the number changes missed on VitaminC from 32% to 17%. On HoVer, reading multi-hop
evidence jointly raises zero-shot accuracy from 0.61 to 0.72.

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

## 2. Related Work

**Fact verification.** FEVER (Thorne et al., 2018) defined the task at scale; SciFact (Wadden et
al., 2020) moved it to scientific abstracts with sentence rationales, and Climate-FEVER (Diggelmann
et al., 2020) to real climate claims. Claims alone already predict FEVER labels (Schuster et al.,
2019), hence my claim-only baseline. VitaminC (Schuster et al., 2021) pairs claims that differ by
one fact, often a number; I use it to test quantities.

**Retrieval and verification.** BM25 (Robertson and Zaragoza, 2009) is a strong lexical baseline;
dense bi-encoders (Karpukhin et al., 2020) such as BGE (Xiao et al., 2023) match meaning; Reciprocal
Rank Fusion (Cormack et al., 2009) merges rankings; cross-encoders trained on MS MARCO (Nogueira and
Cho, 2019; Nguyen et al., 2016) rerank. Verification is close to NLI, and models trained on MultiNLI
and ANLI (Williams et al., 2018; Nie et al., 2020) transfer well (Laurer et al., 2024). DeBERTa-v3
(He et al., 2023) is a strong pair encoder. MultiVerS (Wadden et al., 2022) reads the whole abstract.

**Multi-hop, LLM outputs, calibration.** HoVer (Jiang et al., 2020) builds claims that need 2 to 4
Wikipedia articles from HotpotQA (Yang et al., 2018); multi-hop dense retrieval (Xiong et al., 2021)
searches iteratively. FActScore (Min et al., 2023), SummaC (Laban et al., 2022) and MiniCheck (Tang
et al., 2024) check generated text against sources. Temperature scaling (Guo et al., 2017),
selective classification (Geifman and El-Yaniv, 2017) and contrast sets (Gardner et al., 2020)
frame my calibration and stress tests.

**Where this project stands.** My small verifier is not meant to beat MultiVerS or MiniCheck; the
aim is diagnostic, one stage and one oracle condition at a time. My claim-level scores are not
comparable with published abstract-level SciFact results (Section 3.1; Table A9 adds those metrics).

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

**Retrieval and reranking.** Three interchangeable retrievers search title and abstract: BM25
(k1 = 1.5, b = 0.75) with my own inverted index; BGE-small-en-v1.5 with exact cosine search; and a
hybrid that fuses the two top-50 lists with RRF, score(d) = Σ 1 / (60 + rank(d)). A MiniLM
cross-encoder trained on MS MARCO reranks the 50 candidates, keeps the top k, and picks the 3 best
sentences of each as the passage given to the verifier.

**Verification.** DeBERTa-v3-base reads (passage, claim) as an NLI pair. I start from a public
checkpoint trained on MNLI, FEVER-NLI and ANLI and fine-tune it on SciFact pairs: gold rationales
with the claim's label; sentences of the cited abstracts for NEI claims; and one BM25 hard negative
per claim, labelled NEI. Training uses AdamW with warm-up and linear decay and keeps the best dev
epoch. These training pairs pick their sentences lexically, while the cross-encoder picks them at
test time (Section 4.4 tests this mismatch).

**Decision.** Each of the k passages gives a probability vector, after dividing the logits by a
temperature T. I compare three ways to combine them: the mean, the most decisive passage, and a
noisy-OR (P(S) = 1 − Π(1 − pᵢ(S)), likewise for R, P(NEI) = Π pᵢ(NEI), renormalised). Under a
confidence threshold τ the system answers UNSURE. Two checks were added after the error analysis
(tested in Section 5.4); they change the decision shown to the user, never the label used for the
metrics:

- *Quantity check.* A SUPPORTED verdict becomes UNSURE if a quantity of the claim with a unit, a
  scale ("million") or a bound ("at least") is not backed by the supporting passage: an equal
  value at the claim's precision ("21.8 million" for 21,811,600), within 10% for "about", or on the
  right side of a bound, never against the opposite bound ("at most 10%" vs "a minimum of 10%").
- *Conflict check.* If one passage supports and another contradicts, each with probability ≥ 0.5,
  the decision becomes CONFLICT.

### 3.3 Baselines

(1) Majority class; (2) claim only: TF-IDF and logistic regression, no evidence; (3) rules: word
overlap, number and negation mismatch; (4) BM25 with the NLI checkpoint, not fine-tuned; (5) an LLM
judge, Qwen2.5-7B-Instruct in 4-bit (Qwen Team, 2024), which reads the same evidence and answers
with one letter whose logits I read.

### 3.4 Stress tests

**Numeric contrast set (v2).** My first contrast set edited any digit of a claim. A hand check
showed that 15 of its 20 "number" edits were not quantity edits: for example, GATA-3 became
GATA-5.5. I withdrew it for numbers. Version 2 only uses quantities with a unit, from two sources:

- *VitaminC.* Real contrast pairs (Schuster et al., 2021): the same evidence with one claim it
  supports and one it refutes, written by annotators. I keep the pairs where the two claims differ
  in a quantity with a unit, and draw 200 of them at random (seed 13).
- *Climate-FEVER.* Rule-made value or bound edits of 39 supported claims. My hand check
  (`results/contrast_v2_review.xlsx`) kept only 6: in the other 33 the "supporting" sentence does
  not back the claim's number. I report no score on 6 pairs; the numeric test rests on VitaminC.

**Negation and direction edits.** These come from the first contrast set (64 negation and 41
direction edits). They are made by rules; I read all 105 and kept the 93 that state the opposite of
the original claim (`results/negation_review.xlsx`).

**French banking set.** 60 claims on 20 invented documents, 20 per label. The documents and
claims were drafted with an AI assistant. I reviewed the set with the assistant and corrected one label (`data/french_bank/README.md`). The set only shows that the pipeline runs on French text.

**Climate-FEVER.** 1,381 claims (DISPUTED removed), each with its five evidence sentences given.
There is no fine-tuning on this domain.

### 3.5 Evaluation protocol and tuning

**Tuning.** Only dev is used to choose the learning rate and epochs (6 settings, Table A8), k ∈ {1, 3, 5, 10},
the aggregation, T (fitted for each k and aggregation on claim-level probabilities) and τ (the
smallest value reaching 0.9 alert precision on dev); see `results/calibration.json`. One choice was
revised after seeing test numbers: T was first fitted on passage pairs, which made the test ECE
worse. The 3 sentences per passage and the RRF constant 60 (Cormack et al., 2009) were never tuned.

**Metrics and statistics.** Retrieval: recall@k, precision@k and MRR on the 188 test claims with
evidence. End to end: accuracy, macro-F1, a FEVER-style score (right label and a gold abstract
among the evidence; not the official FEVER score, which checks sentences) and evidence-sentence F1. Calibration: ECE (10 bins), risk-coverage (AURC),
alert precision and recall. Intervals are 95% bootstrap intervals; paired systems are compared
with McNemar's exact test, which compares right and wrong answers, not macro-F1 (for that I use
the paired bootstrap). With about 40 tests, I report Holm-adjusted p-values for the main run and
count only those below 0.05, or a result that holds for all 3 seeds, as evidence. A large p-value means **no evidence of a difference** on 300
claims, where a difference must be about 0.06 macro-F1 to be detected.

### 3.6 Multi-hop extension

ClaimGuard reads each passage on its own, which cannot work when no single document proves a claim.
I added a *joint reader*, which concatenates the articles into one premise with an equal share of
a 330-word budget (to fit the 512-token window), and an *iterative retriever*, which adds the title and first sentence of the
two best articles to the claim and searches again. I sample 600 HoVer dev claims (100 per number of
hops and label) as a test set, with a retrieval pool of 49,903 articles built from these claims
only, and compare three readers: the zero-shot NLI model, my SciFact verifier, and a joint reader
fine-tuned from it on 3,780 HoVer training claims (3 seeds).

## 4. Experiments

All GPU runs used a free Kaggle T4. Per-claim predictions are saved, so every table can be
recomputed on CPU (`scripts/reanalysis.py`).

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

BM25 is already strong (R@5 = 0.859), since SciFact claims reuse the words of their abstract.
Dense + rerank gains +0.076 R@5 over it (paired permutation test, p = 0.0007). With k = 3 the
verifier sees a gold abstract for 92% of the claims that have one.

### 4.2 Main results and baselines

Table 2 – End to end, SciFact test (300 claims). The time is the median per claim for the whole
pipeline on a T4, each system at its own k chosen on dev. Brackets are bootstrap intervals of a
single run. The 3-seed row (mean ± std at T = 1) gives the headline of the abstract; the main run
(seed 13, T = 2.42, the deployed calibration) is the one used in every paired test and later table.

| System | Accuracy | Macro-F1 [95% CI] | FEVER-style | Ev. F1 | Time |
| --- | --- | --- | --- | --- | --- |
| Majority class | 0.413 | 0.195 [0.176, 0.212] | – | – | – |
| Claim only (TF-IDF + LR) | 0.437 | 0.401 [0.345, 0.457] | – | – | – |
| Rules | 0.517 | 0.475 [0.422, 0.533] | 0.473 | 0.273 | – |
| BM25 + zero-shot NLI | 0.580 | 0.570 [0.515, 0.625] | 0.543 | 0.253 | 0.05 s |
| Full retrieval + zero-shot NLI | 0.617 | 0.609 [0.550, 0.667] | 0.583 | 0.340 | 0.37 s |
| Full retrieval + LLM judge (Qwen-7B) | 0.687 | 0.671 [0.612, 0.722] | 0.643 | 0.350 | 1.72 s |
| **ClaimGuard**, 3 seeds (T = 1) | 0.701 ± 0.012 | **0.693 ± 0.012** | 0.672 | 0.329 | – |
| ClaimGuard main (seed 13, T = 2.42) | 0.683 | 0.676 [0.620, 0.726] | 0.663 | 0.308 | 0.42 s |

Without any evidence, the claim-only baseline already doubles the majority class. Against zero-shot
NLI, the main system gains +0.067 macro-F1 (paired bootstrap [+0.009, +0.124]), but its McNemar test
does not survive the Holm correction (p = 0.04, adjusted 0.20), and on the 123 claims whose
abstracts were never cited in training the gap is +0.012 [−0.091, +0.112] (0.607 vs 0.595; the
3 seeds give 0.62, 0.71, 0.64). Fine-tuning mostly helps on abstracts seen in training. Against the
7B judge I see no evidence of a difference (+0.005 [−0.055, +0.064]); this is not a proof of
equivalence. The judge is 4 times slower end to end. On CPU the main
system takes 5.9 s per claim, 5.1 s of which is reranking (Table A7).

### 4.3 Ablations

Table 3 – Ablations of the main system (macro-F1 on test unless stated).

| Ablation | Conditions | Result |
| --- | --- | --- |
| A2 reranker × sentence picker | rerank + cross-encoder / rerank + lexical / no rerank + cross-encoder / no rerank + lexical | 0.676 / 0.680 / 0.697 / 0.676 |
| A3 passages k | 1 / 3 / 5 / 10 | 0.678 / 0.676 / 0.675 / 0.667 |
| A4 aggregation, each tuned on dev | mean (k=1) / most decisive (k=3) / noisy-OR (k=3) | 0.678 / 0.681 / 0.676 |
| A5 starting checkpoint | plain DeBERTa-v3 / NLI checkpoint, both fine-tuned on SciFact | 0.509 / 0.693 (3 seeds) |
| A6 evidence (accuracy, 188 claims with evidence) | retrieved / gold sentences + same distractors / gold sentences only | 0.750 / 0.851 / 0.851 |

**A2. The reranker brings no measurable end-to-end gain.** My first draft removed the reranker
and, without meaning to, also changed the sentence picker. The 2 × 2 design separates the two:
no variant differs from the main system (lexical picker p = 1.0; no reranker 0.697, p = 0.34; both
removed p = 1.0). The reranker's retrieval gain does not reach the verdicts, so a CPU deployment
could drop it; I keep it because the main system was chosen on dev before this test.

**A4. No measurable gain from combining passages.** My first draft compared the methods at the k
and T tuned for noisy-OR (mean: 0.369) and called aggregation "the biggest lesson". That was unfair:
each at its own dev choice, the three are within 0.005 of each other and of k = 1 (p = 1.0).

**A7. Sentences per passage, without oracle** (Table A6). One sentence helps when evidence exists
(0.787 vs 0.750 accuracy) but breaks NEI (0.196 vs 0.571): macro-F1 0.514. Five sentences give 0.709
(22 fixed, 11 broken, p = 0.08), better on NEI (0.705), slightly worse with evidence (0.729). Extra
sentences distract and give context at once; n = 5 was not chosen on dev, so the default stays 3.

**A5** measures what prior NLI training brings (+0.18 with 687 claims), not a fair comparison of two
models trained on the same data. **A6** is computed on the 188 claims with evidence. My first
oracle gave the gold sentences and removed the other passages at once. The middle condition keeps
the same k passages and only replaces the gold abstract's passage by its gold sentences: it reaches
the same 0.851 (21 errors fixed, 2 created, p < 0.001). Removing the other passages too gives no
further average gain (24 fixed, 5 created), though not on the same claims; when the gold abstract
was not retrieved, both conditions insert it, so they also change retrieval for those claims.

### 4.4 Where the remaining errors come from (RQ1)

Table 4 – The 188 claims with evidence, grouped by what the verifier actually read (k = 3).

| Group | Claims | Accuracy | Errors | Fixed by gold sentences alone |
| --- | --- | --- | --- | --- |
| Read all gold sentences | 95 | 0.768 | 22 | 12 |
| Read some gold sentences | 62 | 0.839 | 10 | 2 |
| Read the gold abstract, no gold sentence | 16 | 0.625 | 6 | 5 |
| Gold abstract not retrieved | 15 | 0.400 | 9 | 5 |

On average the verifier reads 67% of the gold sentences. The largest group of errors, 22 of 47,
comes from claims where it had **every** gold sentence; missing sentences explain only 15. For the
22, cutting the gold passage down to its gold sentences fixes 10 (accuracy 0.768 → 0.874 on the
group), and also removing the other passages fixes only 2 more. The verifier is therefore misled by
the one or two sentences the picker adds **next to** the gold sentence, not by other passages. My
first draft's "errors are in sentence selection" was half right: the picker finds the right
sentences but adds others that change the verdict, so a smaller passage, or scoring each sentence
before joining them, is the most promising fix. Retraining with the test-time picker gives
0.706 ± 0.031 against 0.693 ± 0.012 for the same seeds (two up, one down, no seed significant), so
the train/test mismatch of Section 3.2 does not explain the errors.

**Train/test overlap.** 177 of the 300 test claims cite an abstract also cited in training; they get
0.723 macro-F1, against 0.607 for the others (near-duplicate claims: 0.721 vs 0.659). The verifier
may recognise abstracts it was trained on, or these abstracts may be easier; I cannot tell the two
apart, so 0.61 is the more honest estimate for unseen abstracts.

### 4.5 Calibration and abstention (RQ2)

Temperature scaling (T = 2.42) cuts the ECE from 0.260 to 0.141, but the area under the
risk-coverage curve gets slightly worse (0.142 → 0.153): scaling before noisy-OR changes how claims
are ranked, so confidences are better calibrated but no better at sorting right from wrong.

Table 5 – Abstention after scaling (an alert is a REFUTED or NEI decision). Only 0.5 was chosen on
dev; the other rows are read on test and are only indicative. Without a threshold, accuracy is
0.683 and alert precision 0.841.

| Threshold | Coverage | Selective accuracy | Alert precision | Alert recall |
| --- | --- | --- | --- | --- |
| 0.5 (dev) | 0.980 | 0.694 | 0.850 | 0.739 |
| 0.7 | 0.823 | 0.753 | 0.876 | 0.642 |
| 0.8 | 0.697 | 0.794 | 0.905 | 0.540 |

The dev threshold does not transfer: dev is easier than test (0.83 vs 0.68), so on test the system
abstains on 2% of claims only. The gap is not due to dev claims citing abstracts seen in training:
dev macro-F1 is 0.828 on those 70 claims and 0.822 on the other 52. Re-tuning k, aggregation, T and
the threshold on those 52 only leaves test macro-F1 at 0.676 and gives a threshold of 0.7 (coverage
0.83, alert precision 0.871), still below 0.9 (`results/dev_unseen.json`). Right answers have a mean confidence of 0.86 and wrong ones 0.75,
but 43 of the 95 wrong answers still have a confidence of at least 0.8.

**A threshold from the target domain.** Since dev does not transfer, I simulated what a deployment
would do: label n test claims, take the lowest threshold that reaches 0.9 alert precision on them,
and score the other claims only (1,000 random draws, `results/abstention_transfer.json`). With
n = 150 the median held-out alert precision is 0.90 (0.85 with the dev threshold) at a median
coverage of 0.69, but the target is met in only 50% of draws (36% with n = 50). A small in-domain
sample removes the bias of the dev threshold, not its variance, so RQ2 remains open.

### 4.6 Stress tests (RQ3)

Table 6 – VitaminC quantity pairs (200 test pairs written by annotators), verifier given the
evidence. "Correct claims kept" is the share still SUPPORTED. "Changes caught" is the share of
changed claims no longer SUPPORTED.

| System | Correct claims kept | Changes caught |
| --- | --- | --- |
| Fine-tuned | 0.945 | 0.685 [0.615, 0.750] |
| Fine-tuned + quantity check v1 | 0.100 | 0.930 |
| Fine-tuned + quantity check v2 | 0.900 | 0.830 [0.780, 0.880] |
| Zero-shot NLI | 0.740 | 0.915 [0.875, 0.950] |
| Rules | 0.095 | 0.895 |

The fine-tuned verifier keeps 95% of correct claims but lets 32% of changed quantities through;
zero-shot NLI catches more (92%) but rejects 26% of correct claims. Fine-tuning on SciFact made the
verifier more willing to say SUPPORTED. My first quantity check (v1) looked for the same number in
the passage and rejected 90% of correct claims, which mostly state a bound or a rounded value
("less than 30 million speakers" for 21,811,600). I designed v2 after reading v1's failures on
these **test** pairs, then refined it on 200 VitaminC dev pairs only: bare numbers (mostly dates and
titles) are skipped, counted nouns share one unit, and a lower bound accepts any larger value. On
test it catches 0.83 of the changes and keeps 0.90 of correct claims: about half of the missed
changes are recovered for 4.5 points of correct claims. Because its design came from test failures,
this test score is not fully held out; the dev scores (0.855 and 0.94) are close to it.

On the 93 negation and direction edits I kept by hand, the fine-tuned model flags 98% and 92%
(zero-shot: 91% and 97%). On Climate-FEVER it keeps a clear lead (macro-F1 0.522 vs 0.405
zero-shot), on LLM-AggreFact fine-tuning does not help on average (Table A1), and on the French set
it gets 57 of 60 right.

### 4.7 Multi-hop claims (RQ4)

Table 7 – HoVer, 600 dev claims, gold articles given (chance = 0.5). The interval is about ±0.04 on
All.

| Reader | One by one | Together | 2 / 3 / 4 hops (together) |
| --- | --- | --- | --- |
| Zero-shot NLI | 0.613 | **0.723** | 0.815 / 0.690 / 0.665 |
| My SciFact verifier | 0.620 | 0.677 | 0.740 / 0.660 / 0.630 |
| Fine-tuned on HoVer (upper bound, 3 seeds) | 0.556 | 0.857 ± 0.003 | 0.865 / 0.862 / 0.843 |
| Claim only (TF-IDF + LR) | 0.562 | – | – |

The fair comparison is the zero-shot reader, since nothing in it was trained on HoVer: reading the
articles together raises its accuracy from 0.613 to 0.723 (McNemar p < 0.001). Read one by one,
accuracy falls from 0.68 at 2 hops to 0.58 at 3 and 4. The HoVer-tuned reader (0.857) is an upper
bound: it is trained on claims written with the same templates, the claim-only control already
reaches 0.562, and it drops to 0.744 with 3 distractor articles. End to end, retrieval is the
bottleneck: all needed articles are in the top 10 for 74%, 21% and 3% of 2-, 3- and 4-hop claims,
and the best setting (iterative retrieval, joint reading) reaches 0.648 against 0.538 for one-by-one
reading.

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

I annotated the 110 errors on 1 December 2026. On 4 December, I reannotated a random sample of 30 of them in a different order with my first labels hidden. I had planned a gap of one week, so memory of the first labels may inflate the agreement. Cohen's κ is 0.86 for the stage (95% bootstrap interval 0.68 to 1.00; 27 of 30 identical) and 0.58 for the phenomenon (0.30 to 0.80; 22 of 30) (`results/kappa.json`). The stage labels are stable. The phenomenon labels are less so: all eight changes involve P3 (specificity), so its boundary with the other phenomena is the least reliable part of the scheme. Table 8 should be read with this in mind. One annotator cannot measure how well another person would agree.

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
  REFUTED (22 of 64) and 20% for SUPPORTED (25 of 124). NEI → SUPPORTED alone is 35 of the 95
  errors (37%); per-class F1 is 0.74 / 0.67 / 0.62 for S / R / NEI (Table A2).
- **The gold sentences were read in about half of the errors with evidence.** In 22 of the 47
  errors on claims with evidence, every gold sentence was in what the verifier read (Table 4).
  The picker did not *miss* evidence there, but it can still fail by *adding* distractor
  sentences: removing them fixes 10 of these 22 (Section 4.4). S2 counts only the first kind.
- **The errors are confident.** 43 of the 95 SciFact errors have a confidence of at least 0.8, so
  they would pass the threshold of Table 5.
- **Quantities are rare in natural errors.** Only 12 of the 110 errors are labelled "quantity", and
  only 4% of the test claims contain a quantity with a unit. The contrast set (Section 4.6) tests
  the opposite question: does the verdict change when only the value changes?

In 41 of the 110 errors, the largest cell in Table 8, I found that the verifier treated a passage on the right topic as evidence for a specific detail of an NEI claim. Of the 22 errors I attributed to the verifier, 13 concerned negation or the direction of an effect, even though the verifier had read relevant gold evidence. I traced only 11 errors to retrieval or sentence selection (6 missing abstracts and 5 missed sentences), consistent with Section 4.4. I questioned 26 benchmark labels, including 22 on SciFact, so the benchmark may understate performance, although my judgment as the sole annotator cannot establish a corrected score. Of the 15 Climate-FEVER errors, I classified 11 as NEI distractors and 4 as questionable labels, the same two categories that accounted for 40 and 22 of the 95 SciFact errors, respectively.

### 5.3 Qualitative analysis: one example per category

- *Quantity.* SciFact 5 reads “1/2000 in UK have abnormal PrP positivity.” The verifier returned NEI after reading the gold sentence, which SciFact labels as evidence for SUPPORTED. I attributed the error to the change of units because 493 per million is about one in 2,028, which rounds to the prevalence in the claim.
- *Negation or direction.* SciFact 1385 reads “cSMAC formation enhances weak ligand signalling.” The verifier returned REFUTED, while SciFact labels the claim SUPPORTED. I questioned the label because the gold sentence says that enhancing cSMAC formation *reduced* the weak peptide’s ability to stimulate T cells.
- *Specificity.* SciFact 132 reads “Aspirin inhibits the production of PGE2.” The system returned SUPPORTED with confidence 0.929, while SciFact labels the claim NEI. I found that the passage driving the prediction discussed aspirin and prostaglandins as a group, while the passage that measured PGE2 used other inhibitors.
- *Vocabulary.* SciFact 832 reads “NFAT4 activation requires IP3R-mediated Ca2+ mobilization.” The verifier returned NEI, while SciFact labels the claim SUPPORTED. I attributed the error to terminology because the verifier read the sentence describing the calcium release NFAT4 requires, but the paper calls IP3R “InsP3 receptors.”
- *Several sentences.* SciFact 239 reads “Cellular aging closely links to an older appearance.” The system returned NEI, while SciFact labels the claim SUPPORTED. I traced the error to the missing cohort study, where one sentence links perceived age to leucocyte telomere length after adjustment for age and sex and the next interprets perceived age as a marker of molecular ageing.
- *Causal or hedged wording.* SciFact 411 reads “Febrile seizures reduce the threshold for development of epilepsy.” The system returned SUPPORTED, while SciFact labels the claim NEI. I found evidence of lasting changes in synaptic communication after febrile seizures, but the same passage describes their contribution to later epilepsy as controversial.
- *Questionable gold label.* SciFact pairs “Statins decrease blood cholesterol.” (1099) with “Statins increase blood cholesterol.” (1100). It labels both claims NEI, while the system returned SUPPORTED for 1099 and REFUTED for 1100. I would assign the same two verdicts as the system because the retrieved review explicitly describes cholesterol lowering as an effect of statins.

### 5.4 A fix tested before and after

The analysis points to confident SUPPORTED verdicts that the passage does not fully back, and the
contrast set to quantities. I measured the two checks of Section 3.2 on the saved predictions,
without new training:

- **Quantity check.** On SciFact test, v2 turns 1 SUPPORTED verdict into UNSURE, an error (claim
  491, gold NEI), and loses no correct verdict. On VitaminC pairs, v1 catches 0.93 of the changes
  but keeps only 0.10 of correct claims; v2 gives 0.83 and 0.90 (Table 6).
- **Conflict check.** On SciFact test it fires on 7 claims, all predicted SUPPORTED, 5 of them errors.
  On Climate-FEVER DISPUTED claims (one supporting and one refuting sentence) it fires for 23%,
  against 3.4% and 1.2% for controls with two sentences of the same label: specific, but it misses
  most conflicts because the verifier often reads the refuting sentence as NEI.

Both checks change the decision shown to the user, never the label scored in Tables 2 to 5, and on
SciFact they touch 6 of the 95 errors and 2 correct answers: no headline metric moves. Their measured value is on the
VitaminC pairs, which were built for this question.

### 5.5 What the errors tell me

1. **The verifier takes the right topic for proof.** For NEI claims it reads a related passage as
   support; for claims with evidence, extra sentences next to the gold one change its verdict
   (Section 4.4). Both point to the same fix, still open: train with hard negatives taken from the
   gold abstract itself, so that the model learns that the right topic is not enough.
   Table 8 has 58 specificity errors: 41 NEI distractors, 10 questionable labels, 3 verifier
   errors with the gold evidence read, and 4 retrieval or selection failures. Since the phenomenon
   κ is 0.58 and every disagreement involves specificity, I rely only on the 41-case cell.
2. **Confident errors need evidence shown, not a threshold.** The demo always shows the passage
   behind the verdict.
3. **Quantities are a hidden risk, and a naive rule does not fix them.** They are rare in SciFact
   errors but central in banking documents. The verifier lets a third of real quantity changes
   through. An exact-match rule rejects correct rounded claims; a rule that reads bounds and
   precision recovers about half of the missed changes for a small cost.

## 6. Discussion

**What the project shows.** Errors happen after retrieval: extra sentences around the right one,
and passages on the right topic read as proof. Fine-tuning mostly pays off on abstracts seen in
training (Table A5), so on new documents a zero-shot NLI checker is a fair default. As deployed,
with its checks, the system decides on 95% of test claims at 0.706 accuracy, withholding 11 errors
and 3 right answers (Table A4).

**Ethical considerations.** When ClaimGuard says SUPPORTED, it means the documents I gave it back up the claim. If a product sheet lists the wrong rate, a claim that repeats that rate can still get a SUPPORTED verdict. In my review, 43 of the 95 wrong answers on SciFact had a confidence score of at least 0.8. I would therefore read the original passage before making a decision based on a verdict, even when the score is high.

SciFact uses English biomedical texts. I used an AI assistant to draft the 20 documents and 60 claims in the French banking set and reviewed them with the assistant. This small, synthetic set gives me too little evidence to generalise to French banking documents in practice. ClaimGuard runs locally without calling external APIs, but its audit log saves the claims people enter. A company using it should set a retention period and delete the claims when that period ends.

**Limitations.** The system measures faithfulness to the documents, not truth. With 300 test claims
a difference must be about 0.06 macro-F1 to be detected, 59% of the test claims share an abstract
with training, and dev is split by claim, not by cited abstract (I measured that this overlap does
not change the dev scores, but the verifier's epoch was still chosen on that dev). Why dev stays
easier than test (0.83 vs 0.68) is open, so no dev number here predicts test. The quantity check was designed after reading test failures. SciFact annotations
are incomplete, the French set is small and AI-drafted, the negation edits were checked by one person only,
and the κ measures one annotator's consistency, not agreement between two people.

## 7. Conclusion

- **RQ1.** Retrieval is not the main bottleneck on SciFact (it is on HoVer); the reranker and
  combining passages add nothing measurable (A2, A4). The gold sentences with the same distractors
  fix 21 errors and create 2 (19 of 47 net): the extra sentences picked next to the gold ones, and
  passages on the right topic taken as proof, limit the verifier (Section 4.4).
- **RQ2.** Calibration helps the numbers (ECE −46%) but not the decision. The dev threshold
  abstains on 2% of test claims, and 43 of the 95 errors (45%) have a confidence of 0.8 or more.
  A threshold picked on 150 labelled in-domain claims meets the precision target in only half of
  the draws. I show the passage because no threshold I tested is reliable.
- **RQ3.** Partly. The verifier catches most negation and direction edits, but lets 32% of real
  quantity changes through. A quantity check that reads bounds and precision, designed after
  reading test failures, brings this down to 17% and keeps 90% of the correct claims instead of 95%.
- **RQ4.** Yes: reading the articles together raises zero-shot accuracy from 0.61 to 0.72, but
  retrieving the 3rd and 4th article remains the limit.

**Future work.** Fewer or sentence-level evidence units, hard negatives from the gold abstract,
calibration per claim type, multi-hop dense retrieval (Xiong et al., 2021).

## References (excluded from the 5 to 10 pages by the guidelines)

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
27. Li, X., Burns, G., Peng, N. (2021). A Paragraph-level Multi-task Learning Model for Scientific Fact-Verification. SDU workshop at AAAI.

## AI use statement

I wrote the project code with help from Claude (Anthropic), which assisted with research, suggested code structure and helped me debug the implementation, Kaggle notebooks and evaluation scripts. I designed the evaluation and decided what needed correcting during my critical review. Claude suggested some of the follow-up experiments, including the oracle with distractors, the 2 × 2 version of A2 and checks on numerical claims.

I wrote the report draft. For this revision, I gave ChatGPT my interpretation of Table 8, my annotations and the points I wanted to make. It checked the selected examples against my spreadsheet, drafted the prose for Sections 5.2 and 5.3 and the supporting sentence in Section 5.5, and edited the protocol, French-set description, ethics discussion and this statement. I used an AI assistant to draft the French banking documents and claims and reviewed the set with it, correcting one label.

I withdrew the earlier error sheet because I could not establish its provenance. I annotated all 110 errors in the replacement first pass myself, without AI, and carried out the second pass on 4 December under the same conditions. I checked the Climate-FEVER numeric contrast set by hand. I also requested a separate AI review of the contrast-set spreadsheet. I recorded the video narration and screen captures myself. The only language models appearing in the reported results are the systems I evaluated.

The session-7 work of 21-22 December (Table A9: the fine-tuned picker, the retrained verifiers, the official SciFact metrics and their code, and the comparison with published systems) was written by Claude at my request, after the hand-in; I ran the GPU part on Kaggle and checked the numbers against `results/session7.json`. I did the blind review of the French set myself.

## Appendix (outside the 10-page limit)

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

![Figure A1 – Reliability diagram before and after temperature scaling (left), risk-coverage curve (right).](../results/figures/calibration.png){width=90%}

![Figure A2 – Errors by stage and phenomenon (110 errors).](../results/figures/errors.png){width=85%}

![Figure A3 – The demo: each claim of an answer is underlined by decision; the margin shows the passage read and, for a contradicted claim, the words that differ.](../results/figures/demo.png){width=100%}

Table A2 – Main run (seed 13, T = 2.42, k = 3, noisy-OR) on SciFact test: confusion matrix
(rows: gold, columns: predicted) and per-class scores (`results/final_review.json`).

| Gold \ Predicted | SUPPORTED | REFUTED | NEI | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| SUPPORTED | **99** | 7 | 18 | 0.692 | 0.798 | 0.742 |
| REFUTED | 9 | **42** | 13 | 0.677 | 0.656 | 0.667 |
| NEI | 35 | 13 | **64** | 0.674 | 0.571 | 0.618 |

Table A3 – How much the "FEVER-style" score depends on what counts as evidence (main run).

| A claim counts as right when… | Score |
| --- | --- |
| the label is right | 0.683 |
| … and a gold abstract was read (FEVER-style score of Table 2) | 0.663 |
| … and at least one gold sentence was read | 0.630 |
| … and every gold sentence was read (stricter than FEVER) | 0.457 |

Table A4 – The deployed system on SciFact test: threshold 0.5, conflict check and quantity check
applied as in the app, to the same predictions as Table 2.

| Decision | Claims |
| --- | --- |
| SUPPORTED / REFUTED / NEI shown | 133 / 59 / 94 (coverage 0.953) |
| UNSURE (threshold) / UNSURE (quantity) / CONFLICT | 6 / 1 / 7 |
| Accuracy on the decided claims (no checks: 0.683 on all) | 0.706 |
| Errors withheld / right answers withheld | 11 / 3 |
| Precision of SUPPORTED at confidence ≥ 0.8 | 0.808 (104 claims) |

Table A5 – Macro-F1 on the 123 test claims whose cited abstracts were never cited in training,
with 95% bootstrap intervals (seen abstracts in the last column).

| System | Unseen abstracts | Seen |
| --- | --- | --- |
| ClaimGuard main (seed 13, T = 2.42) | 0.607 [0.511, 0.690] | 0.723 |
| ClaimGuard seeds 13 / 42 / 2026 (T = 1) | 0.616 / 0.705 / 0.640 | 0.736 / 0.712 / 0.719 |
| Zero-shot NLI, full retrieval | 0.595 [0.494, 0.684] | 0.618 |
| LLM judge (Qwen 7B) | 0.573 [0.475, 0.664] | 0.737 |
| Plain DeBERTa (A5) | 0.512 [0.418, 0.611] | 0.511 |
| Zero-shot NLI, BM25 only | 0.529 [0.435, 0.616] | 0.594 |
| Rules | 0.419 [0.335, 0.500] | 0.508 |

Table A6 – A7: number of sentences per passage read by the verifier (main run otherwise: k = 3,
noisy-OR, T = 2.42), SciFact test (`results/sentences_ablation.json`). McNemar against n = 3.

| Sentences | Macro-F1 | Accuracy | With evidence (188) | NEI (112) | Fixed / broken vs 3 | p |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.514 | 0.567 | 0.787 | 0.196 | 23 / 58 | < 0.001 |
| 2 | 0.639 | 0.650 | 0.745 | 0.491 | 9 / 19 | 0.09 |
| **3 (main)** | **0.676** | 0.683 | 0.750 | 0.571 | – | – |
| 5 | 0.709 | 0.720 | 0.729 | 0.705 | 22 / 11 | 0.08 |

Table A7 – Verifier on CPU (5 passages per claim, 30 runs); accuracy on 209 gold-evidence pairs.
INT8 broke the accuracy for 11% of speed, so I kept FP32.

| Version | Size | p50 | Accuracy |
| --- | --- | --- | --- |
| FP32 (184M parameters) | 738 MB | 1,037 ms | **0.856** |
| INT8 dynamic, all linear layers | 481 MB | 918 ms | 0.407 |
| INT8 dynamic, feed-forward only | 568 MB | 949 ms | 0.455 |

Table A8 – Dev macro-F1 of the verifier (gold evidence), batch size 16, one seed. The best setting
beats the default (2e-5, 5 epochs) by 0.003, less than the seed noise, so I kept the default.

| Learning rate | 3 epochs | 5 epochs |
| --- | --- | --- |
| 1e-5 | 0.824 | 0.842 |
| 2e-5 | 0.829 | 0.855 |
| 5e-5 | **0.858** | 0.855 |

<div style="page-break-before: always"></div>

Table A9 – After the hand-in (session 7, 21-22 December; `scripts/session7.py`, `results/session7.json`).
Nothing above uses these runs. Same 300 test claims, open setting, every setting chosen on dev. Abs.,
Abs.+R and Sent. are the official SciFact metrics (Wadden et al., 2020): abstract level with the right
label, the same with a complete gold rationale set, and sentence level with the right label. The papers
report the official dev set, which is my test set, so these rows can be compared; they are not
leaderboard numbers.

| System | Abs. | Abs.+R | Sent. | Macro-F1 | Unseen abstracts |
| --- | --- | --- | --- | --- | --- |
| VeriSci (reported by Li et al., 2021) | 0.521 | 0.500 | 0.431 | – | – |
| ParagraphJoint, SciFact only (Li et al., 2021) | 0.597 | 0.553 | 0.502 | – | – |
| ParagraphJoint, full model (Li et al., 2021) | 0.651 | 0.599 | 0.552 | – | – |
| ClaimGuard, main run of the report | 0.545 | 0.478 | 0.252 | 0.676 | 0.607 |
| Report verifier, sentences per abstract chosen on dev | 0.612 | 0.537 | 0.303 | 0.697 | 0.679 |
| New recipe, 5 seeds (mean) | 0.561 | 0.540 | 0.335 | 0.714 ± 0.011 | 0.676 ± 0.023 |
| New recipe, ensemble of the 5 seeds | 0.567 | 0.544 | 0.336 | 0.715 | 0.684 |
| Same, one abstract given as evidence | 0.611 | 0.584 | 0.375 | 0.715 | 0.684 |

The new recipe follows my error analysis. I fine-tuned the sentence picker (the MiniLM cross-encoder)
on the rationales of my train split: on the gold abstracts of the test claims, its F1 for 3 sentences
rises from 0.487 to 0.588. With the old verifier this does not help (0.671), because that verifier was
trained on sentences chosen by a lexical rule. So I retrained the verifier with the new picker and with
hard negatives from the gold abstract (its non-rationale sentences the picker ranks highest, labelled
NEI), with five seeds on a Kaggle T4. Every seed beats the main run (0.698 to 0.727), most on unseen
abstracts, but no single comparison is significant (McNemar p = 0.21 for the ensemble). bge-base did
not beat bge-small after reranking on dev. The last row changes no verdict, only the evidence given:
on dev, giving one abstract instead of up to three was best on the average of the three metrics, and
it puts ClaimGuard above ParagraphJoint trained on SciFact only at the abstract level. It stays
weaker at the sentence level, because it gives three sentences instead of the exact rationale. On 22 December I also labelled the French set again without seeing its labels: agreement
0.98, Cohen's kappa 0.97; the one disagreement (`fr-16-r`, a threshold claim) is ambiguous, not wrong.

![Figure A3 – Session 7: official SciFact metrics next to published systems on the same 300 claims (left), and test macro-F1 of each seed of the report and of the new recipe (right).](../results/figures/session7.png){width=72%}
