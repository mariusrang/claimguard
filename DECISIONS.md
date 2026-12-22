# Design decisions (and why)

I keep this file to remember why each choice was made, and to be able to defend it.
A coding assistant helped me write code faster, but every choice below is one I have
to be able to explain without notes.

## Scope

- **Three ideas instead of seven bricks.** After the expert review I cut the learned
  aggregator, the bi-encoder fine-tuning, DeBERTa-large, the fine-tuned decomposition
  model and the hosted Space. Reason: one person, limited GPU time, and a test set of
  about 300 claims where small gains cannot be told apart from noise anyway.
- **Not "small model beats big LLM".** MiniCheck already showed it. The LLM judge is
  one baseline. What I add is calibration, abstention, numeric stress tests and a
  deployment with an audit trail.

## Data

- **Official dev = my test.** SciFact test labels are not public. So the official dev
  set is my test set; model selection, temperature and threshold are all chosen on my
  own dev split (15% of train, stratified, seed 13). One exception, told in
  "Calibration" below: a look at the test ECE of the rule-based baseline made me change
  how T is fitted. Nothing else was decided from test numbers.
- **Claim label.** SUPPORTED / REFUTED if the claim has gold evidence with that label,
  NEI if it has no evidence. This is the 3-way claim-level task; the official SciFact
  metric is at abstract level, so my numbers are not directly comparable to the
  leaderboard. I say it in the report.
- **Climate-FEVER: DISPUTED dropped.** These claims have both supporting and refuting
  evidence, which does not fit three labels.
- **French set: synthetic and small.** 20 invented bank documents, 3 claims each. It
  is a stress test, not a benchmark. The REFUTED claims change one number, date or
  negation because this is the failure a bank cares about. Limits are in its data card.

## Retrieval

- **BM25 written by hand.** About 60 lines with an inverted index. I wanted to know
  the formula, and `tests/test_retrieval.py` checks a score against a hand computation.
- **No FAISS.** 5k abstracts × 384 dimensions is a 2M-float matrix; one matrix product
  is exact and takes milliseconds. FAISS would add a dependency for no gain here.
- **RRF instead of mixing scores.** BM25 scores and cosine similarities are on
  different scales. RRF only uses ranks, so there is nothing to normalise or tune
  (k = 60 is the value of the original paper).
- **Dense model used as is.** Fine-tuning a bi-encoder on about 700 claims is unlikely to
  beat a recent embedding model, and it would cost GPU time. Measured in A1, not assumed.
- **Query prefix for BGE.** BGE v1.5 expects an instruction before short queries.

## Reranking and sentence selection

- **Cross-encoder on the top-50 only.** It is accurate because it reads claim and
  passage together, and too slow for the whole corpus.
- **Same cross-encoder picks the sentences.** One model, two jobs: rank abstracts,
  then rank the sentences inside each kept abstract (3 per abstract, in reading order).
  A dedicated rationale selector trained on SciFact would be better; future work.

## Verifier

- **Start from an NLI checkpoint.** Verification is NLI with other names
  (entailment / contradiction / neutral), and SciFact is small, so NLI pre-training
  should help. Ablation A5 measures it against a plain DeBERTa encoder.
- **Label mapping by name, never by index.** Checkpoints order their classes
  differently. `map_model_labels` reads `id2label` and fails loudly if it cannot find
  the three classes. There is a test with three different orders.
- **Evidence first, claim second, truncate the evidence only.** NLI convention
  (premise, hypothesis). If the pair is too long, the claim must stay complete.
- **Hard negatives.** Without them the model only sees NEI on unrelated text and
  learns "same topic = supported". A BM25-retrieved, non-gold abstract is on topic but
  is not evidence. Risk: SciFact annotations are incomplete, so some negatives may
  actually be evidence. Accepted, and mentioned as a limit.
- **Own training loop.** AdamW, no weight decay on biases and LayerNorm, linear warmup
  (10%) then linear decay, gradient clipping at 1.0, best epoch on dev macro-F1.
- **fp16 off by default.** DeBERTa-v3 is known to be unstable in half precision
  sometimes; SciFact is small enough to train in full precision on a T4.
- **Macro-F1 for model selection.** Classes are not balanced; accuracy would hide a
  bad REFUTED class.

## Aggregation

- **Three rule-based strategies, noisy-OR by default.** Most retrieved documents are
  irrelevant, so a majority vote is dominated by NEI. Noisy-OR says "supported if at
  least one document supports". The default is my prior; A4 decides with a McNemar test.
- **No learned aggregator.** About 700 training claims; it would overfit and I could
  not conclude anything.

## Calibration and abstention

- **Temperature scaling.** One parameter, fitted on dev by minimising the NLL (1-D
  bounded search on log T). On one passage it cannot change the predicted label, only
  the confidence. After noisy-OR over several passages it can: T changes how strongly
  each passage counts, which is why seed 13 gets 0.685 macro-F1 with T = 1 and 0.676
  with T = 2.42.
- **Temperature is fitted on the claim-level probabilities.** My first version fitted T
  on the passage pairs. On the real SciFact data (lexical baseline) that made the
  claim-level ECE worse on test (0.206 -> 0.258), because the aggregation changes the
  probabilities. Now T divides the passage logits but is chosen to minimise the NLL of
  the final claim probabilities on dev, i.e. of the confidence the user actually sees.
- **k, the aggregation and T are chosen together on dev.** For each of the 12 (k,
  aggregation) settings, T is fitted, then the setting with the best dev macro-F1 wins.
  Baselines go through the same dev selection (with T = 1), so the comparison is fair.
- **Majority = soft vote (mean of the probabilities).** With a hard vote and k = 1 the
  confidence is always 100%, which makes abstention impossible.
- **Threshold chosen on dev for a target alert precision (0.9).** Then reported on
  test. Choosing it on test would be cheating.
- **Headline metric: alert precision.** If the tool flags too many correct sentences,
  people stop reading the alerts. This is the number I would give to a non-technical
  person.

## Evaluation

- **FEVER-style score adapted to abstracts.** Right label and at least one gold
  evidence abstract among the evidence given to the verifier (NEI claims: label only).
- **Bootstrap CI everywhere, McNemar between systems, permutation test for retrieval.**
  With 300 test claims a 2-point difference is often noise, and I prefer to show it.
- **No multiple-comparison correction.** I report the raw p-values and say that there
  are several comparisons, instead of adding Holm-Bonferroni on a handful of tests.
- **Oracle experiment, on the claims with evidence only.** My first version counted all
  300 claims, but the 112 NEI claims have no gold evidence, so their 48 errors could not
  change by construction. Session 5 compares on the 188 claims with evidence, in two
  steps: gold abstracts with my own sentence selection (tests retrieval), then gold
  sentences (tests sentence selection). Result: retrieval is not the problem (0.739 vs
  0.750), sentence selection is (0.851).

## Stress tests

- **Contrast set by rules.** One edit per example: a number, a negation or an antonym.
  Labels are noisy (an edited claim can still be true by accident), so the metric is
  the rate of predictions that stop being SUPPORTED. I did not check the edited claims
  by hand, so the contrast-set labels stay rule-based (a limitation in the report).
- **Consistency.** Right on the original pair AND reacts to the edit. A model that
  always says REFUTED would have a perfect flip rate; consistency catches that.

## Checking LLM answers (extension)

- **LLM-AggreFact, subsampled.** It is the reference benchmark for "is this LLM sentence
  supported by its document", with human labels. 100 claims per sub-dataset keeps one
  Colab session reasonable. I report it as a subsample, not as a leaderboard number.
- **Sources mode, not the whole document.** Documents are often longer than 384 tokens.
  Chunking + BM25 + reranker reuses the main pipeline, so the extension also tests it.
- **Binary mapping.** The benchmark has supported / not supported, so REFUTED and NEI
  both count as "not supported". Balanced accuracy, because some sub-datasets are very
  unbalanced.
- **Decomposition = sentence splitting.** Simple and predictable. Its limit (pronouns
  not resolved) is written in the report.

## Compute

- **Colab only.** No school GPU (professor, 21 November). DeBERTa-v3-base, the LLM judge
  in 4-bit (Qwen2.5-7B, fallback 3B), results backed up to Google Drive after each step.
  SciFact only gives about 1,570 training pairs of about 85 words, so one fine-tuning run
  takes about 3 minutes: the full 12-run sweep is affordable.
- **CPU runs first.** Everything that needs no neural model (BM25 retrieval, the
  no-evidence baselines, the rule-based pipeline, the stress tests with rules) was run
  on CPU on the real data before using any GPU time. It found two problems early (see
  calibration and aggregation above).

## Deployment

- **Offline mode.** BM25 + a rule-based verifier, no download. It is my lexical
  baseline, and it lets the tests, the CI, Docker and the MCP server run anywhere.
- **Dynamic INT8 quantization (PyTorch) instead of ONNX.** Fewer moving parts, and I
  can test it in CI on a tiny model. I measure size, latency and accuracy before and
  after instead of assuming it is free.
- **Audit log as JSONL.** Append-only, one verdict per line with the exact setup of
  that verdict (verifier name and a fingerprint of its weights, aggregation,
  temperature, the threshold and k used for this request). Easy to export and to diff.
- **Settings per request, not per server.** The first demo changed the shared
  pipeline's threshold when a visitor moved the slider, so two visitors could change
  each other's results and the log recorded the wrong values. Threshold and k are now
  arguments of each call.
- **No sentence is dropped silently.** When checking an answer, a sentence too short to
  check is returned as NOT_CHECKED, and questions or filler are listed as "not a
  statement". Users must see what was not checked.
- **MCP: four tools, short outputs.** The assistant gets the decision, the confidence
  and the best evidence; the full record stays in the audit log.
- **Sources mode chunks documents (6 sentences) and uses BM25 on the fly.** Simple and
  it works on long documents, but tables are not handled.

## Things I should be able to answer in the video

1. Why can temperature scaling change accuracy here, when it never changes the label of a single passage?
2. Why does RRF not need score normalisation?
3. What does the claim-only baseline tell about the dataset?
4. Why are hard negatives needed, and what is their risk on SciFact?
5. What is the difference between ECE and AURC?
6. Why is a perfect flip rate on the contrast set not enough?
7. What exactly does "SUPPORTED" guarantee, and what does it not?

## Incidents

- **23 Nov, first Kaggle run: every training run had `loss=nan`.** Recent versions of
  `transformers` load a checkpoint in the dtype it was saved in, and the NLI checkpoint
  is stored in float16. Training in float16 with AdamW (no loss scaling) gave NaN from
  the first epoch; the "fine-tuned" model then predicted one class only (macro-F1 0.195).
  The same cause broke the INT8 benchmark ("expected Float but found Half") and made CPU
  inference very slow. Fix: every model is converted to float32 when loaded
  (`utils.ensure_float32`), training stops at the first non-finite loss, and the Kaggle
  notebook checks that the first seed reaches dev macro-F1 > 0.3 before going on.
  Three regression tests cover it. Lesson: a run that "succeeds" can still be wrong;
  `run_status.json` said OK because no exception was raised.
- **24 Nov, second Kaggle run (after the float32 fix).** Training works (dev macro-F1 on
  evidence pairs 0.844-0.855 over 3 seeds). Two things to report honestly:
  - the sweep ran out of GPU memory at batch size 32 (float32 on a 15 GB T4). The 6
    batch-16 runs finished; the best (lr 5e-5, 3 epochs, 0.858) is 0.003 above the
    default (lr 2e-5, 5 epochs, 0.855), well inside the noise between seeds (0.844-0.855).
    The crash happened before the config was updated, so the 3 seeds used the default.
    I keep it that way and say it: re-training for a 0.003 gain is not worth GPU time.
  - dynamic INT8 on every Linear layer broke the verifier (accuracy with gold evidence
    0.856 -> 0.407) for a small speed gain (1.02 s -> 0.88 s per call of 5 passages on CPU,
    verifier only). DeBERTa's
    attention projections are too sensitive. Session 3 tests quantizing only the
    feed-forward layers. A negative result that is measured is still a result.
- **Results of the two runs are merged** in `results/` (see `results/PROVENANCE.md`): run 1
  for everything that does not use the fine-tuned model, run 2 for the rest.
- **24 Nov, run 3: INT8 dropped for this model.** Quantizing only the feed-forward layers
  did not save the verifier either (accuracy with gold evidence 0.856 FP32, 0.407 all layers,
  0.455 feed-forward only) and the CPU speed-up is about 10% (1.04 s -> 0.92-0.95 s per call of
  5 passages, verifier only).
  Dynamic INT8 is not a free lunch for DeBERTa-v3; the demo and the MCP server keep FP32.
  Static quantization with calibration data, ONNX Runtime or a distilled smaller verifier are
  listed as future work.
- **26 Nov, review of the first draft, session 5.** An outside review (playing the
  teacher) found mistakes in my analysis, which I fixed rather than hid:
  - the oracle counted the NEI claims (see "Oracle experiment" above);
  - the "25x faster than the LLM judge" compared the judge on 10 passages with
    ClaimGuard on 3, whereas the judge picks k = 1 on dev. Session 5 times every system
    with its own k; the judge is timed in session 5b (bitsandbytes was missing on the
    Kaggle image in session 5). Result: 1.72 s per claim for the judge vs
    0.42 s for ClaimGuard, 4x end to end and 30x for the verification step alone;
  - "1.0 s per claim on CPU" was the verifier alone. The full pipeline on CPU takes
    5.9 s per claim, mostly the cross-encoder reranking;
  - the multi-hop pool contained the gold articles of the training claims. It is now
    built from the dev claims only (49,903 articles); the numbers barely moved;
  - joint reading also shortens each article, so I added a control that reads the
    articles one by one with the same cut: the gain of joint reading stays;
  - the HoVer reader was trained once: now 3 seeds (0.857 ± 0.003), and its validation
    macro-F1 is computed on the two classes HoVer has (it was capped at 2/3 before);
  - the abstract compared two different readers in one sentence ("0.62 to 0.86").
- **1 Dec, second review (my own strict correction, 12.7/20).** What changed, and why:
  - *Aggregation was not the biggest lesson.* A4 compared the three methods at the k and T
    tuned for noisy-OR. Each method now gets its own dev choice
    (`scripts/reanalysis.py`, `evaluate.py best_per_method`): mean at k = 1 0.678, most
    decisive passage 0.681, noisy-OR 0.676, and reading only the best passage 0.678
    (McNemar p = 1.0). So there is no measurable gain from combining passages.
  - *"Errors are in sentence selection" was wrong.* 22 of the 47 errors on claims with
    evidence had every gold sentence read. The gold-only oracle also removes the distractor
    passages, so session 6 adds "gold sentences + same distractors".
  - *The contrast set edited digits inside names* (GATA-3 -> GATA-5.5): 15 of its 20 number
    edits were not quantity edits. Version 2 uses quantities with a unit only (VitaminC
    pairs + hand-checked Climate-FEVER edits).
  - *A2 changed two things at once* (removing the reranker also switched the sentence
    selector). `ClaimGuard(sentence_selector=...)` separates them; session 6 runs the 2 x 2.
  - *Training and inference picked sentences differently* (lexical vs cross-encoder).
    `train.sentence_selector: cross_encoder` exists now; session 6 retrains the 3 seeds with it.
  - *Product bugs fixed, each with a test:*
    - "Thanks to a new policy, ..." was dropped as courtesy;
    - "Great Britain" became "Britain";
    - "No." was checked as a claim;
    - a bullet list became one claim;
    - "1.250" was read as 1250 and "In 2020 100" as 2020100;
    - "Leno." was taken for the abbreviation "no.";
    - the public checkpoint replaced a missing verifier silently;
    - `verify_citations` could not check that a quotation exists, and one bad item failed the
      whole batch;
    - the summary said "all supported" while a sentence had been skipped.
  - *New decisions.* CONFLICT (two passages disagree) and the quantity check (UNSURE when a
    number of the claim is not in the supporting passage). They change the decision shown to
    the user, never the label used for the metrics.
  - *Error analysis redone by hand, on two axes, with the three passages and the gold
    sentences visible.* The first annotation is withdrawn (`results/annotation/README.md`).
  - *Docker* has a full image (`--build-arg FULL=1`) and a non-root user. The weights are
    published on the hub with a SHA-256 check. The lock file now resolves on Python 3.11.
- **3 Dec, session 6 results changed two conclusions again.**
  - *Oracle with the same distractors* reaches the same accuracy as gold sentences alone (0.851).
    For the 22 errors where every gold sentence had been read, cutting the gold passage down to
    its gold sentences fixes 10, and removing the other passages adds only 2. So the verifier is
    misled by the extra sentences read next to the gold one, not by other passages. The draft's
    "distraction by other passages" is corrected.
  - *A2, 2 x 2:* none of the three variants differs from the main system (no document reranker:
    0.697, p = 0.34). The reranker's retrieval gain does not reach the verdicts.
  - *Quantity check v1 failed on VitaminC:* it rejects 90% of the correct claims, because they are
    bounded or rounded. v2 compares values with their bound, scale and precision. It was written
    after reading v1's failures, is scored on VitaminC dev first (session 6b), then once on test.
  - *Retraining with the cross-encoder picker* ran out of GPU memory (two models on one GPU). The
    picker now runs on the second T4 (session 6b).
- **3 Dec, session 6b.**
  - *Retraining with the cross-encoder picker:* seeds 13 and 42 go up (0.685 → 0.700,
    0.707 → 0.739), but neither difference is significant. Seed 2026 crashed on a "μg" unit, which
    is now fixed with a test; it is rerun in session 6c.
  - *Quantity check v2,* refined on VitaminC dev pairs only: dates and titles are skipped,
    counted nouns share a unit, a lower bound accepts larger values. It was frozen before the
    test: correct claims kept 0.945 → 0.90, edits caught 0.685 → 0.83.
- **4 Dec, session 6c.** Seed 2026 with the cross-encoder picker: 0.679, against 0.686 with the
  lexical picker (p = 0.51). Over 3 seeds: 0.706 ± 0.031 vs 0.693 ± 0.012, with no seed
  significant. Picking training sentences with the test-time picker does not explain the errors.
- **4 Dec, second annotation pass done three days after the first** (1 and 4 December), not the
  planned week, to fit the deadline. The report says so, and κ may be inflated by memory.

## 4 Dec 2026 – after the second correction (15.4/20)

- **Report numbers made consistent.** Confident errors are now always "43 of the 95 SciFact errors"
  (the 110 include 15 Climate-FEVER errors, 1 of them confident). The 58 specificity errors of
  Table 8 are broken down (41 + 10 + 3 + 4). The oracle gain is "21 fixed, 2 created, 19 of 47 net
  (40%)", not "half". Table 2 says which row supports which sentence of the abstract.
- **Quantity check v2 provenance.** Its design came from reading v1's failures on the VitaminC test
  pairs; only its refinements were made on dev. The report and the video now say so, and the test
  score is no longer called "frozen and scored once".
- **The checks change the decision, not the score.** Stated in the abstract, Section 5.4 and the
  video: on SciFact they touch 6 of 95 errors and 2 correct answers.
- **RQ2 follow-up without new inference.** `scripts/abstention_transfer.py` picks the threshold on
  n labelled test claims and scores the others (1,000 draws). With n = 150 the median held-out
  alert precision reaches the 0.9 target, but only half of the draws meet it. Reported as a
  measured negative result.
- **Empty evidence.** `verify_with_evidence` with only empty texts returned NEI with confidence 1.0;
  it now returns INVALID with a reason (new test, 90 tests).
- **Negation edits.** `scripts/negation_review.py` writes a sheet to check the 105 rule-made edits
  by hand. Marius read them on 5 Dec and kept 93 (12 rejected: same meaning, ambiguous scope or a
  change outside the main claim). On the 93, the fine-tuned model flags 98% of negations and 92% of
  direction edits (zero-shot 91% and 97%); the report now uses these numbers.

## 5 Dec 2026 – after the third correction (16.3/20)

- **Verification that does not depend on my machine.** A CI job (`docker-full`) builds the full image
  on a clean GitHub machine at every push to `main`: weights from the hub with the sha256 check,
  container healthy, user `app`, insomnia claim SUPPORTED by the fine-tuned verifier. The 5 Dec test
  from a fresh clone on Windows is also in the README.
- **Demo audit trace.** `scripts/demo_check.py` replays every case of the video with the real system
  and saves `results/demo_check_<date>.json`; it refuses to run with the public fallback or without
  the SciFact corpus. To run on the day of filming.
- **Readable test output.** `-p no:asyncio` and two filters for torch's quantization deprecation
  notices, so `pytest` ends on a single "90 passed" line.
- **Video script.** A5 is presented as what NLI pretraining brings; the 0.61 estimate for unseen
  abstracts is said aloud.

## 5 Dec 2026 (evening) – after the fourth correction (16.5/20)

- **Dev split not grouped by abstract.** Instead of retraining, `scripts/dev_unseen.py` re-runs the
  dev tuning on the 52 of 122 dev claims whose cited abstracts are unseen in training, and scores
  both settings on the same test predictions. It tells whether the overlap biased the pipeline's
  choices (k, aggregation, T, threshold); the verifier's epoch is still chosen on the full dev.
  Result (6 Dec, run on my PC): dev macro-F1 0.828 on the 70 overlapping claims and 0.822 on the 52
  others, so the overlap does not make dev easier. Tuned on all dev, the script finds the report's
  setting again (k = 3, noisy-OR, T = 2.419, threshold 0.5). Tuned on the 52 only: k = 5, max_conf,
  T = 3.011, threshold 0.7; test macro-F1 is the same (0.676), coverage 0.83, alert precision 0.871.
  The report's sentence "dev is easier because of the overlap" was wrong and is corrected.
- **Report length.** README says that the 10 pages are the main text and that the guidelines leave
  references and appendices out of the 5 to 10 page limit.

## 6 Dec 2026 – after an outside review (ChatGPT, 17.3/20)

- **Fine-tuning and new documents.** On the 123 test claims whose abstracts were never cited in
  training, the main run (0.607) is close to zero-shot NLI (0.595; +0.012, paired bootstrap
  [−0.091, +0.112]). The gain over zero-shot is mostly on seen abstracts. Said in the abstract,
  Section 4.2, the discussion, Table A5 and the video.
- **Statistics.** Holm correction over the 9 McNemar tests of the main run: main vs zero-shot
  (p = 0.04) is no longer significant (0.20); vs BM25 zero-shot, rules, the oracle and noisy-OR vs
  majority remain. McNemar is said to compare right/wrong answers, not macro-F1; "no evidence of a
  difference" with the LLM judge is said not to be equivalence.
- **Deployed system.** With threshold, conflict and quantity checks: coverage 0.953, accuracy 0.706
  on decided claims, 11 errors and 3 right answers withheld (Table A4).
- **Other fixes.** Abstract cut to 193 words; FEVER-style score named and its variants given
  (Table A3); confusion matrix (Table A2); the S2 label is now said to count only missed evidence,
  not added distractors; oracle conclusion limited to "no further average gain"; the HoVer reader's
  budget is 330 words (to fit 512 tokens); the audit log can store fingerprints only
  (CLAIMGUARD_AUDIT_TEXT=0) and hide its tab (CLAIMGUARD_AUDIT_TAB=0), with a test.
- **Video script.** 687 claims ("about seven hundred"), calibration before aggregation, "on SciFact"
  for retrieval, quantity check described with bounds and rounding, the unseen-abstract caveat, and
  the conclusion proposed by the reviewer.
- **A7, sentences per passage (6 Dec, run on my PC with the full system).** 1 / 2 / 3 / 5 sentences
  give macro-F1 0.514 / 0.639 / 0.676 / 0.709. One sentence helps on claims with evidence (0.787)
  but breaks NEI (0.196): the extra sentences both distract and give the context needed to say
  "not enough info". n = 5 is better on test but not significantly (p = 0.08) and was not chosen
  on dev, so the default stays 3; choosing n on dev is left as future work.

## 7 Dec 2026 – documentation and demo, no new experiment

- **Appendix numbering.** Tables A2 and A3 were each used twice. The CPU table and the
  learning-rate grid are now A7 and A8, at the end; A1 to A6 keep their numbers, so the text and
  the video still point to the right tables.
- **README.** Key numbers at the top, with the 0.607 on unseen abstracts next to the main score;
  a numbered table of the ablations A1 to A7; Table 8 and the κ values. The README said the second
  annotation pass was "a week later": it was three days later (4 December), as in the report.
- **Types and docstrings.** mypy now passes on `src/claimguard` (4 small fixes: the two
  attributes the pipeline sets on the verifier are declared, one list is annotated, a missing model
  name raises a clear error, and the mcp 1.x import fallback is marked for mypy). interrogate gives
  100% docstring coverage. Both are configured in `pyproject.toml` and listed in
  `requirements-dev.txt`.
- **Demo.** Six hard cases in the example menu. They are not filmed; their answers are recorded by
  `scripts/demo_check.py`, not written by hand.

## 8 Dec 2026 – Space and the "written by me" column

- **Hugging Face Space.** `scripts/make_space.py` builds a Docker Space from the git-tracked files
  with `FULL=1` (dense index computed at build time) and the audit log in fingerprint mode, and
  pushes it with the user's own Hugging Face login. No token is stored in the repository.
- **Architecture table.** It now says, step by step, what I wrote and what comes from a library
  (pre-trained weights through transformers, scipy for two numerical routines, Gradio and the MCP
  SDK for delivery).
- **Not done on purpose.** Five seeds instead of three would change every reported number and
  p-value for a small gain in precision, a week before the deadline; the French set stays
  described as AI-drafted and reviewed, with its limits stated.

## 8 Dec 2026 – live demo on Cloud Run

- Hugging Face now refuses Docker and Gradio Spaces on free accounts (HTTP 402 when the Space is
  created), so the public demo runs on Google Cloud Run instead: the same `FULL=1` image, built
  from a fresh clone with Cloud Build, scaled to zero, at most one instance, audit log in
  fingerprint mode. Checked after deployment: the insomnia example answers Supported at 94%.
- The demo stays online through the grading period; the service and its image will be deleted
  afterwards.

## 21 Dec 2026 – session 7, after the hand-in

After the hand-in I compared ClaimGuard with what the SciFact papers report and tried the
changes my own error analysis pointed to. Everything is in `scripts/session7.py` and
`results/session7.json`; the report numbers of 15 December are not changed, the new ones are in
a separate appendix table (A9) and a separate README section.

- **Sentence picker fine-tuned on SciFact** (`src/claimguard/selector.py`). Same MiniLM
  cross-encoder, trained 3 epochs on 13,204 (claim, sentence) pairs of the train split (876
  rationale sentences), best epoch on dev. On the gold abstracts of the test claims, F1@3 goes
  from 0.487 to 0.588 and the share of claims with at least one rationale among the 3 picked
  sentences from 0.888 to 0.973. Trained on CPU, without a GPU (50 min).
- **The report verifier with the new picker does not get better.** At the report setting
  (k = 3, noisy-OR, T = 2.42) it gives 0.671 against 0.676 with the old picker. The verifier
  was trained on sentences chosen by the lexical picker, so a better picker alone is not enough:
  the verifier has to be trained with it. That is the Kaggle part below.
- **The number of sentences, chosen on dev this time.** On 7 December I left "choose n on dev"
  as future work. With n in {2, 3, 5}, k in {1, 3, 5} and the three aggregations, dev picks
  n = 5, k = 1, mean (old picker): test macro-F1 0.697 [0.639, 0.748] against 0.676, McNemar
  p = 0.32 (not significant), and **0.679 on the 123 unseen-abstract claims against 0.607**.
- **Official SciFact metrics.** `claimguard.metrics.scifact_metrics` computes the abstract-level
  (label only, label + rationale) and sentence-level (selection + label) F1 of Wadden et al.
  (2020), with the rule that a rationale counts only if a whole gold rationale set is predicted.
  Main run of the report: 0.545 / 0.478 / 0.252. This lets me put ClaimGuard next to the
  papers that report the official dev set in the open setting (VeriSci 0.521 / 0.500 / 0.431,
  ParagraphJoint trained on SciFact only 0.597 / 0.553 / 0.502, Li et al. 2021). These are not
  leaderboard numbers: the official test labels are hidden.
- **Kaggle part, not run yet** (`notebooks/10_kaggle_session7.ipynb`): bge-base vs bge-small,
  the verifier retrained with the new picker and hard negatives from the gold abstract (its
  non-rationale sentences that the picker likes best, labelled NEI), 5 seeds, their ensemble.
  It needs a T4 (training the verifier ran out of memory in the 7 GB of the CPU machine).
- **Also:** the demo can show the whole abstract with the sentences the verifier read
  highlighted; a model card for the Hugging Face page (`docs/model_card_verifier.md`); the Colab
  notebook clones the repository by default (one click from the README badge); a blind review
  kit for the French set (`scripts/french_review.py`), which I still have to fill in myself.
- **Already there, not redone:** the reliability diagram (Figure `reliability.png`) and the
  ablation of the quantity and conflict checks (Table A4, `reanalysis.json`).

## 22 Dec 2026 – session 7, the GPU part (Kaggle, about 1 h 15)

- **Verifier retrained with the new picker and hard negatives from the gold abstract**, 5 seeds
  (13, 42, 2026, 7, 99), same settings as the report (lr 2e-5, 5 epochs, batch 16, best epoch on
  dev), 2,066 training pairs instead of 1,567. Settings chosen on dev for each seed: 3 sentences,
  k = 5, max-confidence aggregation. Test macro-F1 **0.714 ± 0.011** (0.698 to 0.727, every seed
  above the 0.676 of the main run) and **0.676 ± 0.023** on unseen abstracts (0.607 before).
  Ensemble of the 5 seeds (average logits, dev chose 3 sentences, k = 5, noisy-OR): 0.715
  [0.659, 0.766], unseen 0.684, ECE 0.10. McNemar against the main run: p = 0.21 for the
  ensemble, 0.056 to 0.48 for the seeds. Consistent but not significant on 300 claims.
- **Official SciFact metrics** of the ensemble: abstract label only 0.567, label + rationale
  0.544, sentence selection + label 0.336 (main run: 0.545 / 0.478 / 0.252). Close to
  ParagraphJoint trained on SciFact only (0.597 / 0.553 / 0.502) at the abstract level, still far
  at the sentence level because I pass 3 sentences on instead of the exact rationale.
- **bge-base vs bge-small:** same dev recall@5 after reranking (0.974), slightly lower on test
  (0.947 vs 0.952). Kept bge-small, which is 3 times cheaper.
- **Not changed:** the demo still runs the verifier of the report. The best new seed on dev
  (2026) is in `models/verifier_s7_best.zip` (not committed, 553 MB) if I want to put it online.
- **French set, blind review by me:** kappa 0.97 (see `data/french_bank/README.md`).

## 22 Dec 2026 – session 7, sharper evidence (CPU, 5 min)

- The official SciFact metrics count every abstract I give as evidence. My system gave up to 3
  (every one of the k read that the verifier did not call NEI), with 3 sentences each, so wrong
  extra abstracts and extra sentences cost precision. `session7.py rationale` chooses on dev, on
  the average of the three official F1, (a) how many abstracts to give (1, 2 or 3, in reranking
  order) and (b) whether to keep only the sentences above a threshold on the picker probability.
  No verdict changes, so macro-F1 stays 0.715.
- Dev chose 1 abstract and the 3 picked sentences. Test: 0.611 / 0.584 / 0.375 (ensemble with up
  to 3 abstracts: 0.567 / 0.544 / 0.336). Above ParagraphJoint trained on SciFact only at the
  abstract level (0.597 / 0.553), still behind at the sentence level (0.502).
- A threshold on the picker raised the sentence F1 on dev (0.439 → 0.465 at best) but lowered
  label + rationale more (0.675 → 0.626), because the gold rationale set is then often cut. So the
  sentence level needs a model that labels each sentence, which I leave as future work.
- New figure `results/figures/session7.png` (`scripts/make_figures.py`), in the README and in the
  appendix (Figure A3). The Related Work sentence that said my scores are not comparable with the
  papers now points to Table A9.
