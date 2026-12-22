# Where the result files come from

Two Kaggle runs (GPU T4), 23-24 Nov 2026.

- Run 1 (full notebook 03): every training run had loss=nan (checkpoint loaded in float16, see DECISIONS.md, Incidents).
  Kept from run 1 only what does not use the fine-tuned verifier: retrieval.json, pipeline_bm25_zeroshot,
  pipeline_zeroshot, pipeline_llm_judge, aggrefact_zeroshot, aggrefact_lexical, given_french_multilingual.
- Run 2 (notebook 04, after the float32 fix): everything that uses the fine-tuned verifier (sweep, 3 seeds,
  calibration, main pipeline + ablations, plain encoder, stress tests, efficiency, aggrefact).
  The sweep ran the 6 batch-size-16 settings; batch size 32 ran out of GPU memory in float32 on the T4.
- Rule-based results (pipeline_lexical, given_*_lexical, calibration_lexical, baselines) are identical in
  every run (no randomness, no GPU).
- Run 3 (notebook 05, 24 Nov, same trained verifier as run 2, loaded from the run-2 output): given_climate_zeroshot,
  given_contrast_zeroshot, efficiency.json (3 INT8 recipes), and per-example predictions on Climate-FEVER and the
  contrast set. given_climate / given_contrast were re-computed and are identical to run 2 (deterministic inference).
- Session 4 (26 Nov morning, notebook 06): first multi-hop run. Its pool also contained the gold
  articles of the training claims (56,417 articles), which the review pointed out. It is REPLACED by
  session 5 below; the old numbers are only kept in the git history.
- Session 5 (26 Nov afternoon, notebook `notebooks/07_kaggle_session5.ipynb`, T4, ~75 min), same
  trained SciFact verifier as run 2 (session-2 output as input; `predictions.jsonl` and `pipeline.json`
  in the session-5 zip are byte-identical to the ones here, md5 checked):
  - `oracle.json`, `oracle_predictions.jsonl`: the verifier re-run on gold abstracts (our sentence
    selection) and on gold sentences, compared on the 188 test claims that have evidence.
  - `latency_cpu.json`: full pipeline, CPU only (CUDA hidden), 2 threads, 20 claims after 3 warm-up.
    The GPU latency step failed for the 4-bit LLM judge (bitsandbytes missing on the image); the three
    other GPU timings are in the notebook log only, and are re-measured in session 5b.
  - `multihop.json`, `figures/multihop.png`, `hover_joint_reader*_train_log.json`: multi-hop re-run with
    the pool built from the DEV claims only (their TF-IDF top-100 + their gold articles, 49,903 articles),
    the truncation control, the HoVer reader trained with seeds 13 / 42 / 2026, and the 2 x 2
    end-to-end table at top 5 and top 10.
  - `hover_claim_only.json`: claim-only baseline; the same file was also produced locally (CPU,
    same code and data) with the same numbers.
- `paired_tests.json`: computed locally (CPU) from the saved predictions of run 2 and run 1
  (`scripts/paired_tests.py`), each system with its own k, aggregation and temperature chosen on dev.
- Session 5b (26 Nov, notebook `notebooks/08_kaggle_llm_latency.ipynb`, T4): `latency_cuda.json`.
  The main system and the Qwen-7B judge were timed in the same session (bitsandbytes installed),
  each at its own k chosen on dev. The zero-shot and BM25 + zero-shot timings in the same file
  come from the session-5 log (the file itself was not written there, see above).
- `old/hover_joint_reader_train_log_first_run.json`: training log of the FIRST HoVer reader
  (before the pool fix of session 5). It does not match `multihop.json`, so it was moved out of
  the way on 1 Dec. The log of the seed-13 reader used in the report is in `multihop.json`
  (`e3_training.runs.13`); seeds 42 and 2026 also have their own `hover_joint_reader-seed*` files.
- 1 Dec, CPU, from the saved predictions (`scripts/reanalysis.py`): `reanalysis.json`. It contains
  aggregation at equal tuning, what the verifier read, train/test overlap, confidence, the
  quantity and conflict checks on test, and precision@k.
- Session 6 (Kaggle, notebook `notebooks/09_kaggle_session6.ipynb`, T4): `session6.json` and
  the files it lists. **[to fill after the run: date, version of the code dataset]**
- Annotation: `annotation/pass1.xlsx` and `pass2.xlsx`, annotated by hand by me
  **[dates]**. `kappa.json`, `errors_two_axis.json` and `errors_table.md` come from
  `scripts/annotation_kit.py`. The first annotation is in `annotation/withdrawn/` (see its README).
- Session 7 (21 Dec 2026, after the hand-in, CPU only, no GPU), `scripts/session7.py`:
  `session7.json` (parts `selector`, `retrieval`, `selector_on_retrieved_top5`, `evaluate`),
  `session7_retrieved.json` (top 10 documents of every dev and test claim, identical to the
  main run of the report for all 300 test claims) and `session7_logits_v1.jsonl` (the report
  verifier, unchanged, for each picker x number of sentences x document). The fine-tuned picker
  itself is in `models/selector/` (not committed, 90 MB).
- Session 7, GPU part (22 Dec 2026, Kaggle T4, `notebooks/10_kaggle_session7.ipynb`, about 1 h 15, every
  step OK in `run_status_session7.json`): parts `retrieval_compare`, `train_s7` and `evaluate` of
  `session7.json`, `session7_logits_s7seed{13,42,2026,7,99}.jsonl` (the 5 new verifiers) and
  `predictions_session7_ensemble.jsonl` (the ensemble on the test claims).
- `french_review.json` (22 Dec 2026): my blind review of the French set, from
  `annotation/french_review.xlsx` filled by hand, `scripts/french_review.py score`.
- `session7.json`, part `rationale` (22 Dec 2026, CPU): how many abstracts and which sentences are
  given as evidence, chosen on dev, from the 5 seed logits files and the new picker;
  `figures/session7.png` from `scripts/make_figures.py`.
