# Error annotation

`pass1.xlsx` holds the 110 errors analysed in section 5 of the report: all 95 errors of the main
system on the SciFact test split, plus the same 15 Climate-FEVER errors as in the first analysis
(drawn at random among its 604). `scripts/annotation_kit.py export` writes it. For each error the
sheet shows the claim, the three passages the verifier read (with its probabilities for each one),
the gold sentences, and a computed column that says whether the gold sentences were read.

Each error gets two labels, picked from closed lists. The definitions are in the `guide` sheet.

- **stage**: where the pipeline went wrong.
- **phenomenon**: what made the claim hard.

`pass2.xlsx` holds 30 of these errors, drawn at random (seed 2026), in another order and without
the first labels. It was planned one week after pass 1 and done three days later (1 and 4 December
2026), which may inflate κ. `scripts/annotation_kit.py kappa`
then computes Cohen's kappa per axis (`results/kappa.json`), and `scripts/annotation_kit.py tables`
writes `results/errors_two_axis.json` and `results/errors_table.md`.

## withdrawn/

The first error analysis (single-axis categories, κ = 0.95) is kept here for transparency only.
The report does not use it, for two reasons:

- It was made on a CSV that showed one passage instead of the three the verifier read, and no
  gold sentences. Several labels could not be right. Of the 25 SciFact errors labelled as a
  sentence-selection problem, 17 could not be one: 9 are NEI claims, which have no gold
  sentence at all, and 8 had all their gold sentences read.
- The review pointed out that the history of these files (commits, spreadsheet metadata, a
  17-minute edit for 110 labels) does not support the sentence "annotated by the author alone".
  I could not show otherwise, so these labels and the κ computed on them are not used.

The current annotation (`pass1.xlsx` / `pass2.xlsx`) is made by hand by the author, from scratch,
with the full context.

`annotator_b.xlsx` is an empty sheet prepared for a second, independent annotator (same 30 rows as
pass 2, without my labels). It was not filled by a second person in a way I could verify, so no
inter-annotator κ is reported: the annotation is by one annotator, as the report says.
