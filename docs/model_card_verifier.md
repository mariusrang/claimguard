---
language: en
license: mit
base_model: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
datasets:
- allenai/scifact
pipeline_tag: text-classification
tags:
- fact-checking
- claim-verification
- nli
- scifact
---

# ClaimGuard verifier (DeBERTa-v3-base fine-tuned on SciFact)

This is the verifier of [ClaimGuard](https://github.com/mariusrang/claimguard), my final project
for the NLP course (CentraleSupélec / ESSEC, 2026). Given a claim and a short piece of evidence
(a few sentences of a scientific abstract), it says whether the evidence **supports** the claim,
**refutes** it, or gives **not enough information**.

It is not meant to be used alone: in ClaimGuard it reads the sentences picked by a retriever and a
sentence selector, and its output goes through temperature scaling, an abstention threshold and
two small checks (quantities, conflicting sources).

## How to use

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

name = "mariusrang/claimguard-verifier"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name).eval()

evidence = "Aspirin reduced the risk of a first heart attack by 44% in this trial."
claim = "Aspirin lowers the risk of heart attack."

# evidence first (premise), then the claim (hypothesis), like the NLI model it starts from
enc = tok(evidence, claim, truncation="only_first", max_length=384, return_tensors="pt")
with torch.no_grad():
    probs = model(**enc).logits.softmax(-1)[0]
print({model.config.id2label[i]: round(float(p), 3) for i, p in enumerate(probs)})
```

The labels keep the names of the NLI checkpoint: `entailment` = SUPPORTED,
`contradiction` = REFUTED, `neutral` = NOT ENOUGH INFO.

## Training

- Start: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (184M parameters).
- Data: SciFact train claims (85 % of the official train split, 687 claims; the other 15 % is my
  dev set). Pairs = gold rationale sentences, plus automatically picked sentences that contain a
  gold one, plus NEI pairs (cited abstracts of NEI claims, one retrieved abstract that is not
  evidence).
- AdamW, lr 2e-5, batch 16, 5 epochs, linear warm-up and decay, best epoch on dev macro-F1.
- One run takes about 6 minutes on a Kaggle T4.

## Results

On the official SciFact dev set (300 claims, which I use as my test set because the official test
labels are hidden), inside the full pipeline:

| | Macro-F1 |
| --- | --- |
| this checkpoint (seed 13) | 0.676 [0.620, 0.726] |
| 3 seeds | 0.693 ± 0.012 |
| zero-shot starting checkpoint | 0.609 |
| claims whose abstracts were never cited in training (123) | 0.607 |

59 % of the test claims cite an abstract that a training claim also cites, and most of the gain
of fine-tuning is on those claims. The last line is the honest number for new documents.

The full evaluation (ablations, calibration, error analysis) is in the
[report](https://github.com/mariusrang/claimguard/blob/main/report.pdf).

## Limits

- It checks **faithfulness to the evidence**, not truth: if the document is wrong, a claim that
  repeats it is SUPPORTED.
- English biomedical abstracts only. A small French test set (60 claims, written with an AI
  assistant) only shows that the pipeline runs on French text.
- It is often confidently wrong: 43 of the 95 errors of the main run have a confidence of 0.8 or
  more. Read the evidence before acting on a verdict.
