# The Distillery! : News

*Distilling an expensive LLM into a small, free model that reads and evaluates financial news.*

**Ronald Fraser, Columbia University. Final project for STAT UN3108: Applied Deep Learning and AI.**

![The poster: pipeline, fidelity, cost, returns and routing figures](poster/poster_preview.png)

*The poster, a low-resolution preview. Full size: [`poster/poster.pdf`](poster/poster.pdf).*

---

## 1. Introduction
This repository **investigates and extends** Araci (2019), *FinBERT: Financial Sentiment Analysis with
Pre-trained Language Models*. The paper's contribution is that BERT, further pre-trained on financial text
and then fine-tuned on the Financial PhraseBank, sets the state of the art for financial sentiment. We first
reproduce that result. Then we ask the question it leaves open. PhraseBank needed 16 finance-literate human
annotators. Can a large zero-shot LLM stand in for them at the scale of 43,000 headlines, and can a small
FinBERT student then be **distilled** from its labels, so the judgement runs locally, free and fast?

> **Research question:** *Can a small, fine-tuned model match a large zero-shot LLM at reading and evaluating
> financial news on accuracy, cost, and a real-world downstream check?*

## 2. Live Demo
A local web page. Type a headline and the distilled student returns category, materiality and direction,
each with its calibrated confidence, in under a tenth of a second on a laptop CPU, at no cost per call. It
also says whether confidence routing would hand the headline to the teacher. The examples include two real
held-out headlines the student is unsure of, and an "ignore previous instructions" headline. An optional
"Ask the teacher" button shows the LLM's own answer beside it, with its latency and cost.

```bash
python code/demo.py --checkpoint <path to the trained student>   # then open http://127.0.0.1:8765
python code/demo.py --checkpoint <path> --with-teacher            # adds billed teacher calls (~$0.002 each)
```

It needs a trained checkpoint (about 440 MB, not in this repository). Step 3 of the reproduction steps
below makes one. The demo serves on `127.0.0.1` only. The teacher button needs an Anthropic API key in an
external `.env`.

## 3. Chosen Result
Araci (2019) reports FinBERT's accuracy and macro-F1 on Financial PhraseBank: **Table 2** ("All data":
accuracy 0.86, F1 0.84) and **Table 4** (vanilla BERT 0.85 / 0.84 against FinBERT with domain pre-training
0.86 / 0.84). Table 2 is the paper's headline claim that a fine-tuned transformer beats earlier
financial-sentiment methods. Table 4 carries its more surprising finding: further pre-training on financial
text barely helps. We reproduce both. The reproduction is the anchor, and the distillation is the
"beyond the paper" study.

## 4. GitHub Contents
```
code/      the pipeline, one script per step (index: code/README.md); m3_colab.ipynb trains on a free GPU
data/      the teacher's labels (data/labels/), and how to obtain each dataset (data/README.md)
results/   every reported number as JSON, a Markdown summary per milestone, and a provenance note
poster/    poster.pdf (36 x 24 in) and the script-generated preview above
report/    the 2-page report (in progress), the annotator quiz, and real headline cases behind the extension
LICENSE    MIT
```

## 5. Re-implementation Details
- **Reproduction (M1):** fine-tune `bert-base-uncased` and `yiyanghkust/finbert-pretrain` on PhraseBank
  (`sentences_50agree`, the paper's "all data"), against a TF-IDF + logistic-regression baseline and
  Araci's released `ProsusAI/finbert` evaluated zero-shot.
- **Teacher (M2):** `claude-opus-5` (low effort, Batch API) labels 43,296 FNSPID headlines (2009 to 2020,
  5,223 tickers) with a written rubric: 10 categories, 3 materiality tiers, 3 directions.
- **Student (M3):** one FinBERT encoder with three linear heads, class-weighted cross-entropy, max length 64,
  3 epochs. Split **by time**: train before 2018, validate on 2018, test on 2019 onward (26,976 / 5,953 /
  8,591). 1,776 near-duplicate headlines were dropped before splitting.
- **Metrics:** agreement with the teacher (accuracy and macro-F1 per head), recall on the rare `high`
  materiality tier, dollars and milliseconds per 1,000 headlines, expected calibration error, and a
  ticker-clustered regression of real abnormal returns on the predicted tier.
- **Controls:** the fidelity, baseline and returns results each have a null arm (shuffled labels must
  collapse them), and bootstraps resample by ticker, not by row.
- **Changes from the paper, stated plainly:**
  - `finbert-pretrain` is Yang, Uy & Huang (2020)'s FinBERT, pre-trained on filings, earnings calls and
    analyst reports. It is **not** Araci's, which was further pre-trained on Reuters TRC2. We reproduce
    Araci's recipe and claims with a different domain encoder.
  - Araci used 10-fold cross-validation. We use one stratified 80/10/10 split (483 test sentences). The
    standard error on accuracy is therefore about 0.015.
  - Araci's released checkpoint (`ProsusAI/finbert`) scores 0.896 zero-shot, *above* our fine-tunes. It
    was itself fine-tuned on PhraseBank, so our test sentences were very likely in its training data.
    We report it as a sanity check, not as a result.
- **Challenges, and what changed because of them:**
  - The teacher's self-consistency was first measured on the head of a date-ordered file (93.0%), and
    re-measured on a random draw (**90.8%**).
  - An early gold sheet was contaminated by the annotator seeing teacher labels, so it was redrawn.
  - The planned headline-vs-article comparison could not run, because none of the 48,040 sampled
    headlines carries article text. It became confidence routing (M6).
  - Self-consistency was first treated as a ceiling on fidelity. It is a reference point, not a ceiling.

## 6. Reproduction Steps
**Environment.** Python 3.11+; run on 3.14 (Windows, CPU) and 3.13 (Colab, T4). Install with
`pip install -r requirements.txt` (torch, transformers, scikit-learn, pandas, scipy, matplotlib,
anthropic, pyarrow). On a machine without an NVIDIA GPU, install the CPU build of torch first:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt
```

Every script takes `--data-dir` / `--results-dir`, defaulting to `data/` and `results/`. Secrets load from
an external `.env` named by `$DISTILLERY_ENV`, falling back to a git-ignored `.env` in the repository.

| step | needs | measured time | cost |
|---|---|---|---|
| 1. Reproduce FinBERT | CPU or GPU | about 72 min per fine-tune on a 4-thread CPU | $0 |
| 2. Teacher labels | the sample (FNSPID download); an Anthropic API key only to relabel | minutes to sample; Batch API is asynchronous | $0 with the published labels; about $50 to relabel at the measured $1.135 per 1,000 |
| 3. Train the student | **a CUDA GPU** (free Colab T4 is enough) | 11 min on a T4 (648 s) | $0 |
| 4. to 6. Evaluate | CPU; steps marked WRDS need CRSP access | about 10 min to score the 8,591 test headlines (70 ms each, batched) | $0, except the optional live teacher timing ($0.47 for 200 calls) |

**1. Reproduce the chosen result**
```bash
python code/phrasebank.py --agreement 50agree                       # fetch PhraseBank, print class balance
python code/m1_reproduce.py --arm baseline                          # TF-IDF + logistic regression
python code/m1_reproduce.py --arm zeroshot --model ProsusAI/finbert
python code/m1_reproduce.py --arm finetune --model bert-base-uncased
python code/m1_reproduce.py --arm finetune --model yiyanghkust/finbert-pretrain
python code/m1_summary.py                                           # -> results/m1_summary.md
```

**2. Sample the corpus and label it with the teacher.** The teacher's labels are published in
[`data/labels/`](data/labels/): `teacher_full.jsonl` (43,296 headlines plus 500 repeats) and
`teacher_consist_public.jsonl` (the 500-headline self-consistency probe). They hold IDs and labels
only, so you still build the sample (the first two commands), but you need not pay to relabel.
To relabel anyway, `estimate` is free and counts tokens only.
`submit` skips headlines already labelled, so an interrupted run resumes rather than re-paying.
```bash
python code/fnspid.py --n 50000 --seed 42                               # downloads FNSPID (~5.7 GB) once
python code/fnspid.py --filter-sample data/samples/<sample>.csv         # drop template roundups
python code/teacher_label.py estimate --sample data/samples/<clean>.csv
python code/teacher_label.py submit   --sample data/samples/<clean>.csv --tag full --duplicates 500
python code/teacher_label.py collect  --tag full --wait
python code/m2_summary.py --sample data/samples/<clean>.csv
python code/validate_teacher.py earnings --tag full --sample data/samples/<clean>.csv --wrds-dir <path>   # WRDS
```

**3. Train the student.** Open `code/m3_colab.ipynb` in Colab with a T4 runtime. It clones this repository
(labels included), takes the sample file as an upload, trains, and downloads the checkpoint and per-headline
predictions. The command it runs works on any CUDA machine:
```bash
cd code && python train_student.py --labels full --sample ../data/samples/<clean>.csv \
    --encoder yiyanghkust/finbert-pretrain --epochs 3 --batch-size 32 --seed 42 \
    --save-dir ../checkpoints/student_3head --save-predictions ../results/preds_3head.csv --tag 3head
```
Ablations reuse it with `--limit N` (learning curve), `--encoder distilbert-base-uncased`,
`--no-direction`, `--shuffle-labels` (the null test) and `--seed N` (seed variance: the notebook's
seed cell, then `python code/m3_seeds.py`).

**4. Cost and baselines (CPU)**
```bash
python code/student_check.py --checkpoint <ckpt> --sample <clean>.csv   # CPU re-score, latency, confidence
python code/m4_baseline.py --sample <clean>.csv                          # TF-IDF + LR on the same split
python code/m4_teacher_live.py --sample <clean>.csv --dry-run            # free estimate; drop --dry-run to bill
python code/m4_summary.py && python code/checkpoint_summary.py
```

**5. Downstream check (WRDS)**
```bash
python code/m5_downstream.py --sample <clean>.csv --wrds-dir <path>
```

**6. Calibration and routing**
```bash
python code/m6_logits.py --checkpoint <ckpt> --sample <clean>.csv
python code/m6_calibrate.py
python code/m6_downstream.py --sample <clean>.csv --wrds-dir <path>    # WRDS
python code/m6_bootstrap.py --sample <clean>.csv --wrds-dir <path>     # WRDS; paired CI for the gating gain
python code/m6_summary.py
python code/make_poster.py                                              # rebuilds poster/ from results/
```

The price data (CRSP via WRDS) is academically licensed. It only validates labels after the fact, never
trains anything, and is never committed. Read it from your own subscription with `--wrds-dir` or
`$DISTILLERY_WRDS_DIR`. [`results/README.md`](results/README.md) lists which files depend on it.

## 7. Results / Insights
**The chosen result reproduces.** Expect these numbers from step 1:

| PhraseBank, all data | accuracy | macro-F1 |
|---|---|---|
| Araci (2019), FinBERT (Table 2) | 0.86 | 0.84 |
| **ours, `finbert-pretrain` fine-tuned** | **0.870** | **0.861** |
| Araci (2019), vanilla BERT (Table 4) | 0.85 | 0.84 |
| **ours, `bert-base-uncased` fine-tuned** | **0.867** | **0.859** |
| ours, TF-IDF + logistic regression | 0.801 | 0.766 |

Araci's finding that domain pre-training barely helps also reproduces: our gap is 0.002, well inside the
0.015 standard error.

**Beyond the paper: the distilled student.** On 2019 to 2020 headlines it never trained on:

| | result |
|---|---|
| agreement with the teacher | category **0.861**, materiality 0.872, direction 0.850 (teacher repeats its own category 96.2%) |
| null test, shuffled training labels | category collapses to 0.116, near chance for 10 classes |
| seed variance, 4 seeds | accuracy moves by under 1.5 points (category mean 0.858, sd 0.004); `high` recall ranges 0.72 to 0.79, and the reported 0.79 is the best of the four ([table](results/m3_seed_variance.md)) |
| rare `high` materiality | recall **0.791**, precision 0.329 |
| against TF-IDF + LR | +1.6 points on category, a tie on materiality, +4.5 on direction; best baseline `high` recall 0.579 at the same precision |
| cost and speed | **85 ms and $0** per headline on a laptop CPU (2.3 ms batched on a T4), against a median 1.9 s and $2.30 per 1,000 for the teacher's real-time API ($1.135 through the Batch API) |
| real returns | a headline the student calls `high` moves **+2.63 pp** more than `low` (t = 6.36, clustered by ticker); the teacher's own labels give +5.56 pp; shuffled labels give +0.53 pp (t = 1.23) |
| calibration and routing | temperature scaling cuts calibration error on every head; a calibrated `high` rule chosen in advance recovers +4.09 pp (t = 4.18), about 73% of the teacher's effect; a paired ticker bootstrap puts the gain over the plain student at +1.46 pp (95% interval +0.09 to +2.89), so it is real but its size is uncertain |

Full tables: [`m1`](results/m1_summary.md) · [`m2`](results/m2_summary.md) · [`m3`](results/m3_summary.md) ·
[`m4`](results/m4_summary.md) · [`m5`](results/m5_summary.md) · [`m6`](results/m6_summary.md).

## 8. Conclusion
- **The paper holds up.** A fine-tuned BERT-class model reaches Araci's numbers on PhraseBank, and domain
  pre-training adds almost nothing on top.
- **Distillation works, at a measured price.** The student matches the teacher's category on 86% of
  unseen headlines, where the teacher repeats its own answer 96% of the time. It answers in milliseconds
  for nothing, and the $37 of labels it trained on pays for itself after about 16,000 headlines that
  would otherwise go to the teacher's real-time API.
- **Agreement is not the whole story.** A cheap baseline nearly matches the student on category. The
  student earns its keep on direction and the rare `high` tier, and on real price moves. It keeps about
  half of the teacher's effect as trained, and about three quarters after calibration. A paired
  bootstrap says that gain is real, but it could be small (interval 49% to 96% of the teacher's).
- **Lessons:** measure the reference point on a random draw, not the head of a sorted file. Pick the
  operating point on purpose, because class weighting and calibration trade `high` recall for accuracy.
  Run a null arm before believing a number.

## 9. References
- D. Araci. *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063, 2019.
- J. Devlin, M.-W. Chang, K. Lee, K. Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers
  for Language Understanding.* NAACL, 2019. arXiv:1810.04805.
- Y. Yang, M. C. S. Uy, A. Huang. *FinBERT: A Pretrained Language Model for Financial Communications.*
  arXiv:2006.08097, 2020.
- A. Huang, H. Wang, Y. Yang. *FinBERT: A Large Language Model for Extracting Information from Financial
  Text.* Contemporary Accounting Research, 2022.
- P. Malo, A. Sinha, P. Korhonen, J. Wallenius, P. Takala. *Good Debt or Bad Debt: Detecting Semantic
  Orientations in Economic Texts* (Financial PhraseBank). arXiv:1307.5336, 2013.
- Z. Dong, X. Fan, Z. Peng. *FNSPID: A Comprehensive Financial News Dataset in Time Series.*
  arXiv:2402.06698, 2024.
- G. Hinton, O. Vinyals, J. Dean. *Distilling the Knowledge in a Neural Network.* arXiv:1503.02531, 2015.
- V. Sanh, L. Debut, J. Chaumond, T. Wolf. *DistilBERT, a Distilled Version of BERT.* arXiv:1910.01108, 2019.
- C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks.* ICML, 2017.
- CRSP daily stock files via Wharton Research Data Services (WRDS), used for validation only.

## 10. Acknowledgements
Completed as the final project for **STAT UN3108: Applied Deep Learning and AI** at Columbia University,
Fall 2026, taught by Kenta Takatsu and Chen Wang. Thanks to the authors of FinBERT, Financial PhraseBank
and FNSPID for releasing their models and data. Price data was accessed through an institutional WRDS
subscription. Development was assisted by Claude Code (Anthropic), and the teacher labels come from
Anthropic's `claude-opus-5`.

**Disclaimer.** Research and educational tooling. **Not financial advice.** Any relationship between news
labels and price is descriptive; direction in particular is treated as largely unpredictable.
