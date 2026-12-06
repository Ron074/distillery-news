# code/

The pipeline, one script per step. Run everything from the repository root unless noted; the root
README's Reproduction Steps give the commands in order.

All paths are parameterized: `--data-dir` / `$DISTILLERY_DATA_DIR` default to `<repo>/data`, and
`--results-dir` / `$DISTILLERY_RESULTS_DIR` default to `<repo>/results`. No absolute paths and no
secrets are committed. Keys load from an external `.env` named by `$DISTILLERY_ENV`, falling back to
a git-ignored `.env` in the repository. Licensed price data is read from `--wrds-dir` /
`$DISTILLERY_WRDS_DIR` and never copied in.

| step | script | what it does |
|---|---|---|
| M1 | `phrasebank.py` | download, parse and split Financial PhraseBank |
| M1 | `m1_reproduce.py` | the chosen result: `--arm baseline`, `zeroshot` or `finetune --model <hf id>` |
| M1 | `m1_summary.py` | builds `results/m1_summary.md` |
| M2 | `fnspid.py` | samples FNSPID headlines (`--n`, `--seed`) and drops template roundups (`--filter-sample`) |
| M2 | `taxonomy.py` | the teacher's rubric: 10 categories, 3 materiality tiers, 3 directions |
| M2 | `teacher_label.py` | `estimate` (free), `submit` and `collect` through the Batch API |
| M2 | `validate_teacher.py` | checks teacher labels against earnings dates and price moves (WRDS) |
| M2 | `m2_summary.py` | builds `results/m2_summary.md` |
| M2 | `label_gold.py`, `score_gold.py`, `second_annotator.py` | the gold sheet: a human or a second model labels it, then it is scored against the teacher |
| M3 | `train_student.py` | the FinBERT student: one encoder, three heads; flags for the ablations and the null test |
| M3 | `m3_colab.ipynb` | runs `train_student.py` on a free Colab T4 and brings back the checkpoint |
| M3 | `m3_summary.py` | builds `results/m3_summary.md` |
| M3 | `m3_seeds.py` | seed variance: summarises the seed 43–45 runs from the notebook beside seed 42 |
| M4 | `student_check.py` | verifies a checkpoint, re-scores it on CPU, times it, saves probabilities |
| M4 | `m4_baseline.py` | TF-IDF + logistic regression on the same split, with a clustered bootstrap |
| M4 | `m4_teacher_live.py` | times and prices the teacher's real-time API (`--dry-run` is free; `--budget` caps spend) |
| M4 | `m4_summary.py`, `checkpoint_summary.py` | build the cost table and the checkpoint report |
| M5 | `m5_downstream.py` | regresses real abnormal returns on predicted materiality, clustered by ticker (WRDS) |
| M6 | `m6_logits.py` | saves validation and test logits from a checkpoint |
| M6 | `m6_calibrate.py` | temperature and class-bias calibration, and confidence routing |
| M6 | `m6_downstream.py` | the pre-registered calibrated `high` rule, tested on returns (WRDS) |
| M6 | `m6_bootstrap.py` | ticker-clustered paired bootstrap of the gated vs plain student returns effect (WRDS) |
| M6 | `m6_summary.py` | builds `results/m6_summary.md` |
| M7 | `make_poster.py` | draws `poster/poster.pdf` from the files in `results/` |
| M7 | `demo.py` | the local live demo (`--checkpoint`, optional `--with-teacher`) |
