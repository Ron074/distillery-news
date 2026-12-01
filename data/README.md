# data/

How to obtain the datasets. **Raw data is git-ignored** (large and/or licensed) — this folder documents how to
regenerate it, not the data itself. The one exception is the teacher's labels, below.

## Teacher labels (published here)
`labels/teacher_full.jsonl` and `labels/teacher_consist_public.jsonl`, produced by
`code/teacher_label.py` with `claude-opus-5` at low effort. One JSON object per line:
`uid`, `category`, `materiality`, `direction`, `model`, `effort`. There is **no headline text**: the
`uid` is a hash of the FNSPID article URL (of the title where the URL is missing), so the labels join to the sample that `code/fnspid.py`
rebuilds. `teacher_full.jsonl` has 43,296 headlines plus 500 repeats whose uid ends in `_dup`.
`teacher_consist_public.jsonl` re-asks 500 headlines drawn at random across all years; matched to
`teacher_full.jsonl` it gives the teacher's 90.8% self-consistency (0.962 / 0.974 / 0.970 per field).

## Public (used for training/distillation)
- **Financial PhraseBank** — financial-sentiment labels, for reproducing the FinBERT baseline (M1).
- **FNSPID** — public financial-news headlines + tickers + timestamps; the distillation corpus (M2–M3).

## Validation-only (not training data)
- **Academic price data (e.g., CRSP via WRDS)** — used *only* at the downstream step (M5) to turn each headline
  into a realized move + a size control. **Academic-licensed → never committed here.** Access is via your own
  institutional subscription; place any local pulls under `data/wrds/` (git-ignored) and reference by path.

No raw dataset files are stored in this repository; only the two label files above.
