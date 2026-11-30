# poster/

`poster.pdf` is the 36 × 24 in landscape poster for the session: one page, fonts embedded. It is built
entirely by `code/make_poster.py`, which reads every number from `results/` at build time:

```bash
python code/make_poster.py
```

`poster_preview.png` is a low-resolution render of the same page for quick viewing.
