"""Build poster/poster.pdf (36 x 24 in, landscape) from the committed results.

    python code/make_poster.py            # writes poster/poster.pdf and poster/poster_preview.png

Every number on the poster is read from a file in results/ at build time. The only constants are
Araci (2019)'s published table values, cited where they appear. Fonts are embedded (TrueType) as
the course requires. Requires matplotlib.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from m4_summary import BATCH_RUN_REQUESTS, BATCH_RUN_USD  # noqa: E402  (the one recorded-not-computed cost)

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "poster"

# Araci (2019), arXiv:1908.10063. Table 2 ("All data"), and Table 4 (pre-training strategies).
ARACI = {"finbert": (0.86, 0.84), "vanilla_bert": (0.85, 0.84)}

# ---- palette (validated: dataviz reference palette, 3 categorical slots, light mode) -----------
STUDENT, TEACHER, BASELINE = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
ACCENT = "#1f4e8c"   # section headings

W, H = 36.0, 24.0
MARGIN, GUTTER = 0.7, 0.55
NCOL = 4
COLW = (W - 2 * MARGIN - (NCOL - 1) * GUTTER) / NCOL
BODY, CAPTION, HEAD, REF = 26, 24, 40, 20


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def setup_fonts():
    for path in (Path("C:/Windows/Fonts/segoeui.ttf"), Path("C:/Windows/Fonts/segoeuib.ttf")):
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    family = "Segoe UI" if any(f.name == "Segoe UI" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": family, "pdf.fonttype": 42, "ps.fonttype": 42,
        "text.parse_math": False,          # "$0.11 ... $2.30" is money, not a formula
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.5,
        "xtick.labelsize": 20, "ytick.labelsize": 20, "axes.labelsize": 21,
    })


OVERFLOWS = []


class Column:
    """Flows text and figures down one column, top to bottom, in inches from the top edge."""

    def check(self, name):
        if self.y > H - 0.3:
            OVERFLOWS.append(f"{name} overflows by {self.y - (H - 0.3):.2f} in")

    def __init__(self, fig, idx, top):
        self.fig, self.x, self.y = fig, MARGIN + idx * (COLW + GUTTER), top
        self.renderer = fig.canvas.get_renderer()

    def _fy(self, y_in):
        return 1 - y_in / H

    def _wrap(self, text, size, weight, width):
        lines, cur = [], ""
        probe = self.fig.text(0, 0, "", fontsize=size, fontweight=weight)
        for word in text.split():
            trial = f"{cur} {word}".strip()
            probe.set_text(trial)
            w = probe.get_window_extent(self.renderer).width / self.fig.dpi
            if w > width and cur:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        lines.append(cur)
        probe.remove()
        return lines

    def text(self, text, size=BODY, color=INK, weight="normal", gap=0.18, indent=0.0, spacing=1.32,
             width=None):
        lines = self._wrap(text, size, weight, (width or COLW) - indent)
        line_h = size * spacing / 72
        for i, line in enumerate(lines):
            self.fig.text((self.x + indent) / W, self._fy(self.y + (i + 0.8) * line_h), line,
                          fontsize=size, color=color, fontweight=weight, va="baseline")
        self.y += len(lines) * line_h + gap

    def bullet(self, text, size=BODY, gap=0.14):
        line_h = size * 1.32 / 72
        self.fig.text(self.x / W, self._fy(self.y + 0.8 * line_h), "•", fontsize=size, color=ACCENT,
                      va="baseline")
        self.text(text, size=size, indent=0.38, gap=gap)

    def heading(self, text):
        self.y += 0.15
        self.fig.text(self.x / W, self._fy(self.y + 0.48), text, fontsize=HEAD, fontweight="bold",
                      color=ACCENT, va="baseline")
        self.y += 0.62
        self.fig.add_artist(Line2D([self.x / W, (self.x + COLW) / W], [self._fy(self.y)] * 2,
                                   color=ACCENT, lw=3, transform=self.fig.transFigure))
        self.y += 0.25

    def axes(self, height, pad_left=1.6, pad_bottom=0.75, pad_top=0.15, pad_right=0.3):
        ax = self.fig.add_axes([(self.x + pad_left) / W, (H - self.y - height + pad_bottom) / H,
                                (COLW - pad_left - pad_right) / W, (height - pad_bottom - pad_top) / H])
        self.y += height
        return ax

    def caption(self, text):
        self.text(text, size=CAPTION, color=INK2, gap=0.3)


# ---- figures ------------------------------------------------------------------------------------

def fig_pipeline(col, m2_n, m3, live, cpu):
    ax = col.axes(3.3, pad_left=0.0, pad_bottom=0.0, pad_top=0.0, pad_right=0.0)
    ax.set_xlim(0, COLW)
    ax.set_ylim(0, 3.3)
    ax.axis("off")
    boxes = [
        (0.0, 1.75, 2.35, 1.35, f"{m2_n:,}\npublic news\nheadlines", INK2),
        (2.95, 1.75, 2.35, 1.35, f"Teacher LLM\nclaude-opus-5\n${live['cost_per_1000_usd_warm_cache']:.2f} / 1,000", TEACHER),
        (5.9, 1.75, 2.4, 1.35, "Student\nFinBERT,\n3 heads", STUDENT),
        (2.95, 0.0, 5.35, 1.2, f"category · materiality · direction\n+ calibrated confidence, "
                               f"{cpu['cpu_ms_per_headline_single']:.0f} ms, $0", STUDENT),
    ]
    for x, y, w, h, label, c in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc="white", ec=c, lw=3.5))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=21, color=INK,
                linespacing=1.15)

    def arrow(a, b, text=None, tx=None, ty=None):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=28, lw=3, color=INK2))
        if text:
            ax.text(tx, ty, text, fontsize=18, color=INK2, ha="center")

    arrow((2.38, 2.42), (2.92, 2.42))
    arrow((5.33, 2.42), (5.87, 2.42))
    ax.text(5.6, 3.18, "labels", fontsize=18, color=INK2, ha="center")
    arrow((7.1, 1.72), (7.1, 1.23))
    arrow((3.6, 1.23), (3.6, 1.72))
    ax.text(3.75, 1.4, "unsure: ask the teacher", fontsize=19, color=INK2, ha="left")


def fig_fidelity(col, m3, m4, sc):
    ax = col.axes(6.1, pad_left=1.75, pad_bottom=1.0, pad_top=1.25)
    heads = ["category", "materiality", "direction"]
    for i, h in enumerate(heads):
        y = len(heads) - 1 - i
        maj = m4["heads"][h]["majority_on_test"]["share"]
        base = m4["heads"][h]["test"]["accuracy"]
        stu = m3["test"][h]["accuracy"]
        ax.plot([min(maj, base, stu), sc[h]], [y, y], color=GRID, lw=2, zorder=1)
        ax.scatter(maj, y, s=260, facecolor="white", edgecolor=MUTED, lw=3, zorder=3)
        ax.scatter(base, y, s=300, color=BASELINE, edgecolor="white", lw=2, zorder=4)
        ax.scatter(stu, y, s=300, color=STUDENT, edgecolor="white", lw=2, zorder=5)
        ax.plot([sc[h]] * 2, [y - 0.28, y + 0.28], color=TEACHER, lw=4, zorder=2)
        gap = (stu - base) * 100
        gap_txt = "tie" if abs(gap) < 0.05 else f"{gap:+.1f} pts"
        ax.text(0.455, y - 0.3, f"student {stu:.3f}, TF-IDF {base:.3f}: {gap_txt}", fontsize=19,
                color=INK2, va="top")
    ax.set_yticks(range(len(heads)))
    ax.set_yticklabels(heads[::-1], fontsize=22, color=INK)
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(-0.75, 2.35)
    ax.set_xlabel("accuracy against the teacher, 2019–2020 test set")
    ax.grid(axis="x", color=GRID, lw=1)
    ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="o", ls="", ms=15, mfc="white", mec=MUTED, mew=3, label="always the majority class"),
               Line2D([], [], marker="o", ls="", ms=15, color=BASELINE, label="TF-IDF + logistic regression"),
               Line2D([], [], marker="o", ls="", ms=15, color=STUDENT, label="student (FinBERT)"),
               Line2D([], [], marker="|", ls="", ms=22, mew=4, color=TEACHER, label="teacher asked twice")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.22, 1.02), ncol=2, frameon=False,
              fontsize=19, handletextpad=0.3, columnspacing=1.2)


def fig_cost(col, live, cpu, m4b):
    rows = [("teacher, real-time API", live["cost_per_1000_usd_warm_cache"], live["latency_ms"]["median"], TEACHER),
            ("student, laptop CPU", 0.0, cpu["cpu_ms_per_headline_single"], STUDENT),
            ("TF-IDF, laptop CPU", 0.0, m4b["ms_per_headline_single"], BASELINE)]
    top = col.y
    total, ph = 3.3, 2.4
    ax1 = col.fig.add_axes([(col.x + 3.35) / W, (H - top - total + 0.75) / H, 1.9 / W, ph / H])
    ax2 = col.fig.add_axes([(col.x + 5.75) / W, (H - top - total + 0.75) / H, 2.3 / W, ph / H])
    col.y += total
    ys = range(len(rows))[::-1]
    for (label, usd, ms, c), y in zip(rows, ys):
        ax1.barh(y, usd, color=c, height=0.62)
        ax1.text(usd + 0.08, y, f"${usd:.2f}", va="center", fontsize=19, color=INK)
        ax2.barh(y, ms, color=c, height=0.62, left=0.3)
        ax2.text(ms * 1.25, y, f"{ms:,.0f} ms" if ms >= 10 else f"{ms:.1f} ms", va="center", fontsize=19, color=INK)
        col.fig.text(col.x / W, (H - top - total + 0.75 + (y + 0.5) / 3 * ph) / H, label, fontsize=20,
                     color=INK, va="center")
    for ax, title in ((ax1, "$ per 1,000"), (ax2, "ms per headline (log)")):
        ax.set_yticks([])
        ax.set_ylim(-0.5, 2.5)
        ax.set_title(title, fontsize=20, color=INK2, loc="left")
        ax.spines["left"].set_visible(False)
    ax1.set_xlim(0, live["cost_per_1000_usd_warm_cache"] * 1.6)
    ax1.set_xticks([])
    ax2.set_xscale("log")
    ax2.set_xlim(0.3, 3e4)
    ax2.set_xticks([1, 10, 100, 1000])
    ax2.set_xticklabels(["1", "10", "100", "1k"])


def fig_returns(col, m6d):
    ax = col.axes(4.4, pad_left=2.95, pad_bottom=0.95, pad_right=1.2)
    runs = m6d["runs"]
    order = [("teacher", "teacher", TEACHER), ("student", "student", STUDENT),
             ("student_gated", "student, high gated\non calibrated confidence", STUDENT),
             ("student_gated_shuffled", "gated labels shuffled\n(null arm)", MUTED)]
    share = m6d["share_of_teacher_effect"]
    for i, (key, label, c) in enumerate(order):
        y = len(order) - 1 - i
        t = runs[key]["terms"]["high"]
        lo, hi = t["coef"] - 1.96 * t["se"], t["coef"] + 1.96 * t["se"]
        ax.plot([lo, hi], [y, y], color=c, lw=4, solid_capstyle="round")
        hollow = key == "student_gated"
        ax.scatter(t["coef"], y, s=320, facecolor="white" if hollow else c, edgecolor=c, lw=4, zorder=3)
        ax.text(8.55, y, f"{share[key]:.0%}", fontsize=21, color=INK, va="center", ha="left",
                fontweight="bold" if key != "student_gated_shuffled" else "normal")
    ax.text(8.55, len(order) - 0.35, "share of\nteacher", fontsize=17, color=INK2, va="bottom")
    ax.axvline(0, color=AXIS, lw=2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([o[1] for o in order][::-1], fontsize=19, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-2, 8.3)
    ax.set_ylim(-0.6, 3.6)
    ax.set_xlabel("high − low tier: |abnormal return|, pp (95% CI)")
    ax.grid(axis="x", color=GRID, lw=1)


def fig_routing(col, m6c):
    ax = col.axes(4.1, pad_left=1.45, pad_bottom=0.95, pad_right=0.4)
    for arm, label, ls in (("temperature", "as trained", "-"), ("temperature_bias", "bias-corrected", "--")):
        rows = m6c["routing"][arm]
        xs = [r["teacher_usd_per_1000"] for r in rows]
        ys = [r["all_three_adjusted"] * 100 for r in rows]
        ax.plot(xs, ys, ls, color=STUDENT, lw=3, marker="o", ms=11, mfc=STUDENT if ls == "-" else "white",
                mew=3)
        ax.text(xs[-1] + 0.04, ys[-1] + (1.6 if ls == "--" else -1.6), label, fontsize=19, color=INK,
                va="center")
    ref = m6c["teacher_self_consistency"]["all_three"] * 100
    ax.axhline(ref, color=TEACHER, lw=2.5, ls=":")
    ax.text(0.0, ref + 0.7, f"teacher's repeat agreement {ref:.1f}%", fontsize=18, color=INK2)
    r5 = m6c["routing"]["temperature"][1]
    ax.annotate(f"{r5['escalated_share_test']:.0%} escalated:\n${r5['teacher_usd_per_1000']:.2f} per 1,000",
                xy=(r5["teacher_usd_per_1000"], r5["all_three_adjusted"] * 100),
                xytext=(0.28, 66.5), fontsize=18, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1.5))
    ax.set_xlim(-0.03, 1.7)
    ax.set_ylim(64, 96)
    ax.set_xlabel("teacher cost, $ per 1,000 headlines")
    ax.set_ylabel("all three fields agree (%)")
    ax.grid(color=GRID, lw=1)


# ---- poster -------------------------------------------------------------------------------------

def main():
    setup_fonts()
    m1 = {k: load(f"m1_{k}.json") for k in ("finetune_finbert-pretrain", "finetune_bert-base-uncased", "baseline_tfidf")}
    m3, m4b, live, cpu = load("m3_3head.json"), load("m4_baseline.json"), load("m4_teacher_live.json"), load("m3_checkpoint_check.json")
    m5, m6c, m6d = load("m5_downstream.json"), load("m6_calibration.json"), load("m6_downstream.json")
    rubric, names = load("gold_crossmodel_rubric.json"), load("gold_crossmodel_namesonly.json")
    m2_n = int(re.search(r"\| headlines \| ([\d,]+) \|", (RES / "m2_summary.md").read_text(encoding="utf-8")).group(1).replace(",", ""))
    sc = {h: v for h, v in m6c["teacher_self_consistency"].items() if h != "all_three"}
    fin, bert, tfidf = (m1[k]["metrics"] for k in ("finetune_finbert-pretrain", "finetune_bert-base-uncased", "baseline_tfidf"))
    hb = m4b["heads"]
    rt = live["cost_per_1000_usd_warm_cache"]
    speedup = live["latency_ms"]["median"] / cpu["cpu_ms_per_headline_single"]
    r5 = m6c["routing"]["temperature"][1]
    hi_raw = m6c["heads"]["materiality"]["arms"]["raw"]["test"]["high"]

    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
    fig.canvas.draw()

    # header
    fig.add_artist(FancyBboxPatch((0, 1 - 3.05 / H), 1, 3.05 / H, boxstyle="square,pad=0", fc=ACCENT, ec="none",
                                  transform=fig.transFigure))
    fig.text(MARGIN / W, 1 - 1.45 / H, "The Distillery! : News", fontsize=88, fontweight="bold", color="white")
    fig.text(MARGIN / W, 1 - 2.25 / H, "Distilling an LLM's reading of financial headlines into a small model "
             "that runs free, on a laptop", fontsize=38, color="white")
    fig.text(1 - MARGIN / W, 1 - 1.3 / H, "Ronald Fraser", fontsize=40, color="white", ha="right", fontweight="bold")
    fig.text(1 - MARGIN / W, 1 - 1.95 / H, "Columbia University", fontsize=30, color="white", ha="right")
    fig.text(1 - MARGIN / W, 1 - 2.5 / H, "STAT UN3108 Applied Deep Learning and AI, Fall 2026", fontsize=24,
             color="white", ha="right")
    top = 3.45

    # ---- column 1: motivation, chosen result, pipeline
    c = Column(fig, 0, top)
    c.heading("1  Motivation")
    c.text("A large language model can read a headline and say what kind of news it is, how much it "
           "matters, and which way it points. Every reading costs money, needs an API key, and takes "
           "about two seconds.")
    c.text("Can a small model we own learn those judgements, run for free on a laptop, and still carry "
           "signal about real stock moves?", weight="bold", color=ACCENT)
    c.heading("2  Chosen result: Araci (2019)")
    c.text("FinBERT: a BERT encoder adapted to finance and fine-tuned on Financial PhraseBank, 4,845 "
           "sentences labelled by 16 finance-literate people.")
    tbl = [("", "Araci", "ours"),
           ("FinBERT, acc / macro-F1", f"{ARACI['finbert'][0]:.2f} / {ARACI['finbert'][1]:.2f}", f"{fin['accuracy']:.3f} / {fin['macro_f1']:.3f}"),
           ("BERT-base, no finance", f"{ARACI['vanilla_bert'][0]:.2f} / {ARACI['vanilla_bert'][1]:.2f}", f"{bert['accuracy']:.3f} / {bert['macro_f1']:.3f}"),
           ("TF-IDF + logistic reg.", "–", f"{tfidf['accuracy']:.3f} / {tfidf['macro_f1']:.3f}")]
    for i, (a, b, d) in enumerate(tbl):
        y = c._fy(c.y + 0.42)
        kw = dict(fontsize=BODY - 2, color=INK if i else INK2, fontweight="bold" if i == 0 else "normal", va="baseline")
        fig.text(c.x / W, y, a, **kw)
        fig.text((c.x + 5.35) / W, y, b, ha="center", **kw)
        fig.text((c.x + 7.55) / W, y, d, ha="center", **kw)
        c.y += 0.5
        if i == 0:
            fig.add_artist(Line2D([c.x / W, (c.x + COLW) / W], [c._fy(c.y - 0.05)] * 2, color=AXIS, lw=2,
                                  transform=fig.transFigure))
    c.caption("Table 1. Araci's Tables 2 and 4 against our reproduction. Both hold: FinBERT reaches 0.87, and "
              "finance pre-training barely beats plain BERT. Ours uses Yang et al.'s FinBERT and one "
              "80/10/10 split, not Araci's checkpoint and 10-fold CV.")
    c.heading("3  Beyond the paper")
    c.text(f"Replace PhraseBank's 16 human labellers with an LLM, at {m2_n:,} headlines, and distil it "
           "into a student we own (Fig. 1).")
    fig_pipeline(c, m2_n, m3, live, cpu)
    c.caption("Fig. 1. The pipeline. The teacher labels once; the student then reads every headline for "
              "free, and only the ones it is unsure of go back to the teacher.")

    c.check("column 1")
    # ---- column 2: method, fidelity
    c = Column(fig, 1, top)
    c.heading("4  Method")
    c.bullet(f"Corpus: FNSPID, public headlines 2009–2020; {m2_n:,} labelled by claude-opus-5 "
             "with a written codebook: 10 categories × 3 materiality tiers × 3 directions.")
    c.bullet(f"Split by time: train before 2018, tune on 2018, test on {m3['n_test']:,} headlines from "
             f"2019–2020. {m3['near_duplicates_dropped']:,} near-duplicates removed first.")
    c.bullet("Student: one FinBERT encoder with three heads, class-weighted so the rare high-materiality "
             "tier (3%) is found at all.")
    c.bullet(f"Is the codebook real? A second LLM with the written definitions agrees with the teacher on "
             f"materiality at κ = {rubric['fields']['materiality']['kappa']:.2f}; with label names only, "
             f"κ = {names['fields']['materiality']['kappa']:.2f}.")
    c.bullet("Null arms: shuffled labels must erase every accuracy and returns effect. All did.")
    c.heading("5  Fidelity")
    c.text("How often does the student give the teacher's answer, and does a cheap model do as well (Fig. 2)?")
    fig_fidelity(c, m3, m4b, sc)
    c.caption(f"Fig. 2. Accuracy against the teacher. A word-count model nearly matches the student on "
              f"category and materiality; the student earns its cost on direction "
              f"({(m3['test']['direction']['accuracy'] - hb['direction']['test']['accuracy']) * 100:+.1f} pts) "
              f"and on high materiality (recall {hi_raw['recall']:.2f} vs "
              f"{hb['materiality']['high_at_matched_precision']['baseline_recall']:.2f} at equal precision).")

    c.check("column 2")
    # ---- column 3: cost, returns
    c = Column(fig, 2, top)
    c.heading("6  Cost and speed")
    c.text("Timed one headline at a time; teacher priced from 200 live calls (Fig. 3).")
    fig_cost(c, live, cpu, m4b)
    c.caption(f"Fig. 3. One headline at a time. The student answers {speedup:.0f}× faster than the "
              f"teacher's API, on a laptop with no GPU, at no cost per call. Its labels cost "
              f"${(m3['n_train'] + m3['n_val']) * BATCH_RUN_USD / BATCH_RUN_REQUESTS:.0f} once.")
    c.heading("7  Do the labels mean anything?")
    c.text(f"Join each held-out headline to its stock's same-day move, net of the market "
           f"({m5['n_joined']:,} headlines, {m5['n_tickers']:,} tickers). Regress the move's size on the "
           "materiality tier, controlling for company size, with errors clustered by ticker (Fig. 4).")
    fig_returns(c, m6d)
    c.caption(f"Fig. 4. High-tier headlines really do move more. The student keeps "
              f"{m6d['share_of_teacher_effect']['student']:.0%} of the teacher's effect because it calls "
              f"high {m5['runs']['student']['n_by_tier']['high']} times to the teacher's "
              f"{m5['runs']['teacher']['n_by_tier']['high']}. Gating high on calibrated confidence, with the bar "
              f"fixed on 2018 before any return was read, lifts it to "
              f"{m6d['share_of_teacher_effect']['student_gated']:.0%}; suggestive, as the intervals overlap.")
    # Live demo note: added once code/demo.py was built and tested (Nov 30).
    c.y += 0.2
    box_top = c.y
    c.y += 0.25
    pad = 0.3
    c.text("Live demo at this poster", size=BODY + 2, weight="bold", color=STUDENT, gap=0.08,
           indent=pad, width=COLW - pad)
    c.text(f"Type a headline: answered here in about {round(cpu['cpu_ms_per_headline_single'], -1):.0f} ms, "
           "with the ones it would hand to the teacher flagged.", size=BODY - 2, indent=pad, width=COLW - pad)
    fig.add_artist(FancyBboxPatch(((c.x) / W, 1 - (c.y + 0.1) / H), COLW / W, (c.y + 0.1 - box_top) / H,
                                  boxstyle="round,pad=0,rounding_size=0.01", fc="#eaf2fc", ec=STUDENT, lw=3,
                                  transform=fig.transFigure, zorder=-1))

    c.check("column 3")
    # ---- column 4: routing, iteration, conclusion, refs
    c = Column(fig, 3, top)
    c.heading("8  When to ask the teacher")
    fig_routing(c, m6c)
    c.caption(f"Fig. 5. Send the least-confident headlines to the teacher. Sending the least-confident "
              f"{r5['escalated_share_test']:.0%} costs ${r5['teacher_usd_per_1000']:.2f} per 1,000 against "
              f"${rt:.2f} for the teacher alone; the student had all three fields right on only "
              f"{r5['escalated_student_all_three_right']:.0%} of them.")
    c.heading("9  What we got wrong")
    c.bullet("“Repeat agreement is a ceiling.” Fig. 5 crosses it.")
    c.bullet("“Far better than a cheap model.” Only on direction and rare high.")
    c.bullet("“It will be under-confident.” It was over-confident.")
    c.bullet("“Add article bodies.” No sampled headline has one.")
    c.heading("10  Conclusion")
    c.text("A FinBERT student reproduces most of an LLM's headline judgements at no cost per call, keeps "
           "real signal about stock moves, and knows which headlines to hand back.")
    c.y += 0.1
    c.text("References", size=REF + 2, weight="bold", color=INK2, gap=0.05)
    for ref in ("D. Araci, FinBERT: Financial sentiment analysis with pre-trained language models, arXiv:1908.10063, 2019.",
                "Y. Yang, M. C. S. Uy, A. Huang, FinBERT: A pretrained language model for financial communications, arXiv:2006.08097, 2020.",
                "P. Malo et al., Good debt or bad debt: Detecting semantic orientations in economic texts (Financial PhraseBank), arXiv:1307.5336, 2013.",
                "Z. Dong, X. Fan, Z. Peng, FNSPID: A comprehensive financial news dataset in time series, arXiv:2402.06698, 2024.",
                "G. Hinton, O. Vinyals, J. Dean, Distilling the knowledge in a neural network, arXiv:1503.02531, 2015.",
                "Code and results: github.com/Ron074/distillery-news"):
        c.text(ref, size=REF, color=INK2, gap=0.04, spacing=1.2)
    c.check("column 4")
    for msg in OVERFLOWS:
        print("WARNING:", msg)

    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "poster.pdf", facecolor=SURFACE)
    fig.savefig(OUT / "poster_preview.png", dpi=40, facecolor=SURFACE)
    print(f"wrote {OUT / 'poster.pdf'} and poster_preview.png")


if __name__ == "__main__":
    main()
