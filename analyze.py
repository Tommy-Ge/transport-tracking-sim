"""Day 3: combine all seeds, test the motion-blur explanation, and draw the main figure.

Reads results/metrics.csv and results/detections_*.csv written by track.py.
Writes:
  results/summary.csv     mean / sd / n over seeds for every (blur setting, background, frame rate)
  results/blur_check.csv  localisation error split by motion type, with and without motion blur
  results/summary.md      the same numbers as Markdown tables, to copy into REPORT.md
  figures/main.png        four-panel figure

Usage:
  python analyze.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RES, FIG = ROOT / "results", ROOT / "figures"
DEFAULT_SUBFRAMES = 5
MIN_RECALL_FOR_RMSE = 0.2       # below this, only unusually bright spots are matched (selection bias)

# Chart styling: categorical slots 1-3 of a colour-blind-checked palette; text and grid stay neutral.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BG_STYLE = {5.0: dict(color=BLUE, marker="o", label="background 5 photons/px"),
            20.0: dict(color=ORANGE, marker="s", label="background 20 photons/px")}

METRICS = ["recall", "coverage", "rmse_nm", "rmse_over_thompson", "accuracy", "auc", "speed_err_um_s"]


# --------------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------------

def aggregate(m: pd.DataFrame) -> pd.DataFrame:
    keys = ["subframes", "background", "fps"]
    g = m.groupby(keys)
    out = g[["photons_per_frame", "thompson_nm"]].first()
    out["n_seeds"] = g.size()
    for c in METRICS:
        out[f"{c}_mean"] = g[c].mean()
        out[f"{c}_sd"] = g[c].std()
    # pooled accuracy: all classified tracks of all seeds together
    correct = (m["accuracy"] * m["n_classified"]).groupby([m[k] for k in keys]).sum()
    out["n_classified"] = g["n_classified"].sum()
    out["accuracy_pooled"] = correct / out["n_classified"].replace(0, np.nan)
    return out.reset_index()


def blur_check(m: pd.DataFrame) -> pd.DataFrame:
    """Per-axis RMSE of matched detections, split by motion type, pooled over seeds."""
    rows = []
    for _, r in m.iterrows():
        f = RES / f"detections_{r['condition']}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        pixel_nm = json.loads((ROOT / "data" / r["condition"] / "params.json").read_text())["pixel_nm"]
        for motion, dm in d.groupby("motion"):
            err2 = ((dm["dx_px"] ** 2 + dm["dy_px"] ** 2) / 2 * pixel_nm**2).to_numpy()
            rows.append({"subframes": r["subframes"], "background": r["background"], "fps": r["fps"],
                         "motion": motion, "thompson_nm": r["thompson_nm"], "recall": r["recall"],
                         "sum_err2": err2.sum(), "n": len(err2)})
    if not rows:
        return pd.DataFrame()
    b = pd.DataFrame(rows).groupby(["subframes", "background", "fps", "motion"]).agg(
        thompson_nm=("thompson_nm", "first"), recall=("recall", "mean"),
        sum_err2=("sum_err2", "sum"), n=("n", "sum")).reset_index()
    b["rmse_nm"] = np.sqrt(b["sum_err2"] / b["n"])
    b["rmse_over_thompson"] = b["rmse_nm"] / b["thompson_nm"]
    return b.drop(columns="sum_err2")


# --------------------------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------------------------

def style_axis(ax, title: str, ylabel: str) -> None:
    ax.set_xscale("log")
    ax.set_xticks([10, 30, 100, 300])
    ax.set_xticklabels(["10", "30", "100", "300"])
    ax.minorticks_off()
    ax.set_xlabel("frame rate (Hz)", color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, fontweight="bold")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_2)


def errline(ax, x, y, sd, style: dict, **kw) -> None:
    ax.errorbar(x, y, yerr=sd, color=style["color"], marker=style["marker"], ms=7, lw=2,
                capsize=3, elinewidth=1.2, markeredgecolor="white", markeredgewidth=1.2, **kw)


def draw_figure(s: pd.DataFrame, blur: pd.DataFrame, out: Path) -> None:
    main = s[s["subframes"] == DEFAULT_SUBFRAMES]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    (a, b), (c, d) = axes

    # (a) detection and tracking
    for bg, st in BG_STYLE.items():
        r = main[main["background"] == bg].sort_values("fps")
        errline(a, r["fps"], r["recall_mean"], r["recall_sd"], st, label=f"recall, {st['label']}")
        a.plot(r["fps"], r["coverage_mean"], color=st["color"], marker=st["marker"], ms=6, lw=1.5,
               ls="--", markerfacecolor="white", label=f"coverage, {st['label']}")
    a.set_ylim(-0.03, 1.03)
    style_axis(a, "a  Detection and tracking", "fraction")
    a.legend(fontsize=7.5, frameon=False, loc="lower left")

    # (b) localisation error vs theory
    for bg, st in BG_STYLE.items():
        r = main[main["background"] == bg].sort_values("fps")
        ok = r["recall_mean"] >= MIN_RECALL_FOR_RMSE
        errline(b, r.loc[ok, "fps"], r.loc[ok, "rmse_nm_mean"], r.loc[ok, "rmse_nm_sd"], st,
                label=f"measured, {st['label']}")
        b.plot(r["fps"], r["thompson_nm"], color=st["color"], lw=1.3, ls=":", label=f"theory, {st['label']}")
    b.set_yscale("log")
    style_axis(b, "b  Localisation error (per axis)", "RMSE (nm)")
    b.set_yticks([2, 5, 10, 20, 50])
    b.set_yticklabels(["2", "5", "10", "20", "50"])
    b.legend(fontsize=7.5, frameon=False, loc="upper left")
    b.text(300, 4, "300 Hz: too few\ndetections to measure", ha="right", fontsize=7.5, color=TEXT_2)

    # (c) classification
    for bg, st in BG_STYLE.items():
        r = main[(main["background"] == bg) & main["accuracy_mean"].notna()].sort_values("fps")
        shift = 0.96 if bg == 5.0 else 1.04          # small horizontal offset so error bars do not overlap
        errline(c, r["fps"] * shift, r["accuracy_mean"], r["accuracy_sd"], st, label=st["label"])
    c.axhline(0.5, color=TEXT_2, lw=1, ls=":")
    c.text(11, 0.52, "chance", fontsize=7.5, color=TEXT_2)
    c.text(300, 0.56, "300 Hz:\nno tracks", ha="center", fontsize=7.5, color=TEXT_2)
    c.set_ylim(0.4, 1.02)
    style_axis(c, "c  Directed vs diffusive classification", "accuracy (mean ± SD over seeds)")
    c.legend(fontsize=7.5, frameon=False, loc="lower left")

    # (d) motion-blur control
    if not blur.empty:
        bb = blur[(blur["background"] == 5.0) & (blur["recall"] >= MIN_RECALL_FOR_RMSE)]
        for sub, colour, mk, name in [(DEFAULT_SUBFRAMES, BLUE, "o", "with motion blur"),
                                      (1, AQUA, "D", "no motion blur (control)")]:
            for motion, ls in [("directed", "-"), ("diffusive", "--")]:
                r = bb[(bb["subframes"] == sub) & (bb["motion"] == motion)].sort_values("fps")
                if len(r):
                    d.plot(r["fps"], r["rmse_over_thompson"], color=colour, marker=mk, ms=7, lw=2, ls=ls,
                           markeredgecolor="white", markeredgewidth=1.2, label=f"{name}, {motion}")
        d.axhline(1.0, color=TEXT_2, lw=1, ls=":")
        d.text(11, 1.05, "theoretical limit", fontsize=7.5, color=TEXT_2)
        d.legend(fontsize=7.5, frameon=False, loc="upper right")
    style_axis(d, "d  Is the 10 Hz excess error motion blur?  (background 5)", "RMSE / theoretical limit")
    d.set_xlim(8, 125)
    d.set_xticks([10, 30, 100])
    d.set_xticklabels(["10", "30", "100"])

    fig.suptitle("Fixed photon budget: 20,000 photons per particle over 2 s  "
                 "(simulated data, 40 particles x 5 seeds per condition)",
                 fontsize=10, color=TEXT_2, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------------------------
# Markdown summary
# --------------------------------------------------------------------------------------------

def fmt(mean, sd, digits=2):
    if pd.isna(mean):
        return "-"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}" if pd.notna(sd) else f"{mean:.{digits}f}"


def write_markdown(s: pd.DataFrame, blur: pd.DataFrame, out: Path) -> None:
    lines = ["# Summary (auto-generated by analyze.py)", "",
             "Mean ± SD over seeds. Fixed photon budget of 20,000 photons per particle over 2 s.", ""]
    for sub, title in [(DEFAULT_SUBFRAMES, "Main results (with motion blur)"), (1, "Control: no motion blur")]:
        t = s[s["subframes"] == sub].sort_values(["background", "fps"])
        if t.empty:
            continue
        lines += [f"## {title}", "",
                  "| background | fps | photons/frame | theory (nm) | recall | RMSE (nm) | RMSE / theory | coverage | accuracy | AUC | speed error (um/s) | seeds |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in t.iterrows():
            lines.append(
                f"| {r['background']:g} | {r['fps']:g} | {r['photons_per_frame']:.0f} | {r['thompson_nm']:.1f} | "
                f"{fmt(r['recall_mean'], r['recall_sd'])} | {fmt(r['rmse_nm_mean'], r['rmse_nm_sd'], 1)} | "
                f"{fmt(r['rmse_over_thompson_mean'], r['rmse_over_thompson_sd'])} | "
                f"{fmt(r['coverage_mean'], r['coverage_sd'])} | {fmt(r['accuracy_mean'], r['accuracy_sd'])} | "
                f"{fmt(r['auc_mean'], r['auc_sd'])} | {fmt(r['speed_err_um_s_mean'], r['speed_err_um_s_sd'])} | "
                f"{int(r['n_seeds'])} |")
        lines.append("")
    if not blur.empty:
        lines += ["## Motion-blur check (localisation error by motion type, pooled over seeds)", "",
                  "| blur | background | fps | motion | detections | RMSE (nm) | RMSE / theory |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in blur.sort_values(["background", "fps", "motion", "subframes"], ascending=[True, True, True, False]).iterrows():
            tag = "yes" if r["subframes"] == DEFAULT_SUBFRAMES else "no"
            lines.append(f"| {tag} | {r['background']:g} | {r['fps']:g} | {r['motion']} | {r['n']} | "
                         f"{r['rmse_nm']:.1f} | {r['rmse_over_thompson']:.2f} |")
        lines += ["", f"RMSE is unreliable where recall < {MIN_RECALL_FOR_RMSE} (only unusually bright spots are matched)."]
    out.write_text("\n".join(lines) + "\n")


def main() -> None:
    m = pd.read_csv(RES / "metrics.csv")
    if "subframes" not in m.columns:
        raise SystemExit("metrics.csv is from an older track.py; rerun `python track.py` first.")
    FIG.mkdir(exist_ok=True)
    s = aggregate(m)
    blur = blur_check(m)
    s.to_csv(RES / "summary.csv", index=False)
    blur.to_csv(RES / "blur_check.csv", index=False)
    write_markdown(s, blur, RES / "summary.md")
    draw_figure(s, blur, FIG / "main.png")
    print((RES / "summary.md").read_text())
    print(f"Saved {RES / 'summary.csv'}, {RES / 'blur_check.csv'}, {RES / 'summary.md'}, {FIG / 'main.png'}")


if __name__ == "__main__":
    main()
