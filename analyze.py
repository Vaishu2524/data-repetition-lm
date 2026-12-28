"""Summarise results/runs.jsonl into results/results.md and two charts."""
import json
import pathlib
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = pathlib.Path(__file__).parent
OUT = ROOT / "results"
COLORS = {"small": "#2a78d6", "medium": "#eb6e32"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def load():
    return [json.loads(l) for l in (OUT / "runs.jsonl").read_text().splitlines()]


def summarise(runs):
    rows = {}
    for r in runs:
        key = (r["model"], r["unique_chars"])
        final = r["curve"][-1]["val_loss"]
        best = min(p["val_loss"] for p in r["curve"])
        gap = r["curve"][-1]["val_loss"] - r["curve"][-1]["train_loss"]
        rows.setdefault(key, []).append((final, best, gap, r))
    table = []
    for (model, unique), vals in sorted(rows.items(), key=lambda kv: (kv[0][0] != "small", -kv[0][1])):
        f = [v[0] for v in vals]
        table.append({"model": model, "params": vals[0][3]["params"], "unique": unique,
                      "epochs": vals[0][3]["epochs"], "seeds": len(vals),
                      "final": st.mean(f), "spread": (max(f) - min(f)) / 2,
                      "best": st.mean(v[1] for v in vals), "gap": st.mean(v[2] for v in vals)})
    return table


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=14, fontweight="bold")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(length=0, colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def charts(table, runs):
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for model, color in COLORS.items():
        t = sorted((r for r in table if r["model"] == model), key=lambda r: r["epochs"])
        if not t:
            continue
        ax.errorbar([r["epochs"] for r in t], [r["final"] for r in t], yerr=[r["spread"] for r in t],
                    color=color, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                    markeredgewidth=1.5, capsize=3)
        ax.annotate(f"{model} ({t[0]['params'] / 1e6:.1f}M params)", (t[-1]["epochs"], t[-1]["final"]),
                    xytext=(-6, 8), textcoords="offset points", ha="right", color=INK)
    ax.set_xscale("log")
    ax.set_xticks([1.5, 4, 16, 64]); ax.set_xticklabels(["1.5", "4", "16", "64"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    by = {(r["model"], r["epochs"]): r["final"] for r in table}
    for ep, dx, ha in ((1.5, 4, "left"), (16, 0, "center")):
        d = by.get(("medium", ep), 0) - by.get(("small", ep), 0)
        who = "medium" if d < 0 else "small"
        ax.annotate(f"{who} better by {abs(d):.2f}", (ep, min(by.get(("small", ep), 0), by.get(("medium", ep), 0))),
                    xytext=(dx, -20), textcoords="offset points", ha=ha, color=MUTED, fontsize=9)
    ax.set_ylim(1.45, 4.8)
    ax.set_xlabel("Times the training data is repeated (epochs), same 1.5M-token budget", color=MUTED)
    ax.set_ylabel("Held-out loss (lower is better)", color=MUTED)
    style(ax, "The bigger model wins on fresh data and loses on repeated data")
    fig.tight_layout(); fig.savefig(OUT / "loss_vs_repetition.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    pick = [r for r in runs if r["model"] == "medium" and r["seed"] == 0]
    shades = {1_000_000: "#9bc1ee", 384_000: "#5c9be4", 96_000: "#2a78d6", 24_000: "#174a8a"}
    for r in sorted(pick, key=lambda r: -r["unique_chars"]):
        steps = [p["step"] for p in r["curve"]]
        ax.plot(steps, [p["val_loss"] for p in r["curve"]], color=shades[r["unique_chars"]], linewidth=2)
        ax.annotate(f"{r['epochs']:g} epochs", (steps[-1], r["curve"][-1]["val_loss"]), xytext=(5, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_xlabel("Training step", color=MUTED)
    ax.set_ylabel("Held-out loss", color=MUTED)
    ax.set_xlim(0, 1850)
    style(ax, "Medium model: held-out loss during training (seed 0)")
    fig.tight_layout(); fig.savefig(OUT / "val_curves_medium.png"); plt.close(fig)


def markdown(table):
    lines = ["# Results", "", "Written by `python analyze.py`. Mean of the seeds; ± is half the range.", "",
             "| Model | Params | Unique chars | Epochs | Final held-out loss | Best held-out loss | Held-out minus train |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in table:
        lines.append(f"| {r['model']} | {r['params'] / 1e6:.2f}M | {r['unique']:,} | {r['epochs']:g} | "
                     f"{r['final']:.3f} ± {r['spread']:.3f} | {r['best']:.3f} | {r['gap']:+.3f} |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    runs = load()
    table = summarise(runs)
    markdown(table)
    charts(table, runs)
