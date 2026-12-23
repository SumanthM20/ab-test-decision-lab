"""Draw every figure from the CSVs in reports/, so figures can never disagree with the tables."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from src.data import REPORTS

FIGURES = REPORTS / "figures"
MENS, WOMENS, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
COLOR = {"mens": MENS, "womens": WOMENS}
NAME = {"mens": "Mens e-mail", "womens": "Womens e-mail"}

plt.rcParams.update({
    "font.size": 10, "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 10.5, "figure.dpi": 150,
    "legend.frameon": False, "axes.axisbelow": True, "figure.constrained_layout.use": True,
})


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / f"{name}.csv")


def save(fig, name: str, title: str) -> None:
    fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def interval(ax, value, low, high, y, color) -> None:
    ax.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round")
    ax.plot(value, y, "o", color=color, ms=8, mec="white", mew=1.5)


def main_effects() -> None:
    df = read("effects").query("baseline == 'control'")
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True)
    panels = [("visit", 100, "Visit rate, percentage points", "+{:.1f} pp"),
              ("conversion", 100, "Conversion rate, percentage points", "+{:.2f} pp"),
              ("spend", 1, "Spend per customer, dollars", "+${:.2f}")]
    for ax, (metric, scale, title, label) in zip(axes, panels, strict=True):
        for y, arm in enumerate(["womens", "mens"]):
            r = df[(df["metric"] == metric) & (df["treatment"] == arm)].iloc[0]
            interval(ax, r["diff"] * scale, r["ci_low"] * scale, r["ci_high"] * scale, y, COLOR[arm])
            ax.annotate(f"{label.format(r['diff'] * scale)}  ({r['lift']:+.0%})", (r["diff"] * scale, y), (0, 10),
                        textcoords="offset points", ha="center", color=INK, fontsize=9)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set(title=title, ylim=(-0.5, 1.6), yticks=[0, 1], xlim=(0, r["ci_high"] * scale * 1.12))
        ax.set_yticklabels([NAME["womens"], NAME["mens"]], color=INK)
        ax.grid(axis="x", color=GRID)
    fig.supxlabel("Difference from no e-mail, 95% CI (relative lift in brackets)", fontsize=9, color=MUTED)
    save(fig, "01_main_effects", "Both e-mails raised visits, conversion and spend; Mens did more")


def variance_reduction() -> None:
    df = read("variance_reduction").query("treatment == 'mens' and method != 'unadjusted'")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    metrics = ["spend", "conversion", "visit"]
    for offset, method, color in [(0.18, "CUPED (history)", "#84b9f3"), (-0.18, "regression (all covariates)", MENS)]:
        values = df[df["method"] == method].set_index("metric")["variance_reduction"].reindex(metrics)
        bars = ax.barh([i + offset for i in range(3)], values, height=0.32, color=color, label=method)
        ax.bar_label(bars, labels=[f"{v:.2%}" for v in values], padding=4, color=INK, fontsize=9)
    ax.set(xlim=(0, 0.1), yticks=range(3), xlabel="Variance removed (Mens e-mail vs control). Axis stops at 10%.")
    ax.set_yticklabels([m.title() for m in metrics], color=INK)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x", color=GRID)
    ax.legend(loc="lower right")
    save(fig, "02_variance_reduction", "Variance reduction barely helped: past spend hardly predicts two-week spend")


def peeking() -> None:
    df = read("peeking")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for column, color, label, side in [("naive_simulated", WOMENS, "Stop at first p < 0.05", 1.4),
                                       ("obrien_fleming_simulated", MENS, "O'Brien-Fleming boundary", -1.4)]:
        ax.plot(df["looks"], df[column], "o-", color=color, lw=2, ms=8, mec="white", mew=1.5, label=label)
        ax.annotate(f"{df[column].iloc[-1]:.1%}", (df["looks"].iloc[-1], df[column].iloc[-1]), (0, 10 * side),
                    textcoords="offset points", ha="center", va="center", color=INK)
    ax.axhline(0.05, color=MUTED, lw=1, ls="--")
    ax.annotate("5% promised", (1, 0.05), (0, -14), textcoords="offset points", color=MUTED, fontsize=9)
    ax.set(xlabel="Number of equally spaced looks at the data", ylabel="A/A tests called significant",
           xticks=df["looks"], ylim=(0, 0.3), xlim=(0.5, 21.8))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color=GRID)
    ax.legend(loc="upper left")
    save(fig, "03_peeking", "Simulated A/A tests: looking 10 times roughly quadruples false positives")


def segments() -> None:
    df = read("segment_effects").query("metric == 'spend' and segment != 'seg_bought'")
    overall = read("effects").query("baseline == 'control' and metric == 'spend'").set_index("treatment")["diff"]
    titles = {"seg_newbie": "Customer", "seg_channel": "Channel", "seg_history": "Past spend",
              "seg_recency": "Last purchase"}
    order = {"seg_newbie": ["new", "existing"], "seg_channel": ["Web", "Phone", "Multichannel"],
             "seg_history": ["<$100", "$100-350", ">$350"], "seg_recency": ["1-4 mo", "5-8 mo", "9-12 mo"]}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True, sharex=True)
    for ax, arm in zip(axes, ["mens", "womens"], strict=True):
        y, ticks, labels = 0, [], []
        for segment, levels in order.items():
            for level in levels:
                r = df[(df["treatment"] == arm) & (df["segment"] == segment) & (df["level"] == level)].iloc[0]
                interval(ax, r["diff"], r["ci_low"], r["ci_high"], -y, COLOR[arm])
                ticks.append(-y)
                labels.append(f"{titles[segment]}: {level}".replace("$", r"\$"))
                y += 1
            y += 0.6
        ax.axvline(0, color=MUTED, lw=1)
        ax.axvline(overall[arm], color=MUTED, lw=1, ls="--")
        ax.set(title=f"{NAME[arm]} (dashed: overall effect)", yticks=ticks)
        ax.set_yticklabels(labels, color=INK)
        ax.grid(axis="x", color=GRID)
    fig.supxlabel("Extra spend per customer vs no e-mail, dollars, 95% CI", fontsize=9, color=MUTED)
    save(fig, "04_segments", "No pre-specified segment difference in spend survives correction")


def qini() -> None:
    curves, summary = read("qini_curves"), read("qini")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    panels = [("mens", "spend", "Extra spend per customer, dollars", 1),
              ("womens", "visit", "Extra visits per 100 customers", 100)]
    for ax, (arm, metric, ylabel, scale) in zip(axes, panels, strict=True):
        same = f"treatment == '{arm}' and model == '{metric}' and metric == '{metric}'"
        c, s = curves.query(same), summary.query(same).iloc[0]
        ax.fill_between(c["share"], c["low"] * scale, c["high"] * scale, color=COLOR[arm], alpha=0.15, lw=0)
        ax.plot(c["share"], c["gain"] * scale, color=COLOR[arm], lw=2, label=f"Ranked by {metric} uplift model")
        ax.plot([0, 1], [0, c["gain"].iloc[-1] * scale], color=MUTED, lw=1.5, ls="--", label="Random order")
        verdict = "useful ranking" if s["ci_low"] > 0 else "no better than random"
        ax.set(title=f"{NAME[arm]}, {metric}: {verdict}", xlabel="Share of customers e-mailed, best first",
               ylabel=ylabel, xlim=(0, 1))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(color=GRID)
        ax.legend(loc="upper left")
    save(fig, "05_qini", "Held-out Qini curves: the Mens spend model cannot pick out better customers")


def policies() -> None:
    df = read("targeting").iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for y, r in df.iterrows():
        color = MENS if r["policy"] == "Mens to everyone" else "#8c8c8c"
        interval(ax, r["vs_none_profit"], r["vs_none_ci_low"], r["vs_none_ci_high"], y, color)
        ax.annotate(f"${r['vs_none_profit']:.0f}", (r["vs_none_profit"], y), (0, 8), textcoords="offset points",
                    ha="center", fontsize=9)
    ax.axvline(0, color=MUTED, lw=1)
    ax.annotate("No e-mail", (0, len(df) - 0.45), (4, 0), textcoords="offset points", color=MUTED, fontsize=9)
    ax.set(yticks=range(len(df)), ylim=(-0.5, len(df) - 0.1),
           xlabel="Profit per 1,000 customers vs no e-mail, dollars, 95% CI\n(all 64,000 customers, 5-fold cross-fit)")
    ax.set_yticklabels(df["policy"], color=INK)
    ax.grid(axis="x", color=GRID)
    save(fig, "06_profit_by_policy", "No policy was shown to beat sending the Mens e-mail to everyone")


def cost_curve() -> None:
    curve, crossings = read("cost_curve"), read("cost_crossovers")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    colors = {"Mens to everyone": MENS, "Mens to top half (spend model)": WOMENS,
              "Mens to top half (visit model)": "#00b894"}
    for name, color in colors.items():
        c = curve[curve["policy"] == name]
        if name == "Mens to everyone":
            ax.fill_between(c["cost_per_email"], c["ci_low"], c["ci_high"], color=color, alpha=0.12, lw=0)
        ax.plot(c["cost_per_email"], c["profit"], color=color, lw=2, label=name)
    ax.axhline(0, color=MUTED, lw=1.5, ls="--", label="No e-mail")
    for _, r in crossings.iterrows():
        line = curve[curve["policy"] == r["policy"]]
        y = np.interp(r["crossover_cost"], line["cost_per_email"], line["profit"])
        ax.plot(r["crossover_cost"], y, "o", ms=8, mfc="white", mec=INK, mew=1.5, zorder=5)
        above = r["other"] == "No e-mail"
        ax.annotate(f"${r['crossover_cost']:.2f}", (r["crossover_cost"], y),
                    {0.24: (-12, -16), 0.28: (-9, -18), 0.30: (10, 13)}.get(round(r["crossover_cost"], 2), (-6, -17)),
                    textcoords="offset points", ha="center", fontsize=9, color=INK if above else MUTED)
    ax.set(xlabel="Cost per e-mail, dollars (circles: two policies earn the same; shaded: 95% CI for Mens to everyone)",
           ylabel="Profit per 1,000 customers vs no e-mail", xlim=(0, 0.51))
    ax.grid(color=GRID)
    ax.legend(loc="upper right")
    save(fig, "07_cost_curve", "Best estimate: mail everyone up to about $0.30 per e-mail, then no one")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for draw in (main_effects, variance_reduction, peeking, segments, qini, policies, cost_curve):
        draw()
    print(f"7 figures written to {FIGURES}")


if __name__ == "__main__":
    main()
