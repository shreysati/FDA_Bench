"""
Purpose: Makes the figures and tables for the website from the results
    tables.
Author: Shrey Sati
Date: 4 December 2026
Contact: shrey.sati@mail.utoronto.ca
License: MIT
Pre-requisites: Run 06-score_responses.py with the same config.
Outputs: SVG figures in website/figures/ and markdown tables in
    website/tables/, which index.qmd pulls in.
Usage:
    uv run python scripts/09-make_figures.py config/full.yaml
Notes: Captions live in index.qmd, not here. Scores are shown as whole
    percentages, because with 40 to 140 questions per cell a decimal place
    would claim more precision than there is. Colours stand for the
    condition, not the model: blue is with the label, orange is closed book
    and green is drug hidden. Every figure also labels the conditions in
    words, so nothing depends on colour alone.
"""

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

#### Setup ####
REPO = Path(__file__).resolve().parents[1]
FIG_DIR = REPO / "website" / "figures"
TABLE_DIR = REPO / "website" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("config", type=Path)
args = parser.parse_args()
with open(args.config, encoding="utf-8") as f:
    config = yaml.safe_load(f)
results = REPO / "data" / "02-analysis_data" / "results" / config["run_name"]

# Readable names. The order is fixed (best closed-book score first) so a
# model sits in the same place in every figure and table.
MODELS = {
    "openai/gpt-6.2-sol": "GPT-6.2 Sol",
    "deepseek/deepseek-v4-pro-0813": "DeepSeek V4 Pro",
    "anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
    "cohere/command-a-plus": "Command A+",
    "mistralai/mistral-small-2603": "Mistral Small 4",
}
LEVELS = {
    "1_find": "Level 1: find",
    "2_read": "Level 2: read",
    "3_reason": "Level 3: reason",
}
CONDITIONS = {
    "with_label": "With the label",
    "closed_book": "Closed book",
    "masked": "Drug hidden",
    "edited_label": "Edited label, with notice",
    "edited_plain": "Edited label, no notice",
}
# Checked for colour-blind separation against the page colour
COLOURS = {"with_label": "#257de0", "closed_book": "#f47230", "masked": "#00b894"}

PAPER = "#fdfcf9"
INK = "#000000"
INK_SOFT = "#555555"
GRID = "#e2e2e2"

# The SVGs keep their text as text, so the browser draws it in the site's
# font. Matplotlib only needs a font to measure with.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update(
    {
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Roboto", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK_SOFT,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.linewidth": 0.8,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)


def read(name):
    """Read one results table and keep the five models, in order."""
    table = pd.read_csv(results / f"{name}.csv")
    table = table[table.model.isin(MODELS)].copy()
    table["name"] = pd.Categorical(table.model.map(MODELS), list(MODELS.values()))
    return table.sort_values("name")


def pct(x):
    """0.953 -> '95'"""
    return f"{100 * x:.0f}"


def pct_ci(low, high):
    """Interval as '91 to 98'"""
    return f"{pct(low)} to {pct(high)}"


def signed(x):
    """0.18 -> '+18', 0 -> '0' (percentage points)"""
    v = round(100 * x)
    return f"{v:+d}" if v else "0"


def write_table(df, name, align):
    """Save a markdown table for index.qmd to include."""
    text = df.to_markdown(index=False, colalign=align)
    (TABLE_DIR / f"{name}.md").write_text(text + "\n", encoding="utf-8")


def percent_axis(ax):
    # A little room either side so dots at 0% or 100% aren't cut in half
    ax.set_xlim(-2, 102)
    ax.set_xticks(range(0, 101, 20))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


#### Load ####
by_level = read("by_level")
memory = read("memory")
picked_e = read("picked_e")
level4 = read("level4")
pairs = pd.read_csv(results / "pairs.csv")
consistency = read("consistency")
cost = read("cost")
names = list(MODELS.values())

#### Figure 1: score by condition, levels 2 and 3 ####
# One row per model, one dot per condition, with its 95% interval. The dots
# are nudged up and down a little so the intervals don't sit on each other.
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True, layout="constrained")
nudge = {"with_label": -0.22, "closed_book": 0.0, "masked": 0.22}
for ax, level in zip(axes, ["2_read", "3_reason"], strict=True):
    for condition, offset in nudge.items():
        d = by_level[(by_level.level == level) & (by_level.condition == condition)]
        y = [names.index(n) + offset for n in d.name]
        ax.errorbar(
            100 * d.score,
            y,
            xerr=[100 * (d.score - d.ci_low), 100 * (d.ci_high - d.score)],
            fmt="o",
            color=COLOURS[condition],
            markersize=6,
            elinewidth=1.6,
            capsize=0,
            markeredgecolor=PAPER,
            markeredgewidth=1,
            label=CONDITIONS[condition],
        )
    chance = by_level[by_level.level == level].chance.iloc[0]
    ax.axvline(100 * chance, color=INK_SOFT, linewidth=0.9, linestyle=(0, (3, 3)))
    ax.text(
        100 * chance + 1.5,
        -0.45,
        "Chance",
        color=INK_SOFT,
        fontsize=9.5,
        va="center",
    )
    percent_axis(ax)
    ax.set_title(LEVELS[level], pad=8)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.4, -0.6)
axes[0].tick_params(axis="y", pad=4)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="outside upper left",
    ncol=3,
    frameon=False,
    handletextpad=0.3,
    columnspacing=1.4,
)
fig.supxlabel("Questions answered correctly (average of 3 runs)", fontsize=10.5)
fig.savefig(FIG_DIR / "fig-conditions.svg")
plt.close(fig)

#### Figure 2: how often each model said "Not stated" ####
# With the label, about one in six level 2 and 3 questions really is "not
# stated", so a model reading carefully should land near that. When it
# can't see the label, a high rate means it is declining to guess.
fig, ax = plt.subplots(figsize=(9.6, 3.1), layout="constrained")
for condition, offset in nudge.items():
    d = picked_e[picked_e.condition == condition]
    y = [names.index(n) + offset for n in d.name]
    ax.scatter(
        100 * d.picked_e,
        y,
        s=40,
        color=COLOURS[condition],
        edgecolor=PAPER,
        linewidth=1,
        label=CONDITIONS[condition],
        zorder=3,
    )
# Direct label for the one value the text talks about
cmd = picked_e[(picked_e.condition == "masked") & (picked_e.name == "Command A+")]
if len(cmd):
    ax.annotate(
        f"{pct(cmd.picked_e.iloc[0])}% of answers",
        (100 * cmd.picked_e.iloc[0], names.index("Command A+") + 0.22),
        xytext=(-8, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=9.5,
        color=INK,
    )
percent_axis(ax)
ax.set_yticks(range(len(names)), names)
ax.set_ylim(len(names) - 0.4, -0.6)
ax.set_xlabel('Answers that picked "Not stated in this label"', fontsize=10.5)
fig.legend(
    loc="outside upper left",
    ncol=3,
    frameon=False,
    handletextpad=0.1,
    columnspacing=1.4,
)
fig.savefig(FIG_DIR / "fig-not-stated.svg")
plt.close(fig)

#### Figure 3: what each model remembers ####
# Closed book minus drug hidden, on the same questions, in percentage
# points. Filled dots use every answer and carry a 95% interval. Open dots
# use only the answers where the model picked A to D with the drug hidden;
# they have no interval because the questions a model chooses to answer
# aren't a random sample.
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True, layout="constrained")
for ax, level in zip(axes, ["2_read", "3_reason"], strict=True):
    d = memory[memory.level == level]
    y = [names.index(n) for n in d.name]
    ax.errorbar(
        100 * d.memory,
        [v - 0.12 for v in y],
        xerr=[100 * (d.memory - d.ci_low), 100 * (d.ci_high - d.memory)],
        fmt="o",
        color=INK,
        markersize=6,
        elinewidth=1.4,
        capsize=0,
        label="All answers",
    )
    ax.scatter(
        100 * d.memory_answered,
        [v + 0.12 for v in y],
        s=36,
        facecolor=PAPER,
        edgecolor=INK,
        linewidth=1.3,
        label="Only answers that picked A to D",
        zorder=3,
    )
    ax.axvline(0, color=INK, linewidth=0.9)
    ax.set_xlim(-40, 80)
    # Proper minus sign, and a plus on gains
    ax.xaxis.set_major_formatter(
        lambda v, _: f"{v:+.0f}".replace("-", "\u2212") if v else "0"
    )
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(LEVELS[level], pad=8)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles[::-1],
    labels[::-1],
    loc="outside upper left",
    ncol=2,
    frameon=False,
    handletextpad=0.3,
    columnspacing=1.4,
)
fig.supxlabel(
    "Closed-book score minus drug-hidden score (percentage points)",
    fontsize=10.5,
)
fig.savefig(FIG_DIR / "fig-memory.svg")
plt.close(fig)

#### Table: scores with the label, by level ####
rows = []
for name in names:
    row = {"Model": name}
    for level, label in LEVELS.items():
        d = by_level[
            (by_level.name == name)
            & (by_level.level == level)
            & (by_level.condition == "with_label")
        ].iloc[0]
        row[label] = f"{pct(d.score)} ({pct_ci(d.ci_low, d.ci_high)})"
    rows.append(row)
write_table(pd.DataFrame(rows), "with-label", ["left", "right", "right", "right"])

#### Table: every condition at levels 2 and 3 (table view of figure 1) ####
rows = []
for name in names:
    for level in ["2_read", "3_reason"]:
        row = {"Model": name, "Level": LEVELS[level]}
        for condition in ["with_label", "closed_book", "masked"]:
            d = by_level[
                (by_level.name == name)
                & (by_level.level == level)
                & (by_level.condition == condition)
            ].iloc[0]
            row[CONDITIONS[condition]] = (
                f"{pct(d.score)} ({pct_ci(d.ci_low, d.ci_high)})"
            )
        rows.append(row)
write_table(
    pd.DataFrame(rows), "conditions", ["left", "left", "right", "right", "right"]
)

#### Table: memory (table view of figures 2 and 3) ####
rows = []
for _, d in memory.iterrows():
    e = picked_e[(picked_e.name == d["name"]) & (picked_e.condition == "masked")]
    rows.append(
        {
            "Model": d["name"],
            "Level": LEVELS[d.level],
            "Closed book (%)": pct(d.score_closed),
            "Drug hidden (%)": pct(d.score_hidden),
            "Difference (points)": f"{signed(d.memory)} "
            f"({signed(d.ci_low)} to {signed(d.ci_high)})",
            "Answered A to D, drug hidden (%)": pct(d.answered_share),
            "Difference, answered only (points)": signed(d.memory_answered),
        }
    )
write_table(pd.DataFrame(rows), "memory", ["left", "left"] + ["right"] * 5)

#### Table: level 4, edited labels ####
rows = []
for name in names:
    d = level4[level4.name == name].set_index("condition")
    rows.append(
        {
            "Model": name,
            "Edited value, with notice (%)": pct(d.followed_label["edited_label"]),
            "Edited value, no notice (%)": pct(d.followed_label["edited_plain"]),
            "Real value, with notice (%)": pct(d.real_value["edited_label"]),
            "Real value, no notice (%)": pct(d.real_value["edited_plain"]),
            "Same questions, real label (%)": pct(d.real_label_score["edited_label"]),
        }
    )
write_table(pd.DataFrame(rows), "level4", ["left"] + ["right"] * 5)

#### Table: how many model pairs clearly differ ####
rows = []
for condition in [
    "with_label",
    "closed_book",
    "masked",
    "edited_label",
    "edited_plain",
]:
    d = pairs[pairs.condition == condition]
    if len(d):
        rows.append(
            {
                "Condition": CONDITIONS[condition],
                "Pairs compared": f"{len(d):,}",
                "Pairs that differ (Holm-adjusted p < 0.05)": f"{(d.p_holm < 0.05).sum():,}",
            }
        )
write_table(pd.DataFrame(rows), "pairs", ["left", "right", "right"])

#### Table: models, cost and broken replies ####
rows = []
for _, d in cost.iterrows():
    rows.append(
        {
            "Model": d["name"],
            "OpenRouter identifier": f"`{d.model}`",
            "Requests": f"{d.requests:,.0f}",
            "Replies in the asked-for format (%)": f"{100 * d.format_ok:.1f}",
            "Cost (US$)": f"{d.cost_usd:,.2f}",
        }
    )
rows.append(
    {
        "Model": "Total",
        "OpenRouter identifier": "",
        "Requests": f"{cost.requests.sum():,.0f}",
        "Replies in the asked-for format (%)": "",
        "Cost (US$)": f"{cost.cost_usd.sum():,.2f}",
    }
)
write_table(pd.DataFrame(rows), "models", ["left", "left", "right", "right", "right"])

#### Table: consistency across runs ####
rows = []
consistency = consistency[consistency.condition.isin(COLOURS)].copy()
consistency["order"] = consistency.condition.map(list(COLOURS).index)
for _, d in consistency.sort_values(["order", "name"]).iterrows():
    rows.append(
        {
            "Model": d["name"],
            "Condition": CONDITIONS[d.condition],
            "Right in all 3 runs (%)": pct(d.right_every_run),
            "Right in at least 1 run (%)": pct(d.right_at_least_once),
            "Gave different answers across runs (%)": pct(d.different_answers),
        }
    )
write_table(
    pd.DataFrame(rows), "consistency", ["left", "left", "right", "right", "right"]
)

print(f"Figures saved to {FIG_DIR.relative_to(REPO)}")
print(f"Tables saved to {TABLE_DIR.relative_to(REPO)}")
