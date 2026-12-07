"""
Purpose: Makes the figures and tables for the website from the results
    tables.
Author: Shrey Sati
Date: 6 December 2026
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
    and green is drug hidden. Each model gets its own shaded row, and the
    conditions are also named on the chart, so nothing depends on colour
    alone.

    The SVGs go straight into the page, not in an <img> tag. That lets the
    page swap their colours for dark mode, and lets the hover labels and
    "highlight a model" menu find each mark. A tagged mark carries the model
    and the numbers in data- attributes. Opened on its own, each SVG still
    shows the light colours.
"""

import argparse
import html
import io
import logging
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from matplotlib.lines import Line2D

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

# Light-mode colours. The page swaps each one for its dark-mode value
# through a CSS variable of the same name (see styles.scss), so no two
# entries can share a colour. Ink isn't pure black because matplotlib
# leaves black text without a colour, and then it can't be swapped.
THEME = {
    "ink": "#121212",
    "ink-soft": "#545454",
    "fig-grid": "#dcd8cf",
    "fig-band": "#f0ede6",
    "c-label": "#257de0",
    "c-closed": "#f47230",
    "c-hidden": "#00b894",
}
INK = THEME["ink"]
INK_SOFT = THEME["ink-soft"]
GRID = THEME["fig-grid"]
BAND = THEME["fig-band"]
# Checked for colour-blind separation on the page colour, in both modes
COLOURS = {
    "with_label": THEME["c-label"],
    "closed_book": THEME["c-closed"],
    "masked": THEME["c-hidden"],
}

# Three text sizes: names and axis titles, notes and legend, tick labels
BIG, MID, SMALL = 12, 10.5, 10
CONDENSED = ["Roboto Condensed", "Arial Narrow", "DejaVu Sans"]

# The SVGs keep their text as text, so the browser draws it in the site's
# font. Matplotlib only needs a font to measure with.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update(
    {
        "svg.fonttype": "none",
        # Same ids on every run, so a re-run doesn't rewrite unchanged files
        "svg.hashsalt": "fda-bench",
        "font.family": "sans-serif",
        "font.sans-serif": ["Roboto", "Arial", "DejaVu Sans"],
        "font.size": BIG,
        # No background: the figure sits on the page's own panel colour
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK_SOFT,
        "ytick.color": INK,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": BIG,
        "axes.labelsize": BIG,
        "legend.fontsize": MID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.linewidth": 1,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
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
    """0.18 -> '+18', -0.03 -> '−3', 0 -> '0' (percentage points)"""
    v = round(100 * x)
    return f"{v:+d}".replace("-", "−") if v else "0"


def with_ci(value, low, high):
    """'95 (89 to 100)', with the interval in a span the page shows smaller."""
    return f"{value} [({low} to {high})]{{.ci}}"


def write_table(df, name, align):
    """Save a markdown table for index.qmd to include."""
    text = df.to_markdown(index=False, colalign=align)
    (TABLE_DIR / f"{name}.md").write_text(text + "\n", encoding="utf-8")


#### Helpers for the figures ####
# Every mark that should answer to hover is given an id (matplotlib's "gid")
# and listed in `marks` with the attributes to add to it in the SVG.
marks = {}


def tag(artist, model=None, title=None, tip=None, condition=None):
    """Give an artist an id and remember what the page should know about it."""
    gid = f"m{len(marks)}"
    artist.set_gid(gid)
    attrs = {}
    if model is not None:
        attrs["class"] = "mark"
        attrs["data-model"] = model
        # Position in the model order, used to stagger the fade-in
        attrs["style"] = f"--i: {names.index(model)}"
    elif condition is not None:
        # A legend entry: hovering it picks out that condition's marks
        attrs["class"] = "legend-key"
    if title is not None:
        attrs["data-title"] = title
    if tip is not None:
        attrs["data-tip"] = tip
    if condition is not None:
        attrs["data-cond"] = condition
    marks[gid] = attrs


def model_rows(ax, half_height, show_names=True):
    """One shaded band per model, so a model's marks read as one group."""
    for i, name in enumerate(names):
        band = ax.axhspan(i - half_height, i + half_height, color=BAND, lw=0, zorder=0)
        tag(band, model=name)
    if show_names:
        ax.set_yticks(range(len(names)), names)
        for i, label in enumerate(ax.get_yticklabels()):
            tag(label, model=names[i])
    else:
        # A panel sharing the y-axis: the names are already on the left one
        ax.tick_params(labelleft=False)
    ax.tick_params(axis="y", pad=8)


def percent_axis(ax):
    # A little room either side so dots at 0% or 100% aren't cut in half
    ax.set_xlim(-2.5, 102.5)
    ax.set_xticks(range(0, 101, 20))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def panel_title(ax, text):
    ax.set_title(
        text,
        loc="left",
        fontsize=BIG,
        fontweight="bold",
        fontstyle="italic",
        fontfamily=CONDENSED,
        pad=10,
    )


def point_with_interval(ax, x, low, high, y, colour, face=None):
    """A dot with a horizontal 95% interval; returns both artists."""
    line = ax.plot(
        [low, high], [y, y], color=colour, lw=2.2, solid_capstyle="round", zorder=2
    )[0]
    dot = ax.plot(
        x,
        y,
        "o",
        ms=8,
        color=colour,
        mfc=colour if face is None else face,
        mec=BAND if face is None else colour,
        mew=1.4 if face is None else 1.8,
        zorder=3,
    )[0]
    return line, dot


def legend(fig, handles, labels, conditions, ncol):
    leg = fig.legend(
        handles,
        labels,
        loc="outside upper left",
        ncol=ncol,
        frameon=False,
        handletextpad=0.5,
        columnspacing=1.8,
        handlelength=1.6,
    )
    for text, handle, condition in zip(
        leg.get_texts(), leg.legend_handles, conditions, strict=True
    ):
        tag(text, condition=condition)
        tag(handle, condition=condition)
    return leg


def save_svg(fig, name):
    """Save a figure as an SVG that can be pasted into the page."""
    buf = io.StringIO()
    fig.savefig(buf, format="svg")
    svg = buf.getvalue()
    # Drop the XML header and the metadata (which holds the save time)
    svg = svg[svg.index("<svg") :]
    svg = re.sub(r"\s*<metadata>.*?</metadata>", "", svg, flags=re.DOTALL)
    # Matplotlib's style rule applies to "*", which inside a web page means
    # every element; keep it to this figure
    svg = svg.replace("<svg ", f'<svg class="fda-fig {name}" ', 1)
    svg = svg.replace("*{stroke-linejoin", f".{name} *{{stroke-linejoin")
    # Colours become CSS variables, with the light colour as the fallback
    for var, colour in THEME.items():
        svg = svg.replace(colour, f"var(--{var}, {colour})")
    # Make the ids unique to this figure, since all three share one page
    svg = svg.replace('id="', f'id="{name}-')
    svg = svg.replace("url(#", f"url(#{name}-")
    svg = svg.replace('xlink:href="#', f'xlink:href="#{name}-')
    # Add the hover data to the tagged marks
    for gid, attrs in marks.items():
        extra = " ".join(
            f'{k}="{html.escape(v, quote=True)}"' for k, v in attrs.items()
        )
        svg = svg.replace(f'<g id="{name}-{gid}">', f'<g id="{name}-{gid}" {extra}>', 1)
    (FIG_DIR / f"{name}.svg").write_text(svg, encoding="utf-8")
    plt.close(fig)
    marks.clear()


#### Load ####
by_level = read("by_level")
memory = read("memory")
picked_e = read("picked_e")
level4 = read("level4")
pairs = pd.read_csv(results / "pairs.csv")
consistency = read("consistency")
cost = read("cost")
names = list(MODELS.values())

# The three condition rows inside each model's band, top to bottom
ROW = {"with_label": -0.27, "closed_book": 0.0, "masked": 0.27}
condition_handles = [
    Line2D([0], [0], color=COLOURS[c], lw=2.2, marker="o", ms=8, mec=BAND, mew=1.4)
    for c in ROW
]

#### Figure 1: score by condition, levels 2 and 3 ####
# One shaded band per model, with one row per condition inside it: a dot for
# the average of 3 runs and a line for its 95% interval.
fig, axes = plt.subplots(1, 2, figsize=(7.8, 5.1), sharey=True, layout="constrained")
fig.get_layout_engine().set(wspace=0.04)
for ax, level in zip(axes, ["2_read", "3_reason"], strict=True):
    model_rows(ax, 0.45, show_names=ax is axes[0])
    n = {}
    for condition, offset in ROW.items():
        d = by_level[(by_level.level == level) & (by_level.condition == condition)]
        n[condition] = d.n_questions.iloc[0]
        for _, r in d.iterrows():
            y = names.index(r["name"]) + offset
            for artist in point_with_interval(
                ax,
                100 * r.score,
                100 * r.ci_low,
                100 * r.ci_high,
                y,
                COLOURS[condition],
            ):
                tag(
                    artist,
                    model=r["name"],
                    title=r["name"],
                    tip=f"{LEVELS[level]}|{CONDITIONS[condition]}: {pct(r.score)}%"
                    f"|95% interval {pct_ci(r.ci_low, r.ci_high)}"
                    f"|{r.n_questions} questions, 3 runs each",
                    condition=condition,
                )
    chance = 100 * by_level[by_level.level == level].chance.iloc[0]
    ax.axvline(chance, color=INK_SOFT, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    ax.text(
        chance + 1.5,
        -0.66,
        f"Chance ({chance:.0f}%)",
        color=INK_SOFT,
        fontsize=MID,
        va="center",
    )
    percent_axis(ax)
    panel_title(ax, LEVELS[level])
    ax.set_ylim(len(names) - 0.5, -0.85)

# Name the three rows inside the first model's band, next to the marks
ax = axes[0]
for condition, offset in ROW.items():
    r = by_level[
        (by_level.level == "2_read")
        & (by_level.condition == condition)
        & (by_level.name == names[0])
    ].iloc[0]
    if 100 * r.ci_low > 35:
        x, ha = 100 * r.ci_low - 3, "right"
    else:
        x, ha = 100 * r.ci_high + 3, "left"
    ax.text(
        x,
        offset,
        CONDITIONS[condition],
        ha=ha,
        va="center",
        fontsize=MID,
        color=INK_SOFT,
    )

legend(fig, condition_handles, [CONDITIONS[c] for c in ROW], list(ROW), ncol=3)
fig.supxlabel("Questions answered correctly (average of 3 runs)", fontsize=BIG)
save_svg(fig, "fig-conditions")

#### Figure 2: how often each model said "Not stated" ####
# With the label, about one in six level 2 and 3 questions really is "not
# stated", so a model reading carefully should land near that. When it
# can't see the label, a high rate means it is declining to guess. Each
# share is a stem from zero with a dot at the end.
fig, ax = plt.subplots(figsize=(7.8, 4.3), layout="constrained")
model_rows(ax, 0.45)
for condition, offset in ROW.items():
    d = picked_e[picked_e.condition == condition]
    for _, r in d.iterrows():
        y = names.index(r["name"]) + offset
        stem = ax.plot(
            [0, 100 * r.picked_e], [y, y], color=INK_SOFT, lw=1, alpha=0.6, zorder=2
        )[0]
        dot = ax.plot(
            100 * r.picked_e,
            y,
            "o",
            ms=8,
            color=COLOURS[condition],
            mec=BAND,
            mew=1.4,
            zorder=3,
        )[0]
        for artist in (stem, dot):
            tag(
                artist,
                model=r["name"],
                title=r["name"],
                tip=f"{CONDITIONS[condition]}|{pct(r.picked_e)}% of answers picked “Not stated”",
                condition=condition,
            )
        # The drug-hidden shares are the ones the text talks about
        if condition == "masked":
            ax.text(
                100 * r.picked_e + 2.2,
                y,
                f"{pct(r.picked_e)}%",
                va="center",
                fontsize=MID,
                color=INK,
            )

# Share of with-label questions that have no answer in the label
not_stated_share = 20 / 117
ax.axvline(
    100 * not_stated_share, color=INK_SOFT, linewidth=1, linestyle=(0, (3, 3)), zorder=1
)
ax.text(
    100 * not_stated_share + 1.5,
    -0.66,
    f"Questions the label doesn't answer ({pct(not_stated_share)}%)",
    color=INK_SOFT,
    fontsize=MID,
    va="center",
)
# Name the rows at the right end of the band with the most room there
quiet = (
    picked_e[picked_e.condition.isin(ROW)]
    .groupby("name", observed=True)
    .picked_e.max()
    .idxmin()
)
for condition, offset in ROW.items():
    ax.text(
        100,
        names.index(quiet) + offset,
        CONDITIONS[condition],
        ha="right",
        va="center",
        fontsize=MID,
        color=INK_SOFT,
    )
percent_axis(ax)
ax.set_ylim(len(names) - 0.5, -0.85)
ax.set_xlabel(
    "Answers that picked “Not stated in this label” (levels 2 and 3 together)"
)
legend(fig, condition_handles, [CONDITIONS[c] for c in ROW], list(ROW), ncol=3)
save_svg(fig, "fig-not-stated")

#### Figure 3: what each model remembers ####
# Closed book minus drug hidden, on the same questions, in percentage
# points. Filled dots use every answer and carry a 95% interval. Open dots
# use only the answers where the model picked A to D with the drug hidden;
# they have no interval because the questions a model chooses to answer
# aren't a random sample.
ROW2 = {"all": -0.17, "answered": 0.17}
NAMES2 = {"all": "All answers", "answered": "Only answers that picked A to D"}
fig, axes = plt.subplots(1, 2, figsize=(7.8, 4.2), sharey=True, layout="constrained")
fig.get_layout_engine().set(wspace=0.04)
for ax, level in zip(axes, ["2_read", "3_reason"], strict=True):
    model_rows(ax, 0.38, show_names=ax is axes[0])
    d = memory[memory.level == level]
    for _, r in d.iterrows():
        y = names.index(r["name"])
        for artist in point_with_interval(
            ax, 100 * r.memory, 100 * r.ci_low, 100 * r.ci_high, y + ROW2["all"], INK
        ):
            tag(
                artist,
                model=r["name"],
                title=r["name"],
                tip=f"{LEVELS[level]}|All answers: {signed(r.memory)} points"
                f"|95% interval {signed(r.ci_low)} to {signed(r.ci_high)}"
                f"|Closed book {pct(r.score_closed)}%, drug hidden {pct(r.score_hidden)}%",
                condition="all",
            )
        dot = ax.plot(
            100 * r.memory_answered,
            y + ROW2["answered"],
            "o",
            ms=8,
            mfc=BAND,
            mec=INK,
            mew=1.8,
            zorder=3,
        )[0]
        tag(
            dot,
            model=r["name"],
            title=r["name"],
            tip=f"{LEVELS[level]}|Answered A to D only: {signed(r.memory_answered)} points"
            f"|Closed book {pct(r.score_closed)}%, drug hidden on those answers"
            f" {pct(r.score_hidden_answered)}%"
            f"|{pct(r.answered_share)}% of drug-hidden answers picked A to D",
            condition="answered",
        )
    ax.axvline(0, color=INK_SOFT, linewidth=1.2, zorder=1)
    ax.set_xlim(-42, 82)
    ax.set_xticks(range(-40, 81, 20))
    # Proper minus sign, and a plus on gains
    ax.xaxis.set_major_formatter(
        lambda v, _: f"{v:+.0f}".replace("-", "−") if v else "0"
    )
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    panel_title(ax, LEVELS[level])
    ax.set_ylim(len(names) - 0.5, -0.5)

# Name the two rows inside the first model's band, to the right of the marks
r = memory[(memory.level == "2_read") & (memory.name == names[0])].iloc[0]
for key, x in [("all", r.ci_high), ("answered", r.memory_answered)]:
    axes[0].text(
        100 * x + 4.5,
        ROW2[key],
        NAMES2[key],
        ha="left",
        va="center",
        fontsize=MID,
        color=INK_SOFT,
    )

legend(
    fig,
    [
        Line2D([0], [0], color=INK, lw=2.2, marker="o", ms=8, mec=BAND, mew=1.4),
        Line2D([0], [0], lw=0, marker="o", ms=8, mfc=BAND, mec=INK, mew=1.8),
    ],
    ["All answers, with 95% interval", NAMES2["answered"]],
    ["all", "answered"],
    ncol=2,
)
fig.supxlabel(
    "Closed-book score minus drug-hidden score (percentage points)", fontsize=BIG
)
save_svg(fig, "fig-memory")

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
        row[label] = with_ci(pct(d.score), pct(d.ci_low), pct(d.ci_high))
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
            row[CONDITIONS[condition]] = with_ci(
                pct(d.score), pct(d.ci_low), pct(d.ci_high)
            )
        rows.append(row)
write_table(
    pd.DataFrame(rows), "conditions", ["left", "left", "right", "right", "right"]
)

#### Table: "Not stated" answers (table view of figure 2) ####
rows = []
for name in names:
    d = picked_e[picked_e.name == name].set_index("condition")
    row = {"Model": name}
    for condition in ROW:
        row[f"{CONDITIONS[condition]} (%)"] = pct(d.picked_e[condition])
    rows.append(row)
write_table(pd.DataFrame(rows), "not-stated", ["left", "right", "right", "right"])

#### Table: memory (table view of figure 3) ####
rows = []
for _, d in memory.iterrows():
    rows.append(
        {
            "Model": d["name"],
            "Level": LEVELS[d.level],
            "Closed book (%)": pct(d.score_closed),
            "Drug hidden (%)": pct(d.score_hidden),
            "Difference (points)": with_ci(
                signed(d.memory), signed(d.ci_low), signed(d.ci_high)
            ),
            "Answered A to D, drug hidden (%)": pct(d.answered_share),
            # Drug-hidden accuracy counting only the answers that picked A
            # to D; closed book minus this is the last column
            "Drug hidden, answered only (%)": pct(d.score_hidden_answered),
            "Difference, answered only (points)": signed(d.memory_answered),
        }
    )
write_table(pd.DataFrame(rows), "memory", ["left", "left"] + ["right"] * 6)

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
# Condition comes first so the page can group the rows under it
rows = []
consistency = consistency[consistency.condition.isin(COLOURS)].copy()
consistency["order"] = consistency.condition.map(list(COLOURS).index)
for _, d in consistency.sort_values(["order", "name"]).iterrows():
    rows.append(
        {
            "Condition": CONDITIONS[d.condition],
            "Model": d["name"],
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
