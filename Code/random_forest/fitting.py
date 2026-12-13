
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from pathlib import Path

'''
AI Declaration: Usage Level 1: AI was used to append the results in the correct directionary, more precise, line 16
to line 18 were AI generated. Furthermore we used AI to improve the layout of the figure, it helped to implement the desired 
color set in "bar_colors"

Used Model: ChatGPT G with low reasoning
Last use: 3.12.26 11:23h
'''

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "random_forest"

df = pd.read_csv(RESULTS_DIR / "forest_grid_results.csv")

#sort by f1 to get the best and worst setting for each forest size
best = (
    df.sort_values(
        by=["n_estimators", "macro_f1"],
        ascending=[True, False]
    )
    .drop_duplicates(subset="n_estimators")
    .sort_values("n_estimators")
    .reset_index(drop=True)
)

worst = (
    df.sort_values(
        by=["n_estimators", "macro_f1"],
        ascending=[True, True]
    )
    .drop_duplicates(subset="n_estimators")
    .sort_values("n_estimators")
    .reset_index(drop=True)
)

columns = [
    "n_estimators",
    "max_depth",
    "min_samples_leaf",
    "training_accuracy",
    "macro_f1",
    "training_time_seconds"
]

print("\nBEST CONFIGURATION PER N_ESTIMATORS")
print(best[columns].to_string(index=False))

print("\nWORST CONFIGURATION PER N_ESTIMATORS")
print(worst[columns].to_string(index=False))

#save the chosen configurations so it can compare them later
best.to_csv(RESULTS_DIR / "forest_best_configurations.csv", index=False)
worst.to_csv(RESULTS_DIR / "forest_worst_configurations.csv", index=False)


def format_depth(value):
    #turn missing depth into none for the legend and bar labels
    return "None" if pd.isna(value) else str(int(value))


#collect the different depths used so each of it gets a color
depth_values = sorted(int(d) for d in df["max_depth"].dropna().unique())

if df["max_depth"].isna().any():
    depth_values.append(None)

cmap = plt.get_cmap("Purples")
#make each depth a slightly stronger purple then the previous
colors = cmap(np.linspace(0.3, 0.9, len(depth_values)))

depth_colors = {
    depth: colors[i]
    for i, depth in enumerate(depth_values)
}


def plot_configurations(ax, data, title):

    #one bar for every tree number, depth decide the color
    x = np.arange(len(data))

    bar_colors = [
        depth_colors[None if pd.isna(depth) else int(depth)]
        for depth in data["max_depth"]
    ]

    bars = ax.bar(x, data["macro_f1"], color=bar_colors, edgecolor="black", linewidth=0.5, width=0.65)

    for bar, (_, row) in zip(bars, data.iterrows()):
        height = bar.get_height()
        depth = format_depth(row["max_depth"])
        leaf = int(row["min_samples_leaf"])

        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.015, f"{height:.1%}\nd={depth}, leaf={leaf}\nt={row['training_time_seconds']:.2f}s", ha="center", va="bottom", fontsize=14)

    ax.set_xticks(x)
    ax.set_xticklabels(data["n_estimators"].astype(int).astype(str), fontsize=15)
    ax.set_xlabel("Number of trees (n_estimators)", fontsize=18)
    ax.set_ylabel("Validation macro F1", fontsize=18)
    ax.set_title(title, fontsize=17, fontweight="bold")
    ax.tick_params(axis="y", labelsize=15)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


fig, axes = plt.subplots(2, 1, figsize=(14, 11))

#show best above and worst below on the same tree scale
plot_configurations(axes[0], best, "Best Configuration per Number of Trees")
plot_configurations(axes[1], worst, "Worst Configuration per Number of Trees")

max_macro_f1 = max(best["macro_f1"].max(), worst["macro_f1"].max())

for ax in axes:
    ax.set_ylim(0, max(1.05, max_macro_f1 + 0.14))

legend_handles = [
    Patch(facecolor=depth_colors[depth], edgecolor="black", label=f"Depth {depth}")
    for depth in depth_values
]

fig.legend(handles=legend_handles, loc="upper center", ncol=len(depth_values), bbox_to_anchor=(0.5, 0.99), title="Maximum tree depth", fontsize=15, title_fontproperties={"weight": "bold", "size": 15}, prop={"weight": "bold"})

fig.tight_layout(rect=(0, 0, 1, 0.93))

#save the final performance chart as pdf
fig.savefig(RESULTS_DIR / "forest_performance.pdf", bbox_inches="tight")
plt.show()
