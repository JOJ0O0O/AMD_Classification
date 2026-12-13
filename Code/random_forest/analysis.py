
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

'''
AI Declaration: Usage level 1: We used AI here to improve the quality of the plot, as in fitting.py we used the same 
color set and again it was correctly and smoothly implemented by AI. 

Used Model: ChatGPT G with low reasoning
Last use: 03.12.26 17:35h
'''

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "random_forest"
#load the complete grid result so each hyperparameter can be checked
df = pd.read_csv(RESULTS_DIR / "forest_grid_results.csv")
purple = plt.get_cmap("Purples")

#keep only trees without depth limit and with smallest leaf size
by_n = df[df["max_depth"].isna() & (df["min_samples_leaf"] == 1)].sort_values("n_estimators")
#hold tree number and leaf size fixed while looking at depth
by_depth = df[(df["n_estimators"] == 100) & (df["min_samples_leaf"] == 1)].copy()
by_depth["depth"] = by_depth["max_depth"].apply(lambda d: "None" if pd.isna(d) else str(int(d)))
by_depth = by_depth.set_index("depth").loc[["4", "6", "8", "12", "16", "20", "None"]].reset_index()
#hold tree number and depth fixed while looking at leaf size
by_leaf = df[(df["n_estimators"] == 100) & df["max_depth"].isna()].sort_values("min_samples_leaf")

#find the highest f1 result separately for every forest size
best = df.sort_values(["macro_f1"], ascending=[False]).drop_duplicates("n_estimators").sort_values("n_estimators").copy()
#also keep the lowest f1 result so both side can be compared
worst = df.sort_values(["macro_f1"], ascending=[True]).drop_duplicates("n_estimators").sort_values("n_estimators").copy()

for name, data, column in [("Number of trees (depth=None, leaf=1)", by_n, "n_estimators"), ("Maximum depth (n=100, leaf=1)", by_depth, "depth"), ("Minimum leaf size (n=100, depth=None)", by_leaf, "min_samples_leaf"), ("Best configuration per n", best, "n_estimators"), ("Worst configuration per n", worst, "n_estimators")]:
    table = data[[column, "training_accuracy", "macro_f1"]].copy()
    #show rough gap between training accuracy and validation macro f1
    table["train_macro_f1_gap"] = table["training_accuracy"] - table["macro_f1"]
    print(f"\n{name}\n{table.to_string(index=False, float_format=lambda v: f'{v:.3f}')}")

#make four stacked plots for the different hyperparameter views
fig, axes = plt.subplots(4, 1, figsize=(11, 15))

for ax, data, x, title, xlabel in [
    (axes[0], by_n, "n_estimators", "1. Number of trees | depth=None, leaf=1", "Number of trees"),
    (axes[1], by_depth, "depth", "2. Maximum depth | n=100, leaf=1", "Maximum tree depth"),
    (axes[2], by_leaf, "min_samples_leaf", "3. Minimum leaf size | n=100, depth=None", "Minimum samples per leaf"),
]:
    ax.plot(data[x], data["macro_f1"], "o-", color=purple(0.8), linewidth=2.4, markersize=7)
    ax.set_title(title, fontsize=18, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=18)
    ax.set_ylabel("Validation macro-F1", fontsize=18)
    ax.tick_params(axis="both", labelsize=16)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.25)

axes[0].set_xscale("log")
axes[0].set_xticks(by_n["n_estimators"])
axes[0].set_xticklabels(by_n["n_estimators"].astype(str))
axes[0].minorticks_off()
#leaf values are normal numbers, no logarithmic scale needed
axes[2].set_xticks(by_leaf["min_samples_leaf"])

#compare amd f1 for the best and worst selected configurations
axes[3].plot(best["n_estimators"], best["amd_f1_score"], "o-", color=purple(0.85), linewidth=2.4, label="Overall best configuration")
axes[3].plot(worst["n_estimators"], worst["amd_f1_score"], "s--", color=purple(0.45), linewidth=2.2, label="Overall worst configuration")
axes[3].set_xscale("log")
axes[3].set_xticks(best["n_estimators"])
axes[3].set_xticklabels(best["n_estimators"].astype(str), fontsize=16)
axes[3].minorticks_off()
axes[3].set_title("4. AMD F1 | best vs. worst overall configuration per n", fontsize=18, fontweight="bold")
axes[3].set_xlabel("Number of trees", fontsize=18)
axes[3].set_ylabel("Validation AMD F1", fontsize=18)
axes[3].tick_params(axis="both", labelsize=16)
axes[3].yaxis.set_major_formatter(PercentFormatter(1))
axes[3].grid(alpha=0.25)
axes[3].legend(fontsize=16)

fig.tight_layout(rect=(0, 0, 1, 0.97))
#save chart as pdf and also display it
fig.savefig(RESULTS_DIR / "forest_analysis_amd.pdf", bbox_inches="tight")
plt.show()
