"""Aggregate figures for the case study."""
import matplotlib.pyplot as plt
import numpy as np

from experiment import CANDIDATES, PLAIN, TUNED

INK = "#193945"
ACCENT = "#087766"
ORANGE = "#ae4a20"
GRAY = "#556c77"


def comparison_chart(results):
    """High accuracy can coexist with zero detections in the smallest class."""
    fixed = results.loc[list(CANDIDATES)]
    y = np.arange(len(fixed))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.65), dpi=135, sharey=True)
    for ax, col, title, color in zip(axes, ["accuracy", "recall_2"],
            ["All classes   /   Accuracy", "Class 2   /   Recall"], [INK, ACCENT]):
        values = fixed[col].values
        ax.barh(y, values, height=.54, color=color)
        for i, val in enumerate(values):
            ax.text(val+.018, i, f"{val:.1%}", va="center", color=color, fontsize=9)
        ax.set_title(title, loc="left", fontsize=11, weight="bold", color=color, pad=13)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, .25, .50, .75, 1], ["0", "25%", "50%", "75%", "100%"])
        ax.tick_params(length=0, labelcolor=GRAY, pad=7, labelsize=9)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e1e9e9")
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, fixed.index)
    axes[0].invert_yaxis()
    fig.tight_layout(pad=1.1)
    return fig


def error_chart(report):
    """Plot the two decision rules applied to exactly the same probabilities."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), dpi=130)
    for ax, name, title in zip(axes, [PLAIN, TUNED], ["Highest probability", "Validation-selected rule"]):
        cm = np.asarray(report["matrices"][name])
        ax.set_title(title, fontsize=11, color=INK, fontweight="bold", pad=10)
        for i, j in np.ndindex(3, 3):
            bg, fg = ("#d5efe6", ACCENT) if i == j else ("#f0f3f5", GRAY)
            if i != j and 2 in (i, j):
                bg, fg = "#ffebdd", ORANGE
            ax.add_patch(plt.Rectangle((j-.48, i-.48), .96, .96, color=bg, lw=0))
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=fg,
                    fontsize=13, fontweight="bold")
        ax.set(xlim=(-.5, 2.5), ylim=(2.5, -.5), xticks=[0, 1, 2], yticks=[0, 1, 2])
        ax.tick_params(length=0, labelcolor=GRAY)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Predicted class", color=GRAY)
        ax.set_ylabel("Observed class", color=GRAY)
    fig.tight_layout()
    return fig
