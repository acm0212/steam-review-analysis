import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MAIN = ["Action", "Adventure", "Casual", "Indie", "RPG", "Racing", "Simulation",
        "Sports", "Strategy", "Massively Multiplayer", "Free To Play"]
SCORE = ["avg_word_len", "uncommon_ratio", "fk_grade", "mattr"]
XLIM = 0.2    # 0.2 SD is the conventional "small effect"; shrink to 0.1 to zoom in

t = pd.read_csv("results/analysis/genre_review_level.csv", index_col=0)
t = t[t.index.isin(MAIN) & (t["scored"] >= 5000)].sort_values("composite_d")
note = ("Composite = mean effect size of average word length, uncommon-word ratio, Flesch-Kincaid "
        "grade and MATTR.\nReviews of 25+ words judged to be English (16.7M of 51.5M). "
        "Measures complexity of writing, not intelligence.")

# ---- Figure 1: composite effect size by genre ----
fig, ax = plt.subplots(figsize=(8.5, 5.8))
y = range(len(t))
colors = ["#d55e00" if v < 0 else "#0072b2" for v in t["composite_d"]]
ax.barh(list(y), t["composite_d"], color=colors)
ax.set_yticks(list(y))
ax.set_yticklabels([f"{g}  ({n / 1e6:.1f}M)" for g, n in zip(t.index, t["scored"])])
for i, v in zip(y, t["composite_d"]):
    ax.text(v + (0.004 if v >= 0 else -0.004), i, f"{v:+.3f}", va="center",
            ha="left" if v >= 0 else "right", fontsize=9)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlim(-XLIM, XLIM)
ax.set_xlabel("Composite effect size (SD units; 0 = average of all reviews)")
ax.set_title("Writing complexity of Steam reviews by genre")
fig.text(0.01, 0.01, note, fontsize=7.5, va="bottom")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig("results/genre_composite.png", dpi=200)

# ---- Figure 2: which metrics drive it ----
cols = [m + "_d" for m in SCORE] + ["composite_d"]
data = t.sort_values("composite_d", ascending=False)[cols]
fig2, ax2 = plt.subplots(figsize=(8.5, 5.8))
im = ax2.imshow(data.to_numpy(), cmap="RdBu", vmin=-XLIM, vmax=XLIM, aspect="auto")
ax2.set_xticks(range(len(cols)))
ax2.set_xticklabels(["avg word\nlength", "uncommon-\nword ratio", "Flesch-Kincaid\ngrade",
                     "MATTR\n(word variety)", "composite"])
ax2.set_yticks(range(len(data)))
ax2.set_yticklabels(data.index)
for i in range(data.shape[0]):
    for j in range(data.shape[1]):
        ax2.text(j, i, f"{data.iat[i, j]:+.2f}", ha="center", va="center", fontsize=9)
fig2.colorbar(im, ax=ax2, label="effect size d (SD units)")
ax2.set_title("Effect size by genre and metric (blue = more complex than average)")
fig2.tight_layout()
fig2.savefig("results/genre_heatmap.png", dpi=200)
print("saved results/genre_composite.png and results/genre_heatmap.png")
