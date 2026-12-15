import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MAIN = ["Action", "Adventure", "Casual", "Indie", "RPG", "Racing", "Simulation",
        "Sports", "Strategy", "Massively Multiplayer", "Free To Play"]

t = pd.read_csv("results/analysis/genre_review_level.csv", index_col=0)
t = t[t.index.isin(MAIN) & (t["scored"] >= 5000)].copy()
t["index"] = 100 + 100 * t["composite_d"]      # 100 = average review; 1 point = 0.01 SD
t = t.sort_values("index")

fig, ax = plt.subplots(figsize=(8.5, 5.8))
y = list(range(len(t)))
colors = ["#d55e00" if v < 100 else "#0072b2" for v in t["index"]]
ax.hlines(y, 100, t["index"], color=colors, lw=3)
ax.scatter(t["index"], y, color=colors, s=60, zorder=3)
ax.set_yticks(y)
ax.set_yticklabels(t.index)
for i, v in zip(y, t["index"]):
    ax.text(v + (0.25 if v >= 100 else -0.25), i, f"{v:.1f}", va="center",
            ha="left" if v >= 100 else "right", fontsize=9)
ax.axvline(100, color="black", lw=0.8)
ax.set_xlim(90, 105)
ax.set_xlabel("Review complexity index (100 = average review in the dataset)")
ax.set_title("Writing complexity of Steam reviews by genre (ranked)")
note = ("Index = 100 + 100 x composite effect size (average word length, uncommon-word ratio,\n"
        "Flesch-Kincaid grade, MATTR). One point = 0.01 SD, so the whole range is about 10 points.\n"
        "Reviews of 25+ words judged to be English. Measures complexity of writing, not intelligence.")
fig.text(0.01, 0.01, note, fontsize=7.5, va="bottom")
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig("results/genre_index.png", dpi=200)
print("saved results/genre_index.png")
