import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

b = pd.read_csv("results/benchmark_all.csv")
s = b[b.tag.str.startswith("strong_")].sort_values("ranks")
t1 = s.loc[s.ranks == 1, "seconds"].iloc[0]
speedup = t1 / s["seconds"]
d = b[b.tag.str.startswith("size_") | (b.tag == "strong_8")].sort_values("reviews")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(s["ranks"], speedup, "o-", label="measured")
ax[0].plot(s["ranks"], s["ranks"], "k--", label="ideal")
for r, sp in zip(s["ranks"], speedup):
    ax[0].annotate(f"{sp:.1f}x", (r, sp), textcoords="offset points", xytext=(0, 7), ha="center")
ax[0].set_xlabel("MPI ranks (cores)")
ax[0].set_ylabel("Speedup vs 1 rank")
ax[0].set_title("Strong scaling (64 parts, 4.9M reviews)")
ax[0].legend()
ax[1].plot(d["reviews"] / 1e6, d["seconds"], "o-")
ax[1].set_xlabel("Reviews processed (millions)")
ax[1].set_ylabel("Runtime (s), 8 ranks")
ax[1].set_title("Runtime vs data size (8 ranks)")
plt.tight_layout()
plt.savefig("results/scaling.png", dpi=200)
print("saved results/scaling.png")
