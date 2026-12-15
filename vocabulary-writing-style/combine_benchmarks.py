import glob
import pandas as pd

b = pd.concat([pd.read_csv(f) for f in glob.glob("results/*/benchmark.csv")], ignore_index=True)
b = b.sort_values("tag").reset_index(drop=True)
print(b.to_string(index=False))
b.to_csv("results/benchmark_all.csv", index=False)
s = b[b.tag.str.startswith("strong_")].sort_values("ranks")
print("\nsame review count in all strong runs:", s["reviews"].nunique() == 1)
t1 = s.loc[s.ranks == 1, "seconds"].iloc[0]
s = s.assign(speedup=(t1 / s.seconds).round(2), efficiency=(t1 / s.seconds / s.ranks).round(2))
print(); print(s[["ranks", "seconds", "speedup", "efficiency"]].to_string(index=False))
