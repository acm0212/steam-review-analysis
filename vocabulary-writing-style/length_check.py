import numpy as np
import pandas as pd
from scipy import stats

R = "results/full"
OUT = "results/analysis"
DROP = {"Early Access"}
MAIN = ["Action", "Adventure", "Casual", "Indie", "RPG", "Racing", "Simulation",
        "Sports", "Strategy", "Massively Multiplayer", "Free To Play"]
SCORE = ["avg_word_len", "uncommon_ratio", "fk_grade", "mattr"]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def clean_genres(s):
    if not isinstance(s, str):
        return ["Unknown"]
    out = [x.strip() for x in s.split(",") if x.strip() and x.strip() not in DROP]
    return out or ["Unknown"]


sm = pd.read_parquet(f"{R}/full_sample.parquet")
sc = sm[sm["mattr"].notna()].copy()
print(f"sample reviews: {len(sm):,} | scored: {len(sc):,} ({len(sc) / len(sm):.1%})")

labels = ["25-34", "35-49", "50-74", "75-124", "125+"]
sc["len_bin"] = pd.cut(sc["n_words"], bins=[24, 34, 49, 74, 124, np.inf], labels=labels).astype(str)

by_bin = sc.groupby("len_bin")[SCORE].mean().reindex(labels)
by_bin.insert(0, "share_of_scored", sc["len_bin"].value_counts(normalize=True).reindex(labels))
print("\nMEAN OF EACH METRIC BY REVIEW LENGTH (scored reviews)")
print(by_bin.round(4).to_string())
print("\nSpearman rho between n_words and each metric (scored reviews):")
for m in SCORE:
    x = sc[["n_words", m]].dropna()
    rho, _ = stats.spearmanr(x["n_words"], x[m])
    print(f"  {m:15s} rho = {rho:+.3f}  (n = {len(x):,})")

for m in SCORE:
    grp = sc.groupby("len_bin")[m]
    sc[m + "_z"] = (sc[m] - sc[m].mean()) / sc[m].std()
    sc[m + "_zadj"] = (sc[m] - grp.transform("mean")) / grp.transform("std")

sc["genre"] = sc["genres"].map(clean_genres)
ex = sc.explode("genre")
rows = []
for gname in MAIN:
    e = ex[ex["genre"] == gname]
    if len(e) < 500:
        continue
    row = {"genre": gname, "scored_in_sample": len(e), "median_n_words": e["n_words"].median()}
    for m in SCORE:
        row[m + "_unadj"] = e[m + "_z"].mean()
        row[m + "_adj"] = e[m + "_zadj"].mean()
    rows.append(row)
t = pd.DataFrame(rows).set_index("genre")
t["composite_unadj"] = t[[m + "_unadj" for m in SCORE]].mean(axis=1)
t["composite_adj"] = t[[m + "_adj" for m in SCORE]].mean(axis=1)
t["approx_se"] = 1 / np.sqrt(t["scored_in_sample"])
t["rank_unadj"] = t["composite_unadj"].rank(ascending=False)
t["rank_adj"] = t["composite_adj"].rank(ascending=False)
full = pd.read_csv(f"{OUT}/genre_review_level.csv", index_col=0)["composite_d"]
t["full_data_d"] = full.reindex(t.index)
t = t.sort_values("rank_unadj")
t.to_csv(f"{OUT}/length_check.csv")
by_bin.to_csv(f"{OUT}/length_bins.csv")

print("\nGENRE COMPOSITE: unadjusted vs length-adjusted (sample; scores in SD units)")
print(t[["scored_in_sample", "median_n_words", "composite_unadj", "composite_adj",
         "approx_se", "rank_unadj", "rank_adj", "full_data_d"]].round(3).to_string())
r1, _ = stats.spearmanr(t["composite_unadj"], t["full_data_d"])
r2, _ = stats.spearmanr(t["composite_unadj"], t["composite_adj"])
print(f"\nSpearman: sample unadjusted vs full-data d      = {r1:.3f}")
print(f"Spearman: unadjusted vs length-adjusted ranking = {r2:.3f}  ({len(t)} genres)")
print("Differences smaller than about 2 x approx_se are within sampling noise.")
