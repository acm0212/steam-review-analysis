import numpy as np
import pandas as pd
from scipy import stats

TAGS = ["full", "cut50", "cut15"]
MAIN = ["Action", "Adventure", "Casual", "Indie", "RPG", "Racing", "Simulation",
        "Sports", "Strategy", "Massively Multiplayer", "Free To Play"]
SCORE = ["avg_word_len", "uncommon_ratio", "fk_grade", "mattr"]
MIN_SCORED = 5000
pd.set_option("display.width", 250)


def load(tag):
    d = f"results/{tag}"
    gen = pd.read_csv(f"{d}/{tag}_genre_stats.csv", index_col=0)
    games = pd.read_csv(f"{d}/{tag}_game_stats.csv", index_col=0)
    tot = games.sum()
    out = pd.DataFrame(index=gen.index)
    out["scored"] = gen["mattr__n"]
    for m in SCORE:
        n = tot[m + "__n"]
        mean = tot[m + "__s"] / n
        sd = np.sqrt(max(tot[m + "__ss"] / n - mean ** 2, 0.0))
        out[m + "_d"] = (gen[m + "__s"] / gen[m + "__n"] - mean) / sd
    out["composite_d"] = out[[m + "_d" for m in SCORE]].mean(axis=1)
    n_all = tot["n_reviews"]
    cov = {"tag": tag, "reviews": int(n_all),
           "at_or_above_cutoff": tot["stop_ratio__n"] / n_all,
           "scored": tot["mattr__n"] / n_all,
           "dropped_non_english": (tot["stop_ratio__n"] - tot["mattr__n"]) / tot["stop_ratio__n"]}
    return out, cov


res, cov = {}, []
for t in TAGS:
    res[t], c = load(t)
    cov.append(c)
covdf = pd.DataFrame(cov)
print("COVERAGE BY SETTING (shares of all reviews, except the last column)")
print(covdf.round(4).to_string(index=False))
share = covdf.set_index("tag")["at_or_above_cutoff"]
if not (share["cut50"] < share["full"] < share["cut15"]):
    raise SystemExit("WARNING: the cutoff setting did not reach the ranks. Do not use these results.")

genres = [g for g in MAIN if all(g in res[t].index and res[t].loc[g, "scored"] >= MIN_SCORED for t in TAGS)]
tbl = pd.DataFrame({t: res[t].loc[genres, "composite_d"] for t in TAGS})
for t in TAGS:
    tbl["rank_" + t] = tbl[t].rank(ascending=False)
tbl = tbl.sort_values("rank_full")
tbl.to_csv("results/analysis/cutoff_sensitivity.csv")
print("\nCOMPOSITE d BY CUTOFF (main genres)")
print(tbl.round(3).to_string())
for t in ["cut50", "cut15"]:
    rho, p = stats.spearmanr(tbl["full"], tbl[t])
    print(f"Spearman rho, full (25 words) vs {t}: {rho:.3f}  (p = {p:.3g}, {len(tbl)} genres)")
print("\nPer-metric rank agreement with the 25-word run:")
for m in SCORE:
    a = stats.spearmanr(res["full"].loc[genres, m + "_d"], res["cut50"].loc[genres, m + "_d"])[0]
    b = stats.spearmanr(res["full"].loc[genres, m + "_d"], res["cut15"].loc[genres, m + "_d"])[0]
    print(f"  {m:15s} vs cut50 = {a:.3f}   vs cut15 = {b:.3f}")
