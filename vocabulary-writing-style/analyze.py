import os
import numpy as np
import pandas as pd
from scipy import stats

R = "results/full"
OUT = "results/analysis"
os.makedirs(OUT, exist_ok=True)

EXPECTED_REVIEWS = 51_544_612
MIN_SCORED = 5000        # a genre needs this many scored reviews to be ranked
MIN_GAME_SCORED = 100    # a game needs this many scored reviews for the game-level check
MIN_GENRE_GAMES = 30     # a genre needs this many games in the game-level check
MIN_GAME_TOP = 500       # minimum scored reviews for the top/bottom game list
MIN_GROUP = 300          # minimum scored reviews per single-genre group (sample)

DROP = {"Early Access"}
MAIN = ["Action", "Adventure", "Casual", "Indie", "RPG", "Racing", "Simulation",
        "Sports", "Strategy", "Massively Multiplayer", "Free To Play"]
REPORT = ["n_words", "avg_word_len", "avg_sent_len", "fk_grade", "uncommon_ratio",
          "oov_ratio", "mattr", "caps_ratio", "voted_up"]
SCORE = ["avg_word_len", "uncommon_ratio", "fk_grade", "mattr"]   # composite = mean of their z / d
TESTS = SCORE + ["oov_ratio", "avg_sent_len"]

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def clean_genres(s):
    if not isinstance(s, str):
        return ["Unknown"]
    out = [x.strip() for x in s.split(",") if x.strip() and x.strip() not in DROP]
    return out or ["Unknown"]


def single_genre(s):
    if not isinstance(s, str):
        return None
    g = [x.strip() for x in s.split(",") if x.strip() and x.strip() not in DROP]
    return g[0] if len(g) == 1 else None


games = pd.read_csv(f"{R}/full_game_stats.csv", index_col=0)
gen = pd.read_csv(f"{R}/full_genre_stats.csv", index_col=0)
info = pd.read_csv(f"{R}/full_game_info.csv", index_col=0)
sm = pd.read_parquet(f"{R}/full_sample.parquet")

# ---------- 1. overall checks ----------
tot = games.sum()
n_all = int(tot["n_reviews"])
print("reviews counted:", f"{n_all:,}", "| expected:", f"{EXPECTED_REVIEWS:,}",
      "->", "OK" if n_all == EXPECTED_REVIEWS else "MISMATCH")
if n_all != EXPECTED_REVIEWS:
    raise SystemExit("Review total does not match Luke's count. Stop and check the full run.")

long_n, scored = tot["stop_ratio__n"], tot["mattr__n"]
print(f"reviews with >= 25 words : {long_n:,.0f} ({long_n / n_all:.1%} of all)")
print(f"dropped as non-English   : {long_n - scored:,.0f} ({(long_n - scored) / long_n:.2%} of long reviews)")
print(f"scored                   : {scored:,.0f} ({scored / n_all:.1%} of all)")
print(f"FK computed              : {tot['fk_grade__n'] / scored:.1%} of scored reviews")

ov_mean, ov_sd = {}, {}
for m in REPORT:
    n = tot[m + "__n"]
    mean = tot[m + "__s"] / n
    ov_mean[m] = mean
    ov_sd[m] = np.sqrt(max(tot[m + "__ss"] / n - mean ** 2, 0.0))
print("\nOVERALL (each review counted once)")
print(pd.DataFrame({"mean": ov_mean, "sd": ov_sd}).round(4))

# ---------- 2. genre means and effect sizes (review level) ----------
tab = pd.DataFrame(index=gen.index)
tab["n_reviews"] = gen["n_reviews"]
tab["scored"] = gen["mattr__n"]
tab["scored_share"] = gen["mattr__n"] / gen["n_reviews"]
for m in REPORT:
    mean = gen[m + "__s"] / gen[m + "__n"]
    tab[m] = mean
    tab[m + "_d"] = (mean - ov_mean[m]) / ov_sd[m]
tab["composite_d"] = tab[[m + "_d" for m in SCORE]].mean(axis=1)
tab.to_csv(f"{OUT}/genre_review_level.csv")

ok = tab[tab["scored"] >= MIN_SCORED]
main = ok[ok.index.isin(MAIN)].sort_values("composite_d", ascending=False)
print("\nMAIN GENRES: effect size d vs overall (higher = more complex writing), sorted by composite")
print(main[["n_reviews", "scored", "scored_share"] + [m + "_d" for m in SCORE] + ["composite_d"]].round(3).to_string())
print("\nMAIN GENRES: raw means")
print(main[SCORE + ["oov_ratio", "avg_sent_len", "n_words", "voted_up"]].round(4).to_string())
other = ok[~ok.index.isin(MAIN) & (ok.index != "Unknown")].sort_values("composite_d", ascending=False)
print("\nOTHER CATEGORIES (software, content flags; not ranked with games)")
print(other[["n_reviews", "scored", "scored_share", "composite_d"]].round(3).to_string())

# ---------- 3. significance tests on the sample (single-genre games) ----------
sm["single"] = sm["genres"].map(single_genre)
sub = sm.dropna(subset=["single"])
rows, med = [], {}
for m in TESTS:
    groups = {k: v[m].dropna().to_numpy() for k, v in sub.groupby("single")}
    groups = {k: v for k, v in groups.items() if len(v) >= MIN_GROUP}
    H, p = stats.kruskal(*groups.values())
    N = sum(len(v) for v in groups.values())
    rows.append({"metric": m, "groups": len(groups), "reviews": N, "H": H, "p": p,
                 "epsilon_sq": H / (N - 1)})
    med[m] = {k: float(np.median(v)) for k, v in groups.items()}
kw = pd.DataFrame(rows)
kw.to_csv(f"{OUT}/kruskal_wallis.csv", index=False)
medians = pd.DataFrame(med)
medians["n_scored_in_sample"] = sub.groupby("single")["mattr"].apply(lambda s: s.notna().sum())
medians = medians.dropna(subset=SCORE, how="all").sort_values("mattr", ascending=False)
medians.to_csv(f"{OUT}/single_genre_medians.csv")
print(f"\nKRUSKAL-WALLIS on a {len(sm):,}-review sample, single-genre games only")
kw_print = kw.copy()
kw_print["p"] = kw_print["p"].map("{:.2e}".format)
kw_print["H"] = kw_print["H"].round(1)
kw_print["epsilon_sq"] = kw_print["epsilon_sq"].round(4)
print(kw_print.to_string(index=False))
print("\nMEDIANS by single genre (sample)")
print(medians.round(4).to_string())

# ---------- 4. game-level check (each game counts once) ----------
g = games.join(info, how="left")
g = g[g["mattr__n"] >= MIN_GAME_SCORED].copy()
for m in SCORE:
    g[m] = g[m + "__s"] / g[m + "__n"]
g = g.dropna(subset=SCORE)
print(f"\nGAME LEVEL: {len(g):,} games with >= {MIN_GAME_SCORED} scored reviews")
for m in SCORE:
    g[m + "_z"] = (g[m] - g[m].mean()) / g[m].std()
g["composite_z"] = g[[m + "_z" for m in SCORE]].mean(axis=1)
g["genre_list"] = g["genres"].map(clean_genres)
ge = g.explode("genre_list").rename(columns={"genre_list": "genre"})
gg = ge.groupby("genre").agg(n_games=("composite_z", "size"),
                             composite_z=("composite_z", "mean"),
                             **{m: (m, "mean") for m in SCORE})
gg.to_csv(f"{OUT}/genre_game_level.csv")

common = [x for x in main.index if x in gg.index and gg.loc[x, "n_games"] >= MIN_GENRE_GAMES]
cmp = pd.DataFrame({"review_composite_d": tab.loc[common, "composite_d"],
                    "game_composite_z": gg.loc[common, "composite_z"],
                    "n_games": gg.loc[common, "n_games"]})
cmp["rank_review"] = cmp["review_composite_d"].rank(ascending=False)
cmp["rank_game"] = cmp["game_composite_z"].rank(ascending=False)
cmp = cmp.sort_values("rank_review")
cmp.to_csv(f"{OUT}/review_vs_game_ranking.csv")
print("\nREVIEW-LEVEL vs GAME-LEVEL RANKING (main genres)")
print(cmp.round(3).to_string())
if len(cmp) >= 4:
    rho, p = stats.spearmanr(cmp["review_composite_d"], cmp["game_composite_z"])
    print(f"Spearman rho (composite): {rho:.3f}  p = {p:.3g}  over {len(cmp)} genres")
    for m in SCORE:
        r, pp = stats.spearmanr(tab.loc[common, m], gg.loc[common, m])
        print(f"  {m:15s} rho = {r:.3f}")

top = g[g["mattr__n"] >= MIN_GAME_TOP].copy()
top["game"] = top["game_name"].fillna(top.index.to_series().astype(str))
top = top.rename(columns={"mattr__n": "scored_reviews"})
cols = ["game", "genres", "scored_reviews", "composite_z"] + SCORE
print(f"\nTOP 10 GAMES by composite (>= {MIN_GAME_TOP} scored reviews; {len(top):,} games qualify)")
print(top.nlargest(10, "composite_z")[cols].round(3).to_string())
print("\nBOTTOM 10 GAMES")
print(top.nsmallest(10, "composite_z")[cols].round(3).to_string())
top.sort_values("composite_z", ascending=False)[cols].to_csv(f"{OUT}/game_ranking.csv")
print(f"\nFiles written to {OUT}/")
