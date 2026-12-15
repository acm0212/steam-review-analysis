from pathlib import Path
import pandas as pd
import polars as pl

OUT_DIR = Path("tables")
OUT_DIR.mkdir(exist_ok=True)

## tabler script, turns dataframes into tables

def save_table(df: pd.DataFrame, name: str, title: str):
    """Exports a pandas DataFrame to .md, .tex, and .txt files."""
    md_str = df.to_markdown(index=False)
    tex_str = df.to_latex(index=False, escape=True)

    (OUT_DIR / f"{name}.md").write_text(f"### {title}\n\n{md_str}\n")
    (OUT_DIR / f"{name}.tex").write_text(tex_str)
    (OUT_DIR / f"{name}.txt").write_text(f"{title}\n{'=' * len(title)}\n{df.to_string(index=False)}\n")
    print(f"Saved {OUT_DIR}/{name}.{{md,tex,txt}}")


non_game_tags = [
    "Utilities",
    "Animation & Modeling",
    "Design & Illustration",
    "Video Production",
    "Audio Production",
]

df_full = (
    pl.scan_parquet("reviews_clean.parquet")
    .filter(~pl.col("genres").str.contains("|".join(non_game_tags)))
    .with_columns([
        (pl.col("author_playtime_at_review") / 60.0).alias("playtime_hours"),
        (pl.col("author_playtime_at_review") / pl.col("game_median_playtime_minutes")).alias("rel_pt"),
        pl.col("review").str.to_lowercase().str.extract_all(r"[a-z']+").alias("words"),
    ])
    .with_columns([
        pl.col("words").list.len().alias("word_count"),
        (pl.col("words").list.n_unique() / pl.col("words").list.len().sqrt()).alias("rttr"),
        (pl.col("review").str.count_matches(r"[.!?]+") + 1).alias("sentence_count"),
    ])
    .with_columns([
        (pl.col("word_count") / pl.col("sentence_count")).alias("words_per_sentence"),
        pl.when(pl.col("playtime_hours") < 1).then(pl.lit("1. <1 hr (Refund)"))
          .when(pl.col("playtime_hours") < 5).then(pl.lit("2. 1-5 hrs"))
          .when(pl.col("playtime_hours") < 20).then(pl.lit("3. 5-20 hrs"))
          .when(pl.col("playtime_hours") < 100).then(pl.lit("4. 20-100 hrs"))
          .otherwise(pl.lit("5. 100+ hrs"))
          .alias("playtime_bucket"),
    ])
    .filter(pl.col("word_count") >= 3)
    .drop(["review", "words"])
    .collect()
)

# Playtime Buckets by Sentiment
t1 = (
    df_full.group_by(["playtime_bucket", "voted_up"])
    .agg([
        pl.len().alias("Reviews"),
        pl.col("word_count").median().alias("Median Words"),
        pl.col("word_count").mean().round(1).alias("Mean Words"),
        pl.col("rttr").mean().round(2).alias("Mean RTTR"),
    ])
    .sort(["playtime_bucket", "voted_up"])
    .to_pandas()
)
t1["Sentiment"] = t1["voted_up"].map({1.0: "Recommended", 0.0: "Not Recommended"})
t1 = t1[["playtime_bucket", "Sentiment", "Reviews", "Median Words", "Mean Words", "Mean RTTR"]]
t1 = t1.rename(columns={"playtime_bucket": "Playtime Tier"})
save_table(t1, "table1_playtime_buckets", "Table 1: Review Depth Across Playtime Tiers & Sentiment")

# Spearman Correlations 
corr_rows = []
for label, sub in [
    ("Recommended (voted_up = 1)", df_full.filter(pl.col("voted_up") == 1.0)),
    ("Not Recommended (voted_up = 0)", df_full.filter(pl.col("voted_up") == 0.0)),
    ("Helpful Reviews (votes_up >= 5)", df_full.filter(pl.col("votes_up") >= 5)),
]:
    res = sub.select([
        pl.corr("rel_pt", "word_count", method="spearman").round(4).alias("Rho (Word Count)"),
        pl.corr("rel_pt", "rttr", method="spearman").round(4).alias("Rho (RTTR)"),
        pl.corr("rel_pt", "words_per_sentence", method="spearman").round(4).alias("Rho (Words/Sentence)"),
        pl.corr("rel_pt", "votes_up", method="spearman").round(4).alias("Rho (Helpful Votes)"),
    ]).to_dicts()[0]
    corr_rows.append({"Subset": label, "N": len(sub), **res})

save_table(pd.DataFrame(corr_rows), "table2_spearman_summary", "Table 2: Full-Corpus Spearman Correlations with Relative Playtime")

#Genres
t3 = (
    df_full.with_columns(pl.col("genres").str.split(","))
    .explode("genres")
    .with_columns(pl.col("genres").str.strip_chars())
    .group_by("genres")
    .agg([
        pl.len().alias("Reviews"),
        (pl.col("voted_up").mean() * 100).round(1).alias("Approval (%)"),
        pl.col("word_count").median().alias("Median Words"),
        pl.col("rttr").mean().round(2).alias("Mean RTTR"),
        pl.corr("rel_pt", "word_count", method="spearman").round(3).alias("Rho (Words)"),
        pl.corr("rel_pt", "rttr", method="spearman").round(3).alias("Rho (RTTR)"),
    ])
    .filter(pl.col("Reviews") >= 100_000)
    .sort("Rho (Words)", descending=True)
    .to_pandas()
    .rename(columns={"genres": "Genre"})
)
save_table(t3, "table3_genres", "Table 3: Playtime-to-Depth Correlations by Steam Genre")

# nlp 
df_nlp = pl.read_parquet("depth_enriched_sample.parquet")

t4 = (
    df_nlp.group_by(["playtime_bucket", "voted_up"])
    .agg([
        pl.col("word_count").median().alias("Median Words"),
        pl.col("rttr").mean().round(2).alias("Mean RTTR"),
        pl.col("aspect_breadth").mean().round(2).alias("Aspect Breadth"),
        pl.col("discourse_count").mean().round(2).alias("Discourse Markers"),
        pl.col("noun_adj_density").mean().round(3).alias("Noun/Adj Ratio"),
        pl.col("evaluative_nuance").mean().round(3).alias("Evaluative Nuance"),
    ])
    .sort(["playtime_bucket", "voted_up"])
    .to_pandas()
)

t4["Sentiment"] = t4["voted_up"].map({1.0: "Recommended", 0.0: "Not Recommended"})
t4 = t4[["playtime_bucket", "Sentiment", "Median Words", "Mean RTTR", "Aspect Breadth", "Discourse Markers", "Noun/Adj Ratio", "Evaluative Nuance"]]
t4 = t4.rename(columns={"playtime_bucket": "Playtime Tier"})
save_table(t4, "table4_nlp_tiers", "Table 4: Multi-Dimensional NLP Depth by Playtime Tier & Enjoyment")

nlp_cols = ["word_count", "rttr", "aspect_breadth", "discourse_count", "noun_adj_density", "evaluative_nuance", "votes_up"]
nlp_pdf = df_nlp.to_pandas()
t5_rows = []
for val, label in [(1.0, "Enjoyed (voted_up = 1)"), (0.0, "Did Not Enjoy (voted_up = 0)")]:
    sub = nlp_pdf[nlp_pdf["voted_up"] == val]
    c = sub[["relative_playtime"] + nlp_cols].corr(method="spearman")["relative_playtime"].drop("relative_playtime").round(4)
    t5_rows.append({"Enjoyment Group": label, **c.to_dict()})

save_table(pd.DataFrame(t5_rows), "table5_nlp_correlations", "Table 5: Spearman Correlations of NLP Depth Metrics with Relative Playtime")
