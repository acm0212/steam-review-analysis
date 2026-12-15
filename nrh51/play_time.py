import polars as pl
import pandas as pd

df = pl.scan_parquet("reviews_clean.parquet")

features = df.with_columns([
    (pl.col("author_playtime_at_review") / 60.0).alias("playtime_hours"),
    pl.col("author_playtime_at_review").log1p().alias("log_playtime"),
    (pl.col("author_playtime_at_review") / pl.col("game_median_playtime_minutes")).alias("relative_playtime"),

    pl.col("review")
      .str.to_lowercase()
      .str.extract_all(r"[a-z']+")
      .alias("words")
]).with_columns([
    pl.col("words").list.len().alias("word_count"),
    pl.col("review").str.len_chars().alias("char_count"),

    (
        pl.col("words").list.n_unique() / pl.col("words").list.len().sqrt()
    ).alias("rttr"),

    (pl.col("review").str.len_chars() / (pl.col("words").list.len() + 1)).alias("avg_word_len"),
    (pl.col("review").str.count_matches(r"[.!?]+") + 1).alias("sentence_count"),
]).with_columns([
    (pl.col("word_count") / pl.col("sentence_count")).alias("words_per_sentence")
]).drop("words")

clean_features = features.filter(pl.col("word_count") >= 3)

stats_df = clean_features.drop("review").collect()
print(stats_df.head())

pdf = stats_df.to_pandas()

metric_cols = [
    "playtime_hours",
    "log_playtime",
    "relative_playtime",
    "word_count",
    "rttr",
    "words_per_sentence",
    "votes_up",
    "voted_up"
]

corr_all = pdf[metric_cols].corr(method="spearman")

corr_positive = pdf[pdf["voted_up"] == 1.0][metric_cols].corr(method="spearman")
corr_negative = pdf[pdf["voted_up"] == 0.0][metric_cols].corr(method="spearman")


print("positive")
print(corr_positive["relative_playtime"])

print("negative")
print(corr_negative["relative_playtime"])
