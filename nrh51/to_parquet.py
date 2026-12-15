import polars as pl


## polars implementation to output only relevant columns
keep_cols = [
    "recommendationid",
    "appid",
    "game_name",
    "genres",
    "author_playtime_at_review",
    "author_playtime_forever",
    "game_average_playtime_minutes",
    "game_median_playtime_minutes",
    "game_metadata_found",
    "voted_up",
    "votes_up",
    "weighted_vote_score",
    "review",
]

(
    pl.scan_csv(
        "./data/steam_reviews_merged_english.csv",
        ignore_errors=True,  # malformed quotes 
    )
    .select(keep_cols)
    .filter(
        pl.col("review").is_not_null()
        & (pl.col("game_metadata_found") == True)
        & (pl.col("author_playtime_at_review") > 0)
        & (pl.col("game_median_playtime_minutes") > 0)
    )
    .sink_parquet("reviews_clean.parquet")
)
