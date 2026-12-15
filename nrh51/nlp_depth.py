import polars as pl


## expected aspects per game 
ASPECTS = {
    "aspect_gameplay": r"\b(gameplay|mechanics|combat|controls|balance|balancing|difficulty|level|levels|progression|grind|grinding|ai|multiplayer|matchmaking|endgame|meta|build|builds|crafting)\b",
    "aspect_tech": r"\b(bug|bugs|crash|crashes|crashing|fps|lag|stutter|stuttering|optimization|optimized|server|servers|ping|glitch|glitches|performance|patch|update|connection|disconnect)\b",
    "aspect_story": r"\b(story|plot|narrative|character|characters|dialogue|writing|ending|lore|world|worldbuilding|quest|quests|campaign|voice acting)\b",
    "aspect_av": r"\b(graphics|visuals|art|artstyle|animation|animations|soundtrack|music|audio|sound|atmosphere|aesthetic)\b",
    "aspect_value": r"\b(price|money|worth|refund|sale|dlc|microtransactions|p2w|pay to win|monetization|content|hours)\b",
}

DISCOURSE_MARKERS = r"\b(however|although|though|despite|whereas|nevertheless|furthermore|moreover|therefore|consequently|because|since|overall|specifically|unfortunately|admittedly)\b"

q = (
    pl.scan_parquet("reviews_clean.parquet")
    .with_columns([
        (pl.col("author_playtime_at_review") / 60.0).alias("playtime_hours"),
        (pl.col("author_playtime_at_review") / pl.col("game_median_playtime_minutes")).alias("relative_playtime"),
        pl.col("review").str.to_lowercase().alias("text_lower"),
    ])
    .with_columns([
        pl.col("text_lower").str.extract_all(r"[a-z']+").list.len().alias("word_count"),
        # hits per game aspect
        *[pl.col("text_lower").str.count_matches(pat).alias(name) for name, pat in ASPECTS.items()],
        # contrastive connectors
        pl.col("text_lower").str.count_matches(DISCOURSE_MARKERS).alias("discourse_count"),
    ])
    .filter(pl.col("word_count") >= 5)
    .with_columns([
        #  how many of the 5 game dimensions  the reviewer covered
        (
            (pl.col("aspect_gameplay") > 0).cast(pl.Int8)
            + (pl.col("aspect_tech") > 0).cast(pl.Int8)
            + (pl.col("aspect_story") > 0).cast(pl.Int8)
            + (pl.col("aspect_av") > 0).cast(pl.Int8)
            + (pl.col("aspect_value") > 0).cast(pl.Int8)
        ).alias("aspect_breadth"),

        # density per row
        ((pl.col("discourse_count") / pl.col("word_count")) * 100).alias("discourse_per_100w"),
        pl.when(pl.col("playtime_hours") < 1).then(pl.lit("1. <1 hr"))
          .when(pl.col("playtime_hours") < 5).then(pl.lit("2. 1–5 hrs"))
          .when(pl.col("playtime_hours") < 20).then(pl.lit("3. 5–20 hrs"))
          .when(pl.col("playtime_hours") < 100).then(pl.lit("4. 20–100 hrs"))
          .otherwise(pl.lit("5. 100+ hrs"))
          .alias("playtime_bucket"),
    ])
    .drop(["review", "text_lower"])
)

df = q.collect()

aspect_summary = (
    df.group_by(["playtime_bucket", "voted_up"])
    .agg([
        pl.col("aspect_breadth").mean().alias("mean_aspects_covered"),
        pl.col("discourse_per_100w").mean().alias("discourse_rate"),
        (pl.col("aspect_tech") > 0).mean().alias("pct_mentions_tech"),
        (pl.col("aspect_gameplay") > 0).mean().alias("pct_mentions_gameplay"),
        (pl.col("aspect_story") > 0).mean().alias("pct_mentions_story"),
        (pl.col("aspect_value") > 0).mean().alias("pct_mentions_value"),
    ])
    .sort(["playtime_bucket", "voted_up"])
)
print(aspect_summary)

for sent, label in [(1.0, "Recommended"), (0.0, "Not Recommended")]:
    sub = df.filter(pl.col("voted_up") == sent)
    rho_asp = sub.select(pl.corr("relative_playtime", "aspect_breadth", method="spearman")).item()
    rho_disc = sub.select(pl.corr("relative_playtime", "discourse_count", method="spearman")).item()
    print(f"{label}: Aspect Breadth rho = {rho_asp:.4f} | Discourse Connectors rho = {rho_disc:.4f}")
