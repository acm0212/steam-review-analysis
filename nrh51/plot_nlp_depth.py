import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns

sns.set_theme(style="whitegrid", context="talk")
df = pl.read_parquet("depth_enriched_sample.parquet")

summary = (
    df.group_by(["playtime_bucket", "voted_up"])
    .agg([
        pl.col("word_count").median().alias("Median Words"),
        pl.col("rttr").mean().round(2).alias("Mean RTTR"),
        pl.col("aspect_breadth").mean().round(2).alias("Aspect Breadth"),
        pl.col("discourse_count").mean().round(2).alias("Discourse Markers"),
        pl.col("noun_adj_density").mean().round(3).alias("Noun/Adj Density"),
        pl.col("evaluative_nuance").mean().round(3).alias("Evaluative Nuance"),
    ])
    .sort(["playtime_bucket", "voted_up"])
)

pdf_tbl = summary.to_pandas()
pdf_tbl["Sentiment"] = pdf_tbl["voted_up"].map({1.0: "Recommended", 0.0: "Not Recommended"})
cols = ["playtime_bucket", "Sentiment", "Median Words", "Mean RTTR", "Aspect Breadth", "Discourse Markers", "Noun/Adj Density", "Evaluative Nuance"]
with open("table4_nlp_depth.md", "w") as f:
    f.write(pdf_tbl[cols].to_markdown(index=False))

bucket_order = ["1. <1 hr", "2. 1–5 hrs", "3. 5–20 hrs", "4. 20–100 hrs", "5. 100+ hrs"]
palette = {"Recommended": "#2b8cbe", "Not Recommended": "#e34a33"}

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

metrics = [
    ("Aspect Breadth", "Game Aspects Covered (0–5)"),
    ("Discourse Markers", "Analytical Connectors / Review"),
    ("Evaluative Nuance", "Mixed-Sentiment Nuance Score"),
]

for ax, (col, ylabel) in zip(axes, metrics):
    sns.lineplot(
        data=pdf_tbl,
        x="playtime_bucket",
        y=col,
        hue="Sentiment",
        style="Sentiment",
        markers=True,
        dashes=False,
        linewidth=2.8,
        markersize=9,
        palette=palette,
        ax=ax,
    )
    ax.set_title(col, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="")

plt.suptitle("Multi-Dimensional NLP Depth Across Playtime Tiers & Enjoyment (N = 100,000 Stratified)", fontsize=16, fontweight="bold", y=1.03)
plt.tight_layout()
plt.savefig("fig4_nlp_depth_profile.png", dpi=300, bbox_inches="tight")
print("Saved fig4_nlp_depth_profile.png and table4_nlp_depth.md")
