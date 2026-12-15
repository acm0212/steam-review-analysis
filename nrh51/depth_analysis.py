import polars as pl
import spacy
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# 100k samples
ASPECTS = {
    "asp_gameplay": r"\b(gameplay|mechanics|combat|controls|balance|difficulty|levels|progression|grind|multiplayer|matchmaking|endgame|builds)\b",
    "asp_tech": r"\b(bug|bugs|crash|crashes|fps|lag|stutter|optimization|server|servers|ping|glitch|performance|patch|update)\b",
    "asp_story": r"\b(story|plot|narrative|character|characters|dialogue|writing|ending|lore|world|quest|quests|campaign)\b",
    "asp_av": r"\b(graphics|visuals|art|animation|soundtrack|music|audio|sound|atmosphere)\b",
    "asp_value": r"\b(price|money|worth|refund|sale|dlc|microtransactions|monetization|content|hours)\b",
}
DISCOURSE = r"\b(however|although|though|despite|whereas|nevertheless|furthermore|moreover|therefore|because|since|overall|unfortunately|admittedly)\b"

sampled = (
    pl.scan_parquet("reviews_clean.parquet")
    .with_columns([
        (pl.col("author_playtime_at_review") / 60.0).alias("playtime_hours"),
        (pl.col("author_playtime_at_review") / pl.col("game_median_playtime_minutes")).alias("relative_playtime"),
        pl.col("review").str.to_lowercase().alias("text_lower"),
    ])
    .with_columns([
        pl.col("text_lower").str.extract_all(r"[a-z']+").alias("words"),
        *[pl.col("text_lower").str.count_matches(pat).alias(k) for k, pat in ASPECTS.items()],
        pl.col("text_lower").str.count_matches(DISCOURSE).alias("discourse_count"),
        pl.when(pl.col("playtime_hours") < 1).then(pl.lit("1. <1 hr"))
          .when(pl.col("playtime_hours") < 5).then(pl.lit("2. 1–5 hrs"))
          .when(pl.col("playtime_hours") < 20).then(pl.lit("3. 5–20 hrs"))
          .when(pl.col("playtime_hours") < 100).then(pl.lit("4. 20–100 hrs"))
          .otherwise(pl.lit("5. 100+ hrs"))
          .alias("playtime_bucket"),
    ])
    .with_columns([
        pl.col("words").list.len().alias("word_count"),
        (pl.col("words").list.n_unique() / pl.col("words").list.len().sqrt()).alias("rttr"),
        (
            (pl.col("asp_gameplay") > 0).cast(pl.Int8)
            + (pl.col("asp_tech") > 0).cast(pl.Int8)
            + (pl.col("asp_story") > 0).cast(pl.Int8)
            + (pl.col("asp_av") > 0).cast(pl.Int8)
            + (pl.col("asp_value") > 0).cast(pl.Int8)
        ).alias("aspect_breadth"),
    ])
    .filter((pl.col("word_count") >= 5) & (pl.col("review").str.len_chars() <= 2000))
    .select([
        "playtime_bucket", "playtime_hours", "relative_playtime", "voted_up",
        "votes_up", "word_count", "rttr", "aspect_breadth", "discourse_count", "review"
    ])
    .collect()
    .group_by(["playtime_bucket", "voted_up"])
    .map_groups(lambda g: g.sample(n=min(10_000, len(g)), seed=42))
)

texts = sampled["review"].to_list()


## pull roberta and put on gpu node
model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, torch_dtype=torch.float16
).to("cuda").eval()

nuance_scores = []
with torch.inference_mode():
    for i in range(0, len(texts), 256):
        enc = tokenizer(
            texts[i : i + 256], padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to("cuda")
        probs = F.softmax(model(**enc).logits, dim=-1).cpu()

        nuance = (torch.minimum(probs[:, 0], probs[:, 2]) * 2.0).tolist()
        nuance_scores.extend(nuance)

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
substance_ratios = []
for doc in nlp.pipe(texts, batch_size=2000, n_process=12):
    alpha = [t for t in doc if t.is_alpha]
    n = max(len(alpha), 1)
    substantive = sum(1 for t in alpha if t.pos_ in ("NOUN", "PROPN", "ADJ"))
    substance_ratios.append(substantive / n)

df = sampled.drop("review").with_columns([
    pl.Series("evaluative_nuance", nuance_scores),
    pl.Series("noun_adj_density", substance_ratios),
])

depth_cols = ["word_count", "rttr", "aspect_breadth", "discourse_count", "noun_adj_density", "evaluative_nuance", "votes_up"]
pdf = df.to_pandas()

# sanity check
for val, name in [(1.0, "Enjoyed (voted_up = 1)"), (0.0, "Did Not Enjoy (voted_up = 0)")]:
    sub = pdf[pdf["voted_up"] == val]
    corrs = sub[["relative_playtime"] + depth_cols].corr(method="spearman")["relative_playtime"].drop("relative_playtime")
    print(name)
    print(corrs.round(4))


# for later
df.write_parquet("depth_enriched_sample.parquet")
