
#!/usr/bin/env python3

import os
import re
import sys
import time
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import pandas as pd


# ============================================================
# REGULAR EXPRESSIONS
# ============================================================

# Matches English words, including contractions and apostrophes.
WORD_PATTERN = re.compile(
    r"[^\W\d_]+(?:['\u2019][^\W\d_]+)*",
    re.UNICODE
)

# Separates sentences at punctuation followed by whitespace.
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")

CONTRACTION_PATTERN = re.compile(
    r"\b\w+(?:n't|'re|'ve|'ll|'d|'m|'s)\b",
    re.IGNORECASE
)

FIRST_PERSON = {
    "i", "me", "my", "mine",
    "we", "us", "our", "ours",
    "myself", "ourselves"
}

SECOND_PERSON = {
    "you", "your", "yours",
    "yourself", "yourselves"
}


# ============================================================
# REVIEW ANALYSIS
# ============================================================

def analyze_review(review):

    if not isinstance(review, str):
        review = ""

    review = review.strip()

    # Extract words.
    words = WORD_PATTERN.findall(review)

    word_count = len(words)

    # Handle empty reviews.
    if word_count == 0:
        return {
            "character_count": len(review),
            "word_count": 0,
            "sentence_count": 0,
            "avg_sentence_length": 0.0,
            "avg_word_length": 0.0,
            "unique_word_count": 0,
            "lexical_diversity": 0.0,
            "paragraph_count": 0,
            "question_count": 0,
            "exclamation_count": 0,
            "first_person_count": 0,
            "second_person_count": 0,
            "contraction_count": 0,
            "short_review": 1,
            "long_review": 0
        }

    # Normalize words for vocabulary calculations.
    normalized_words = [word.casefold() for word in words]

    unique_word_count = len(set(normalized_words))

    # Sentence count.
    sentences = [
        sentence.strip()
        for sentence in SENTENCE_PATTERN.split(review)
        if sentence.strip()
    ]

    # A review without terminal punctuation still has a sentence.
    sentence_count = max(1, len(sentences))

    # Average sentence length.
    avg_sentence_length = word_count / sentence_count

    # Average word length.
    avg_word_length = sum(
        len(word) for word in words
    ) / word_count

    # Lexical diversity.
    lexical_diversity = unique_word_count / word_count

    # Paragraph count.
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", review)
        if paragraph.strip()
    ]

    paragraph_count = len(paragraphs)

    # Pronouns.
    first_person_count = sum(
        word in FIRST_PERSON
        for word in normalized_words
    )

    second_person_count = sum(
        word in SECOND_PERSON
        for word in normalized_words
    )

    # Contractions.
    contraction_count = len(
        CONTRACTION_PATTERN.findall(review)
    )

    # Punctuation.
    question_count = review.count("?")
    exclamation_count = review.count("!")

    return {
        "character_count": len(review),
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_sentence_length": round(avg_sentence_length, 4),
        "avg_word_length": round(avg_word_length, 4),
        "unique_word_count": unique_word_count,
        "lexical_diversity": round(lexical_diversity, 6),
        "paragraph_count": paragraph_count,
        "question_count": question_count,
        "exclamation_count": exclamation_count,
        "first_person_count": first_person_count,
        "second_person_count": second_person_count,
        "contraction_count": contraction_count,
        "short_review": int(word_count < 10),
        "long_review": int(word_count > 100)
    }


# ============================================================
# MAIN PROCESSING FUNCTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Calculate basic linguistic metrics "
                    "for English Steam reviews."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input Steam reviews CSV."
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output review-level linguistic CSV."
    )

    parser.add_argument(
        "--chunksize",
        type=int,
        default=50000,
        help="Number of CSV rows processed per chunk."
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of CPU worker processes. "
             "Defaults to SLURM_CPUS_PER_TASK."
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing output file."
    )

    args = parser.parse_args()

    input_file = Path(args.input)
    output_file = Path(args.output)

    workers = args.workers or int(
        os.environ.get("SLURM_CPUS_PER_TASK", "4")
    )

    if workers < 1:
        parser.error("--workers must be at least 1")

    if args.chunksize < 1:
        parser.error("--chunksize must be at least 1")

    # --------------------------------------------------------
    # Validate paths.
    # --------------------------------------------------------

    if not input_file.exists():
        print(f"ERROR: Input file not found: {input_file}")
        sys.exit(1)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if output_file.exists():

        if args.overwrite:
            output_file.unlink()

        else:
            print(
                "ERROR: Output file already exists.\n"
                "Use --overwrite to replace it."
            )
            sys.exit(1)

    # --------------------------------------------------------
    # Identify available columns.
    # --------------------------------------------------------

    print("=" * 65)
    print("STEAM REVIEW LINGUISTIC ANALYSIS")
    print("=" * 65)

    print(f"Input:      {input_file}")
    print(f"Output:     {output_file}")
    print(f"Workers:    {workers}")
    print(f"Chunk size: {args.chunksize:,}")

    header = pd.read_csv(
        input_file,
        nrows=0,
        encoding="utf-8-sig"
    )

    original_columns = list(header.columns)

    # Normalize whitespace in column names.
    column_lookup = {
        str(column).strip(): column
        for column in original_columns
    }

    required_columns = [
        "appid",
        "language",
        "review",
        "female_player_percentage"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in column_lookup
    ]

    if missing_columns:
        print(
            "ERROR: Missing required columns:",
            missing_columns
        )
        sys.exit(1)

    # Keep only the columns needed for this analysis.
    optional_columns = [
        "recommendationid",
        "game",
        "game_name",
        "voted_up"
    ]

    selected_columns = required_columns + [
        column
        for column in optional_columns
        if column in column_lookup
    ]

    original_selected_columns = [
        column_lookup[column]
        for column in selected_columns
    ]

    print("\nSelected columns:")
    for column in selected_columns:
        print(f"  {column}")

    # --------------------------------------------------------
    # Initialize counters.
    # --------------------------------------------------------

    total_rows = 0
    english_rows = 0
    processed_rows = 0
    chunk_number = 0

    start_time = time.time()

    # --------------------------------------------------------
    # Initialize CPU worker pool.
    # --------------------------------------------------------

    executor = None

    if workers > 1:
        executor = ProcessPoolExecutor(
            max_workers=workers
        )

    # --------------------------------------------------------
    # Process CSV in chunks.
    # --------------------------------------------------------

    try:

        reader = pd.read_csv(
            input_file,
            usecols=original_selected_columns,
            chunksize=args.chunksize,
            encoding="utf-8-sig",
            encoding_errors="replace",
            low_memory=False
        )

        for chunk in reader:

            chunk_number += 1

            # Normalize column names.
            chunk.columns = [
                str(column).strip()
                for column in chunk.columns
            ]

            total_rows += len(chunk)

            # ------------------------------------------------
            # Filter English reviews.
            # ------------------------------------------------

            language = (
                chunk["language"]
                .astype("string")
                .str.strip()
                .str.casefold()
            )

            english_mask = language.isin({
                "english",
                "en"
            })

            chunk = chunk.loc[english_mask].copy()

            # Remove missing and empty reviews.
            chunk = chunk.loc[
                chunk["review"].notna()
            ].copy()

            chunk["review"] = (
                chunk["review"].astype(str)
            )

            chunk = chunk.loc[
                chunk["review"].str.strip().ne("")
            ].copy()

            english_rows += len(chunk)

            if chunk.empty:

                print(
                    f"Chunk {chunk_number}: "
                    f"No English reviews."
                )

                continue

            # ------------------------------------------------
            # Analyze reviews in parallel.
            # ------------------------------------------------

            reviews = chunk["review"].tolist()

            if executor is not None:

                metrics = list(
                    executor.map(
                        analyze_review,
                        reviews,
                        chunksize=500
                    )
                )

            else:

                metrics = [
                    analyze_review(review)
                    for review in reviews
                ]

            metrics_df = pd.DataFrame(metrics)

            metrics_df.index = chunk.index

            # ------------------------------------------------
            # Combine original information and metrics.
            # ------------------------------------------------

            result = pd.concat(
                [
                    chunk[selected_columns],
                    metrics_df
                ],
                axis=1
            )

            # Ensure female percentage is numeric.
            result["female_player_percentage"] = (
                pd.to_numeric(
                    result["female_player_percentage"],
                    errors="coerce"
                )
            )

            # ------------------------------------------------
            # Write results immediately.
            # ------------------------------------------------

            result.to_csv(
                output_file,
                mode="a",
                index=False,
                header=not output_file.exists()
                or output_file.stat().st_size == 0
            )

            processed_rows += len(result)

            elapsed = time.time() - start_time

            rate = (
                processed_rows / elapsed
                if elapsed > 0 else 0
            )

            print(
                f"Chunk {chunk_number:>5} | "
                f"Input rows: {total_rows:>12,} | "
                f"English processed: {processed_rows:>12,} | "
                f"Speed: {rate:>10,.1f} reviews/sec | "
                f"Elapsed: {elapsed / 60:.1f} min",
                flush=True
            )

    finally:

        if executor is not None:
            executor.shutdown(wait=True)

    # --------------------------------------------------------
    # Final report.
    # --------------------------------------------------------

    elapsed = time.time() - start_time

    print("\n" + "=" * 65)
    print("PROCESSING COMPLETE")
    print("=" * 65)

    print(f"Total input rows:       {total_rows:,}")
    print(f"English reviews found:  {english_rows:,}")
    print(f"Reviews processed:      {processed_rows:,}")

    if total_rows > 0:
        print(
            f"English percentage:    "
            f"{english_rows / total_rows * 100:.2f}%"
        )

    print(f"Processing time:        {elapsed / 60:.2f} minutes")

    if elapsed > 0:
        print(
            f"Average speed:          "
            f"{processed_rows / elapsed:,.1f} reviews/sec"
        )

    print(f"Output file:            {output_file}")

    print("=" * 65)


if __name__ == "__main__":
    main()
