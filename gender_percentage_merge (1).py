
#!/usr/bin/env python3

import csv
import gzip
import os
import sys
import time
import traceback


# ============================================================
# FILE PATHS
# ============================================================

WORKING_DIR = (
    "/home/dhb57/csds438/full_english"
)

STEAM_FILE = os.path.join(
    WORKING_DIR,
    "steam_reviews_merged_english.csv.gz"
)

GAMES_FILE = os.path.join(
    WORKING_DIR,
    "games_list_with_unclassified_guesses.csv"
)

OUTPUT_FILE = os.path.join(
    WORKING_DIR,
    "Steam_Dataset_MERGED_With_Gender.csv.gz"
)

UNMATCHED_FILE = os.path.join(
    WORKING_DIR,
    "unmatched_appids.csv"
)


# ============================================================
# SETTINGS
# ============================================================

CHUNK_SIZE = 250_000
EXPECTED_STEAM_COLUMNS = 29
MIN_REQUIRED_FIELDS = 11

APPENDED_COLUMNS = [
    "assigned_genre",
    "genre_code",
    "secondary_genre",
    "secondary_genre_code",
    "female_player_percentage",
    "classification_basis",
    "classification_confidence",
]

csv.field_size_limit(2**31 - 1)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_appid(value):

    if value is None:
        return ""

    value = str(value).strip()

    if not value:
        return ""

    if value.endswith(".0") and value[:-2].isdigit():
        return value[:-2]

    return value


def get_temporary_output_path():

    return OUTPUT_FILE + ".tmp." + str(os.getpid())


def read_steam_header(reader):

    first = next(reader, None)

    if first is None:
        raise ValueError("Steam input file is empty.")

    first = [value.strip() for value in first]

    if "timestamp_updated" in first:
        header = first

    else:
        second = next(reader, None)

        if second is None:
            raise ValueError("Steam header is incomplete.")

        first = [value for value in first if value != ""]
        second = [value.strip() for value in second]

        header = first + second

    if len(header) != EXPECTED_STEAM_COLUMNS:
        raise ValueError(
            f"Expected {EXPECTED_STEAM_COLUMNS} Steam columns, "
            f"found {len(header)}."
        )

    if len(set(header)) != len(header):
        raise ValueError("Duplicate Steam header columns detected.")

    if "appid" not in header or "review" not in header:
        raise ValueError("Steam header is missing appid or review.")

    return header


# ============================================================
# RECONSTRUCT MALFORMED / SPLIT STEAM REVIEWS
# ============================================================

def repaired_steam_rows(reader, expected_columns):

    """
    Reconstruct Steam records whose review text contains
    unquoted physical line breaks.

    Examples:

    A normal record:
        29 fields

    A record with missing trailing metadata:
        11 fields

    A split review:
        11 fields
        1 field containing a review continuation
        1 field containing another continuation
        19 fields containing the final review fragment
        plus the remaining 18 metadata fields

    In the split-review case, the first field of the final
    fragment belongs to the review. The remaining fields
    belong to the metadata.

    Records are never silently discarded.
    """

    pending = None

    padded_records = 0
    reconstructed_records = 0
    continuation_fragments = 0

    for record_number, row in enumerate(reader, start=1):

        # ----------------------------------------------------
        # CASE 1: NO RECORD CURRENTLY BEING RECONSTRUCTED
        # ----------------------------------------------------

        if pending is None:

            if len(row) == expected_columns:
                yield row
                continue

            if MIN_REQUIRED_FIELDS <= len(row) < expected_columns:
                pending = row
                continue

            raise ValueError(
                f"Unexpected malformed Steam record {record_number}: "
                f"{len(row)} fields found without a pending record. "
                f"Expected {expected_columns} fields, or at least "
                f"{MIN_REQUIRED_FIELDS} fields for a potentially "
                "incomplete record."
            )

        # ----------------------------------------------------
        # CASE 2: A ONE-FIELD ROW IS A REVIEW CONTINUATION
        # ----------------------------------------------------

        if len(row) == 1:

            # Add a newline to preserve the original review text.
            pending[10] += "\n" + row[0]

            continuation_fragments += 1
            continue

        # ----------------------------------------------------
        # CASE 3: THE NEXT ROW COMPLETES THE PENDING RECORD
        # ----------------------------------------------------

        # The first field of this row is the remaining review text.
        # All remaining fields are metadata.
        #
        # Example:
        # pending = 11 fields
        # row = 19 fields
        # row[0] = review continuation
        # row[1:] = 18 metadata fields

        missing_fields = expected_columns - len(pending)

        if len(row) == missing_fields + 1:

            pending[10] += "\n" + row[0]
            pending.extend(row[1:])

            if len(pending) != expected_columns:
                raise ValueError(
                    "Internal reconstruction error at record "
                    f"{record_number}."
                )

            reconstructed_records += 1

            yield pending
            pending = None
            continue

        # ----------------------------------------------------
        # CASE 4: PREVIOUS RECORD WAS SIMPLY MISSING TRAILING
        # FIELDS, NOT SPLIT ACROSS MULTIPLE ROWS
        # ----------------------------------------------------

        # If another complete record starts, pad the previous
        # record with empty trailing fields and process the
        # current record separately.

        if len(row) == expected_columns:

            pending.extend(
                [""] * (expected_columns - len(pending))
            )

            padded_records += 1

            yield pending
            pending = None

            yield row
            continue

        # ----------------------------------------------------
        # CASE 5: ANOTHER INCOMPLETE RECORD
        # ----------------------------------------------------

        # Do not guess how to combine unexpected field counts.
        raise ValueError(
            f"Cannot safely reconstruct Steam record "
            f"{record_number}. "
            f"Pending record has {len(pending)} fields; "
            f"next record has {len(row)} fields. "
            "Stopping rather than risking shifted columns."
        )

    # --------------------------------------------------------
    # HANDLE FINAL PENDING RECORD AT END OF FILE
    # --------------------------------------------------------

    if pending is not None:

        pending.extend(
            [""] * (expected_columns - len(pending))
        )

        padded_records += 1

        yield pending

    # The counters are attached to the generator for reporting.
    repaired_steam_rows.padded_records = padded_records
    repaired_steam_rows.reconstructed_records = reconstructed_records
    repaired_steam_rows.continuation_fragments = continuation_fragments


# ============================================================
# LOAD GAME CLASSIFICATIONS
# ============================================================

def load_game_classifications():

    print("=" * 65)
    print("LOADING GAME CLASSIFICATIONS")
    print("=" * 65)

    classifications = {}

    required_columns = [
        "appid",
        "assigned_genre",
        "genre_code",
        "secondary_genre",
        "secondary_genre_code",
        "female_player_percentage",
        "classification_basis",
        "classification_confidence",
    ]

    with open(
        GAMES_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError(
                "Game classification CSV has no header."
            )

        missing = [
            column
            for column in required_columns
            if column not in reader.fieldnames
        ]

        if missing:
            raise ValueError(
                "Missing classification columns: "
                + ", ".join(missing)
            )

        for row in reader:

            appid = normalize_appid(row.get("appid"))

            if not appid:
                continue

            classifications[appid] = [
                row.get("assigned_genre", ""),
                row.get("genre_code", ""),
                row.get("secondary_genre", ""),
                row.get("secondary_genre_code", ""),
                row.get("female_player_percentage", ""),
                row.get("classification_basis", ""),
                row.get("classification_confidence", ""),
            ]

    print(
        f"Loaded {len(classifications):,} unique game classifications."
    )

    return classifications


# ============================================================
# VALIDATE OUTPUT
# ============================================================

def validate_output(
    filepath,
    expected_columns,
    expected_rows
):

    print()
    print("=" * 65)
    print("VALIDATING OUTPUT")
    print("=" * 65)

    validated_rows = 0

    with gzip.open(
        filepath,
        "rt",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.reader(file, strict=True)

        header = next(reader, None)

        if header is None:
            raise ValueError("Output file is empty.")

        if len(header) != expected_columns:
            raise ValueError(
                f"Output header has {len(header)} columns; "
                f"expected {expected_columns}."
            )

        for row in reader:

            if len(row) != expected_columns:
                raise ValueError(
                    f"Output validation failed at row "
                    f"{validated_rows + 1}: "
                    f"expected {expected_columns} fields, "
                    f"received {len(row)}."
                )

            validated_rows += 1

            if validated_rows % 1_000_000 == 0:
                print(
                    f"Validated {validated_rows:,} records..."
                )

    if validated_rows != expected_rows:
        raise ValueError(
            f"Output row count mismatch: expected "
            f"{expected_rows:,}, found {validated_rows:,}."
        )

    print("OUTPUT VALIDATION PASSED")
    print(f"Columns: {expected_columns}")
    print(f"Rows: {validated_rows:,}")

    return True


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.time()

    temporary_output = get_temporary_output_path()

    print("=" * 65)
    print("STEAM REVIEW / GENDER CLASSIFICATION MERGE")
    print("=" * 65)

    print("Steam input:", STEAM_FILE)
    print("Classification input:", GAMES_FILE)
    print("Final output:", OUTPUT_FILE)
    print()

    if not os.path.isfile(STEAM_FILE):
        raise FileNotFoundError(STEAM_FILE)

    if not os.path.isfile(GAMES_FILE):
        raise FileNotFoundError(GAMES_FILE)

    classifications = load_game_classifications()

    total_rows = 0
    matched_rows = 0
    unmatched_rows = 0

    unmatched_appids = set()

    print()
    print("=" * 65)
    print("STARTING STEAM REVIEW MERGE")
    print("=" * 65)

    with gzip.open(
        STEAM_FILE,
        "rt",
        encoding="utf-8-sig",
        newline=""
    ) as input_file:

        reader = csv.reader(input_file, strict=True)

        steam_header = read_steam_header(reader)

        appid_index = steam_header.index("appid")

        existing = [
            column
            for column in APPENDED_COLUMNS
            if column in steam_header
        ]

        if existing:
            raise ValueError(
                "Classification columns already exist in Steam input: "
                + ", ".join(existing)
            )

        output_header = steam_header + APPENDED_COLUMNS

        expected_output_columns = len(output_header)

        print(f"Steam columns: {len(steam_header)}")
        print(f"Output columns: {expected_output_columns}")
        print()

        with gzip.open(
            temporary_output,
            "wt",
            encoding="utf-8",
            newline="",
            compresslevel=6
        ) as output_file:

            writer = csv.writer(
                output_file,
                quoting=csv.QUOTE_MINIMAL,
                lineterminator="\n"
            )

            writer.writerow(output_header)

            repaired_rows = repaired_steam_rows(
                reader,
                len(steam_header)
            )

            for row in repaired_rows:

                total_rows += 1

                if len(row) != len(steam_header):
                    raise ValueError(
                        f"Internal error: reconstructed row "
                        f"{total_rows} has {len(row)} fields."
                    )

                appid = normalize_appid(row[appid_index])

                classification = classifications.get(appid)

                if classification is None:

                    unmatched_rows += 1

                    if appid:
                        unmatched_appids.add(appid)

                    classification = [""] * len(APPENDED_COLUMNS)

                else:
                    matched_rows += 1

                writer.writerow(row + classification)

                if total_rows % CHUNK_SIZE == 0:

                    elapsed = time.time() - start_time

                    print(
                        f"Processed {total_rows:,} reviews | "
                        f"Matched: {matched_rows:,} | "
                        f"Unmatched: {unmatched_rows:,} | "
                        f"Elapsed: {elapsed / 60:.1f} minutes"
                    )

            # The generator finishes here, so its final statistics
            # are now available.
            padded = getattr(
                repaired_steam_rows,
                "padded_records",
                0
            )

            reconstructed = getattr(
                repaired_steam_rows,
                "reconstructed_records",
                0
            )

            fragments = getattr(
                repaired_steam_rows,
                "continuation_fragments",
                0
            )

    print()
    print("=" * 65)
    print("MERGE FINISHED")
    print("=" * 65)

    print(f"Total reconstructed reviews: {total_rows:,}")
    print(f"Matched reviews: {matched_rows:,}")
    print(f"Unmatched reviews: {unmatched_rows:,}")
    print(f"Records padded with empty trailing fields: {padded:,}")
    print(f"Split reviews reconstructed: {reconstructed:,}")
    print(f"Review continuation fragments: {fragments:,}")

    # Save unmatched IDs.
    with open(
        UNMATCHED_FILE,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.writer(file)
        writer.writerow(["appid"])

        for appid in sorted(unmatched_appids):
            writer.writerow([appid])

    print("Unmatched app IDs saved:", UNMATCHED_FILE)

    # Fully validate the temporary gzip output.
    validate_output(
        temporary_output,
        expected_output_columns,
        total_rows
    )

    # Publish only after validation succeeds.
    os.replace(temporary_output, OUTPUT_FILE)

    elapsed = time.time() - start_time

    print()
    print("=" * 65)
    print("SUCCESS: FINAL OUTPUT PUBLISHED")
    print("=" * 65)

    print("Output:", OUTPUT_FILE)
    print(f"Total reviews: {total_rows:,}")
    print(f"Matched reviews: {matched_rows:,}")
    print(f"Unmatched reviews: {unmatched_rows:,}")
    print(f"Reconstructed split reviews: {reconstructed:,}")
    print(f"Padded records: {padded:,}")
    print(f"Runtime: {elapsed / 60:.2f} minutes")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print()
        print("=" * 65)
        print("MERGE FAILED")
        print("=" * 65)

        print("Error:", error)

        print(
            "The final output was NOT published. "
            "Any existing final output was left untouched."
        )

        print(
            "Temporary output, if present:",
            get_temporary_output_path()
        )

        traceback.print_exc()

        sys.exit(1)
