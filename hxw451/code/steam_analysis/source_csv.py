"""Read the merged Steam CSV, including literal CR and NUL in review text."""

import csv
import gzip
import hashlib
import random
import re
from collections import defaultdict
from itertools import islice

ESCAPE = "\ue000"
ESCAPED = {"e": ESCAPE, "r": "\r", "z": "\0"}
ESCAPE_PATTERN = re.compile(ESCAPE + "([erz])")
REQUIRED = ("appid", "game", "game_name", "genres", "voted_up", "review", "language")


def source_identity(path):
    with path.open("rb") as file:
        first = file.read(1024 * 1024)
        file.seek(max(path.stat().st_size - 1024 * 1024, 0))
        last = file.read()
    return {
        "name": path.name, "size_bytes": path.stat().st_size,
        "edge_sha256": hashlib.sha256(first + last).hexdigest(),
    }


def escaped_lines(file):
    for line in file:
        if ESCAPE in line:
            line = line.replace(ESCAPE, ESCAPE + "e")
        if "\r" in line:
            line = line.replace("\r", ESCAPE + "r")
        if "\0" in line:
            line = line.replace("\0", ESCAPE + "z")
        yield line


def restore(field):
    if ESCAPE in field:
        return ESCAPE_PATTERN.sub(lambda match: ESCAPED[match[1]], field)
    return field


def csv_rows(path, start=1, end=None):
    # The source uses LF for record endings, but its writer left some CRs
    # unquoted. Protect them before csv.reader interprets a CR as a new line.
    csv.field_size_limit(128 * 1024 * 1024)
    with gzip.open(path, "rt", newline="\n", encoding="utf-8-sig") as file:
        reader = csv.reader(escaped_lines(file), strict=True)
        header = next(reader, [])
        if header and header[-1].endswith(ESCAPE + "r"):
            raise ValueError("The merged Steam CSV is expected to use LF record endings.")
        if len(header) != len(set(header)) or not set(REQUIRED).issubset(header):
            raise ValueError(f"Missing or duplicate columns in {path}")
        appid, game, game_name, genres, vote, text, language = map(header.index, REQUIRED)
        width = len(header)
        for index, row in enumerate(islice(reader, start - 1, end), start):
            if len(row) != width or row[language] != "english":
                raise ValueError(
                    f"Unexpected CSV record at row {index:,}, physical line {reader.line_num:,}."
                )
            yield index, row[appid], row[game_name] or row[game], row[genres], row[vote], row[text]


def parse_vote(value):
    if value in ("1", "1.0"):
        return 1
    if value in ("0", "0.0"):
        return 0
    return None


def split_genres(value):
    return sorted({genre.strip() for genre in restore(value).split(",") if genre.strip()})


def full_rows(args, stats):
    for row, appid, game, genres, vote, review in csv_rows(
        args.csv, args.start_row, args.end_row
    ):
        stats["csv_rows_scanned"] += 1
        yield row, int(appid), restore(game), split_genres(genres), parse_vote(vote), restore(review)


def pilot_rows(args, stats):
    rng = random.Random(args.seed)
    draw = rng.random
    sample_size = args.reviews_per_vote
    allowed = None if args.pilot_genres == ["all"] else set(args.pilot_genres)
    games = {}

    # Keep a uniform reservoir for each game and Steam vote in a single scan.
    for row, appid, game, genres, vote, review in csv_rows(args.csv):
        if row % 5_000_000 == 0:
            print(f"Scanned {row:,} CSV records.", flush=True)
        if appid not in games:
            tags = split_genres(genres)
            games[appid] = (
                (tags, [0, 0], [[], []])
                if tags and (allowed is None or allowed.intersection(tags)) else None
            )
        state = games[appid]
        if state is None:
            continue
        side = parse_vote(vote)
        if side is None or not review.strip():
            continue
        tags, counts, samples = state
        counts[side] += 1
        sample = samples[side]
        index = counts[side] - 1 if len(sample) < sample_size else int(draw() * counts[side])
        if index < sample_size:
            record = (row, int(appid), restore(game), tags, side, restore(review))
            if index == len(sample):
                sample.append(record)
            else:
                sample[index] = record

    stats["csv_rows_scanned"] = row if games else 0
    candidates = defaultdict(list)
    for appid, state in games.items():
        if state and min(state[1]) >= sample_size:
            for tag in state[0]:
                if allowed is None or tag in allowed:
                    candidates[tag].append(appid)
    selected = set()
    for tag, appids in sorted(candidates.items()):
        selected.update(rng.sample(appids, min(len(appids), args.games_per_genre)))
    reviews = (record for appid in selected for sample in games[appid][2] for record in sample)
    yield from sorted(reviews)
