"""Stage the rental share of the Steam review corpus over SFTP."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from getpass import getpass
import gzip
import hashlib
import io
import json
from pathlib import Path
import shlex
import struct
import sys
from threading import local
import time

sys.path[:0] = [str(Path(__file__).with_name("upload_deps")), str(Path(__file__).resolve().parents[1])]
import paramiko
from source_csv import csv_rows, parse_vote, restore, source_identity, split_genres


def connect(args, password):
    client = paramiko.SSHClient()
    client.load_host_keys(str(Path.home() / ".ssh" / "known_hosts"))
    client.connect(args.host, port=args.port, username="root", password=password,
                   timeout=20, auth_timeout=20, allow_agent=False, look_for_keys=False)
    client.get_transport().set_keepalive(30)
    return client


def make_dir(sftp, path):
    try:
        sftp.mkdir(path)
    except OSError:
        sftp.stat(path)


def publish(sftp, path, stream):
    temp = path + ".uploading"
    stream.seek(0)
    sftp.putfo(stream, temp)
    sftp.posix_rename(temp, path)


def compress_rows(rows):
    payload = io.BytesIO()
    with gzip.GzipFile(fileobj=payload, mode="wb", compresslevel=1, mtime=0) as stream:
        for record in rows:
            stream.write((json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--remote", required=True)
    parser.add_argument("--end-row", type=int, required=True)
    parser.add_argument("--block-rows", type=int, default=6144)
    parser.add_argument("--parallel", type=int, default=8)
    args = parser.parse_args()
    password = getpass("Rental SSH password: ")
    client = connect(args, password)
    sftp = client.open_sftp()
    input_dir = args.remote + "/inputs"
    make_dir(sftp, args.remote)
    make_dir(sftp, input_dir)
    manifest_path = args.remote + "/source.json"
    aliases_dir = args.remote + "/aliases"
    make_dir(sftp, aliases_dir)
    manifest = {
        "source_csv": source_identity(args.source), "start_row": 1, "end_row": args.end_row,
        "block_rows": args.block_rows, "input_format": 2, "hash": "sha256(UTF-8 restored review)",
        "rental_first_byte_lt": 51, "canonical_row": "first logical CSV row with this review digest",
        "aliases_format": ["row", "canonical_row_or_null_for_blank"],
    }
    try:
        with sftp.open(manifest_path, "r") as existing:
            previous = json.load(existing)
    except FileNotFoundError:
        publish(sftp, manifest_path, io.BytesIO((json.dumps(manifest, indent=2) + "\n").encode("utf-8")))
    else:
        if previous != manifest:
            raise ValueError("The remote queue refers to a different source or row range.")
    existing_names = set(sftp.listdir(input_dir))
    print(f"Source verified. Scanning {args.end_row:,} rows; rental owns SHA-256 first bytes 0–50.")
    started = time.monotonic()
    pending = deque()
    seen = {}
    block, aliases = [], []
    bundle = []
    channels = local()
    header = struct.Struct(">III")
    last_row = index = duplicates = blanks = 0

    def upload(items):
        if not items:
            return
        frames = [(index, compress_rows(records).getvalue(), compress_rows(links).getvalue())
                  for index, records, links in items]
        work = shlex.quote(args.remote)
        receiver = "/root/miniconda3/bin/python " + shlex.quote(args.remote + "/receive_blocks.py") + " " + work
        for attempt in range(5):
            try:
                sender = getattr(channels, "client", None)
                if sender is None:
                    sender = connect(args, password)
                    channels.client = sender
                stdin, stdout, stderr = sender.exec_command(receiver, timeout=180)
                for index, payload, links in frames:
                    stdin.write(header.pack(index, len(links), len(payload)))
                    stdin.write(links)
                    stdin.write(payload)
                stdin.flush()
                stdin.channel.shutdown_write()
                received = stdout.read().strip()
                if stdout.channel.recv_exit_status() or received != str(len(frames)).encode():
                    raise OSError(f"The receiver did not acknowledge the bundle: {stderr.read().decode()}")
                stdout.channel.close()
                return
            except (EOFError, OSError, paramiko.SSHException):
                if attempt == 4:
                    raise
                if getattr(channels, "client", None) is not None:
                    channels.client.close()
                    channels.client = None
                time.sleep(3 * (attempt + 1))

    try:
        with ThreadPoolExecutor(max_workers=args.parallel) as executor:
            for row, appid, game, genres, vote, raw in csv_rows(args.source, end=args.end_row):
                last_row = row
                text = restore(raw)
                if not text.strip():
                    aliases.append([row, None])
                    blanks += 1
                    continue
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                if digest[0] >= 51:
                    continue
                canonical = seen.setdefault(digest, row)
                if canonical != row:
                    aliases.append([row, canonical])
                    duplicates += 1
                    continue
                block.append([row, int(appid), restore(game), split_genres(genres), parse_vote(vote), text])
                if len(block) == args.block_rows:
                    if f"block-{index:06d}.jsonl.gz" not in existing_names:
                        bundle.append((index, block, aliases))
                    block, aliases = [], []
                    index += 1
                    if len(bundle) == 6:
                        pending.append(executor.submit(upload, bundle))
                        bundle = []
                    if len(pending) >= args.parallel + 2:
                        pending.popleft().result()
                    if index == 1 or index % 25 == 0:
                        print(f"Scanned {row:,}/{args.end_row:,}; formed {index:,} blocks, "
                              f"{len(seen):,} unique rental reviews at {time.monotonic() - started:.0f}s.")
            if last_row != args.end_row:
                raise RuntimeError("CSV ended before the requested row range.")
            if block or aliases:
                if f"block-{index:06d}.jsonl.gz" not in existing_names:
                    bundle.append((index, block, aliases))
                index += 1
            if bundle:
                pending.append(executor.submit(upload, bundle))
            while pending:
                pending.popleft().result()
        summary = {"blocks": index, "unique": len(seen), "duplicates": duplicates,
                   "blanks": blanks, "csv_rows_scanned": last_row}
        expected = {f"block-{number:06d}.jsonl.gz" for number in range(index)}
        if any(not expected.issubset(set(sftp.listdir(path))) for path in (input_dir, aliases_dir)):
            raise RuntimeError("Remote input or alias inventory differs from the completed upload.")
        publish(sftp, args.remote + "/inputs.complete", io.BytesIO((json.dumps(summary) + "\n").encode()))
        print(json.dumps(summary))
    finally:
        client.close()


if __name__ == "__main__":
    main()
