"""Receive compressed review batches over a single SSH stream."""

import os
from pathlib import Path
import struct
import sys


def receive(work, stream):
    header = struct.Struct(">III")
    received = 0
    while True:
        packet = stream.read(header.size)
        if not packet:
            return received
        index, alias_bytes, input_bytes = header.unpack(packet)
        name = f"block-{index:06d}.jsonl.gz"
        if not 0 < alias_bytes <= 64 * 1024 * 1024 or not 0 < input_bytes <= 64 * 1024 * 1024:
            raise ValueError(f"Invalid frame sizes for {name}.")
        for folder, size in (("aliases", alias_bytes), ("inputs", input_bytes)):
            payload = stream.read(size)
            if len(payload) != size:
                raise EOFError(f"An SSH upload ended inside {name}.")
            path = work / folder / name
            if not path.exists():
                temp = path.with_name(f"{path.name}.{os.getpid()}.uploading")
                temp.write_bytes(payload)
                os.replace(temp, path)
        received += 1


if __name__ == "__main__":
    print(receive(Path(sys.argv[1]), sys.stdin.buffer))
