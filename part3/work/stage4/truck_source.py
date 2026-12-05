"""Assemble the original Truck ZIP members from verified HTTP byte ranges."""

import argparse
import shutil
import struct
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

AUTHOR_URL = "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip"
MIRROR_URL = "https://huggingface.co/camenduru/gaussian-splatting/resolve/main/tandt_db.zip?download=true"
TRUCK_START = 524654980
DIRECTORY_START = 682547759
ARCHIVE_SIZE = 682628995
BLOCK_SIZE = 16 * 1024 * 1024
CENTRAL_HEADER = struct.Struct("<4s6H3L5H2L")


def assemble(parts, destination):
    central = (parts / "tandt_db.directory").read_bytes()
    if len(central) != ARCHIVE_SIZE - DIRECTORY_START:
        raise ValueError("The upstream ZIP directory has an unexpected size")
    cursor, entries = 0, []
    while central[cursor:cursor + 4] == b"PK\x01\x02":
        header = CENTRAL_HEADER.unpack_from(central, cursor)
        start = cursor + CENTRAL_HEADER.size
        end = start + sum(header[10:13])
        name = central[start:start + header[10]].decode("utf-8")
        if name.startswith("tandt/truck/"):
            relative = header[-1] - TRUCK_START
            if not 0 <= relative < DIRECTORY_START - TRUCK_START:
                raise ValueError(f"Unexpected source offset for {name}")
            entry = bytearray(central[cursor:end])
            struct.pack_into("<L", entry, CENTRAL_HEADER.size - 4, relative)
            entries.append(entry)
        cursor = end
    if central[cursor:cursor + 4] != b"PK\x05\x06" or len(entries) != 259:
        raise ValueError("The upstream Truck ZIP members have changed")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    scratch = destination.with_suffix(".zip.part")
    folder_size = DIRECTORY_START - TRUCK_START
    with scratch.open("wb") as stream:
        for index, offset in enumerate(range(0, folder_size, BLOCK_SIZE)):
            block = parts / f"hf-truck-{index}.range"
            expected = min(BLOCK_SIZE, folder_size - offset)
            if block.stat().st_size != expected:
                raise ValueError(f"{block.name} needs {expected} bytes")
            with block.open("rb") as source:
                shutil.copyfileobj(source, stream)
        directory = b"".join(entries)
        stream.write(directory)
        stream.write(struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, len(entries), len(entries),
                                 len(directory), folder_size, 0))

    with ZipFile(scratch) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"CRC mismatch in {bad}")
        names = archive.namelist()
        if sum(name.endswith(".jpg") and "/images/" in name for name in names) != 251:
            raise ValueError("Unexpected Truck image count")
    scratch.replace(destination)
    print(f"TRUCK_SOURCE_OK members={len(entries)} directory_sha256={sha256(central).hexdigest()} {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    assemble(args.parts, args.destination)
