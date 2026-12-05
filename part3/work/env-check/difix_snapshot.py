import argparse
import hashlib
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


REVISION = "d4830559772a5795c9d136302c5b197d6418d3fb"
FILES = {
    "unet/diffusion_pytorch_model.safetensors": (3463726504, "cf723d40f29c6915b6ac2aac3c1dab4fe685afe35a41e725ad63a34124c0ec46"),
    "text_encoder/model.safetensors": (1361596304, "67e013543d4fac905c882e2993d86a2d454ee69dc9e8f37c0c23d33a48959d15"),
    "vae/diffusion_pytorch_model.safetensors": (338717612, "d3aa93824c839302d1103d72b0ea933df65206945b0e93140328562fffa6cf65"),
    "LICENSE.txt": (15848, "e1ac3481890baf3aeaa168a8c50cb19ccd3750fb"),
    "NOTICE": (128, "69672322a47182950202e052bc2c2aeba121324d"),
    "model_index.json": (598, "85f50327e225d939cae313227c9959e045bbf12a"),
    "scheduler/scheduler_config.json": (700, "86ec537eb6f4fcbe2475ad8c2cc5d5f115f5147f"),
    "text_encoder/config.json": (607, "383e0f993481f10641c825603f890db53fb351c7"),
    "tokenizer/merges.txt": (524619, "76e821f1b6f0a9709293c3b6b51ed90980b3166b"),
    "tokenizer/special_tokens_map.json": (574, "eaf8780e3c90b1af01a8574bf8596a9acebe6858"),
    "tokenizer/tokenizer_config.json": (885, "5cbae76df7b04817c22e55b65d8dc90888687ca6"),
    "tokenizer/vocab.json": (1059962, "469be27c5c010538f845f518c4f5e8574c78f7c8"),
    "unet/config.json": (1856, "8d8f6965cd1d3d9fc2c4c2d02b8b0819c45e3b51"),
    "unet/unet_2d_condition.py": (69247, "e13fb3572a2d5a7db3e32d4050e3e27e91b9a27c"),
    "vae/autoencoder_kl.py": (24456, "f0c8fe0d862e853376f7288bfe6299a9f629a904"),
    "vae/config.json": (702, "cfcd37ca7188dbdea03a1b369c8d850bee1fd765"),
}
CHUNK_BYTES = 32 * 1024**2


def verify(path, size, expected):
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected size: {path}")
    checksum = hashlib.sha256() if len(expected) == 64 else hashlib.sha1(usedforsecurity=False)
    if len(expected) == 40:
        checksum.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            checksum.update(block)
    if checksum.hexdigest() != expected:
        raise ValueError(f"Hash mismatch: {path}")
    return checksum.hexdigest()


def request(url, path, size, bounds=None):
    command = ["curl", "--fail", "--location", "--silent", "--show-error", "--connect-timeout", "10",
               "--max-time", "100", "--dump-header", "-", "--max-filesize", str(size), "--output", str(path)]
    if bounds is not None:
        start, end, total = bounds
        command.extend(["--range", f"{start}-{end}"])
        content_range = f"content-range: bytes {start}-{end}/{total}"
    for attempt in range(4):
        reply = subprocess.run([*command, url], capture_output=True, text=True)
        headers = reply.stdout.lower().splitlines()
        if reply.returncode == 0 and path.stat().st_size == size and (bounds is None or content_range in headers):
            return
        if attempt < 3:
            time.sleep(attempt + 1)
    description = "file" if bounds is None else f"range {start}-{end}"
    raise RuntimeError(f"Download failed for {description} of {url}: {reply.stderr.strip()}")


def fetch_chunk(url, path, start, end, total):
    size = end - start + 1
    if not path.is_file() or path.stat().st_size != size:
        staging = path.with_suffix(".tmp")
        request(url, staging, size, (start, end, total))
        staging.replace(path)
    return path


def download_file(url, path, size, expected, workers):
    if path.is_file():
        return verify(path, size, expected)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".download")
    segments = None
    if size <= CHUNK_BYTES:
        request(url, staging, size)
    else:
        segments = path.with_suffix(path.suffix + ".ranges")
        segments.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [
                pool.submit(fetch_chunk, url, segments / f"{start:011d}.bin", start, min(start + CHUNK_BYTES, size) - 1, size)
                for start in range(0, size, CHUNK_BYTES)
            ]
            with staging.open("wb") as destination:
                for job in jobs:
                    with job.result().open("rb") as source:
                        shutil.copyfileobj(source, destination, length=8 * 1024**2)
    checksum = verify(staging, size, expected)
    staging.replace(path)
    if segments is not None:
        for segment in segments.iterdir():
            segment.unlink()
        segments.rmdir()
    return checksum


def main():
    parser = argparse.ArgumentParser(description="Download or check the pinned NVIDIA Difix reference snapshot.")
    parser.add_argument("mode", choices=("download", "check"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(f"nvidia/difix_ref revision {REVISION}", flush=True)
    for name, (size, expected) in FILES.items():
        path = args.directory / name
        if args.mode == "download":
            url = f"https://huggingface.co/nvidia/difix_ref/resolve/{REVISION}/{name}"
            actual = download_file(url, path, size, expected, args.workers)
        else:
            actual = verify(path, size, expected)
        print(f"{actual}  {name}  ({size} bytes)", flush=True)


if __name__ == "__main__":
    main()
