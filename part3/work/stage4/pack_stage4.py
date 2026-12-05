"""Pack the Stage 4 runtime and the separately prepared Truck inputs."""

import argparse
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
FORMAL = HERE.parent / "formal-v1"
PILOT = HERE.parent / "dl3dv2-pilot"
sys.path.insert(0, str(PILOT))
from inputs import check_sha256, read_json, sha256

CACHE = PROJECT / "tmp/part3/stage4"
CODE_FILES = ("run.sh", "driver.py", "confidence_control.py", "optimize_control.py", "protocol-stage4.json")
FORMAL_FILES = ("protocol.json", "common.py", "cuda_budget.py", "setup-eval.sh", "training.py", "evaluate.py", "verify.py")
FORMAL_HASHES = {
    "training.py": "a458c08d789a0a2e5ef59663d3ea979018cf2a6b3065d51854f3a9c79ed2acfa",
    "evaluate.py": "0ba9cfed42c8ca6ccc2f5bf1f92a60836750fd3a71240efe45e37edf3c3184ac",
}


def manifest(folder):
    records = [f"{sha256(path)}  {path.relative_to(folder).as_posix()}\n"
               for path in sorted(folder.rglob("*")) if path.is_file() and path.name != "SHA256SUMS"]
    return "".join(records).encode("ascii")


def package(folder, target):
    records = manifest(folder)
    (folder / "SHA256SUMS").write_bytes(records)
    if target.is_file():
        with tarfile.open(target, "r:gz") as archive:
            if archive.extractfile("SHA256SUMS").read() != records:
                raise ValueError(f"The existing package has a different manifest: {target}")
    else:
        temporary = target.with_suffix(".gz.part")
        with tarfile.open(temporary, "w:gz", compresslevel=3) as archive:
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    archive.add(path, arcname=path.relative_to(folder).as_posix(), recursive=False)
        temporary.replace(target)
    digest = sha256(target)
    target.with_name(target.name + ".sha256").write_bytes(f"{digest}  {target.name}\n".encode("ascii"))
    print(f"PACK_OK {target.relative_to(PROJECT)} bytes={target.stat().st_size} sha256={digest}", flush=True)


def pack_code(stage4):
    check_sha256(FORMAL / "protocol.json", stage4["formal_protocol_sha256"])
    for name, digest in FORMAL_HASHES.items():
        check_sha256(FORMAL / name, digest)
    with TemporaryDirectory(prefix=".p3-code-", dir=CACHE) as directory:
        folder = Path(directory) / "runtime"
        folder.mkdir()
        for source, names in ((HERE, CODE_FILES), (FORMAL, FORMAL_FILES), (PILOT, ("inputs.py", "pilot.py"))):
            for name in names:
                shutil.copyfile(source / name, folder / name)
        with (HERE / "formal-stage4.patch").open("rb") as patch:
            subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1"],
                           cwd=folder, stdin=patch, check=True)
        for path in folder.glob("*.py"):
            compile(path.read_bytes(), str(path), "exec")
        package(folder, CACHE / "p3-stage4-v1-code.tar.gz")
        destination = CACHE / "runtime"
        if destination.exists():
            if manifest(destination) != manifest(folder):
                raise ValueError(f"The local runtime has a different manifest: {destination}")
        else:
            folder.rename(destination)


def pack_truck(stage4):
    run_id = stage4["truck"]["run_id"]
    local = PROJECT / "runs/part3" / run_id / "local"
    train = read_json(local / "train/config.json")
    evaluation = read_json(local / "eval/config.json")
    split = read_json(local / "frozen/split.json")
    check_sha256(local / "frozen/split.json", train["input_plan_sha256"])
    check_sha256(local / "frozen/split.json", evaluation["plan_sha256"])
    check_sha256(HERE / "protocol-stage4.json", train["stage4_protocol_sha256"])
    check_sha256(local / "train/seed.npz", train["seed_sha256"])
    check_sha256(local / "train/cameras.json", train["cameras_sha256"])
    check_sha256(local / "eval/alignment.json", evaluation["alignment_sha256"])
    if len(split["test"]) != 32 or len(evaluation["test_images_sha256"]) != len(split["test"]):
        raise ValueError("The boxed Truck evaluation list does not have 32 fixed views")
    if list(evaluation["test_images_sha256"]) != [Path(name).with_suffix(".png").name for name in split["test"]]:
        raise ValueError("The boxed Truck evaluation order changed")
    if set(evaluation["test_images_sha256"]) & set(train["training_images_sha256"]):
        raise ValueError("A holdout is present in the Truck training bundle")
    for kind, hashes in (("train", train["training_images_sha256"]), ("eval", evaluation["test_images_sha256"])):
        for name, digest in hashes.items():
            check_sha256(local / kind / "images" / name, digest)
    with TemporaryDirectory(prefix=".p3-truck-", dir=CACHE) as directory:
        folder = Path(directory)
        for kind in ("train", "eval"):
            shutil.copytree(local / kind, folder / kind)
        package(folder, CACHE / f"{run_id}-inputs.tar.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-only", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    stage4 = read_json(HERE / "protocol-stage4.json")
    pack_code(stage4)
    if not args.code_only:
        pack_truck(stage4)
