"""Assemble the reusable offline Part 2 evaluation dependencies."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from common import HERE, check_sha256, read_json, sha256
from prepare import PROJECT, copy_into, manifest, pack

WHEELS = {
    "lpips-0.1.4-py3-none-any.whl": (
        "9b/13/1df50c7925d9d2746702719f40e864f51ed66f307b20ad32392f1ad2bb87",
        "fd537af5828b69d2e6ffc0a397bd506dbc28ca183543617690844c08e102ec5e",
    ),
    "scipy-1.15.3-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": (
        "0b/1f/03f52c282437a168ee2c7c14a1a0d0781a9a4a8962d84ac05c06b4c5b555",
        "271e3713e645149ea5ea3e97b57fdab61ce61333f97cfae392c28ba786f9bb49",
    ),
}


def main():
    protocol = read_json(HERE / "protocol.json")["evaluation"]
    source = PROJECT / "work/part2/i3dgs-source-cf4d5b9.tar.gz"
    vgg = PROJECT / "work/part2/weights/torch/hub/checkpoints/vgg16-397923af.pth"
    check_sha256(source, protocol["i3dgs_source_sha256"])
    check_sha256(vgg, protocol["vgg_sha256"])

    tmp = PROJECT / "tmp/part3"
    tmp.mkdir(parents=True, exist_ok=True)
    upload = tmp / "formal-v1-eval-assets.tar.gz"
    with TemporaryDirectory(prefix=".formal-eval-", dir=tmp) as temporary:
        root = Path(temporary)
        assets = root / "assets"
        assets.mkdir()
        copy_into(source, assets, source.name)
        for name, (remote_path, digest) in WHEELS.items():
            cache = tmp / "formal-v1-wheels" / name
            cache.parent.mkdir(exist_ok=True)
            if not cache.is_file():
                partial = root / name
                with urlopen(f"https://files.pythonhosted.org/packages/{remote_path}/{name}", timeout=90) as download:
                    with partial.open("wb") as sink:
                        shutil.copyfileobj(download, sink)
                check_sha256(partial, digest)
                partial.replace(cache)
            check_sha256(cache, digest)
            copy_into(cache, assets, f"wheels/{name}")
        files = [path for path in assets.rglob("*") if path.is_file()]
        (assets / "SHA256SUMS").write_text(manifest(assets, files), encoding="ascii", newline="\n")
        output = root / upload.name
        pack(assets, output)
        output.replace(upload)
    checksum = upload.with_name(upload.name + ".sha256")
    checksum.write_text(f"{sha256(upload)}  {upload.name}\n", encoding="ascii", newline="\n")
    print(f"ASSETS_OK {upload} ({upload.stat().st_size} bytes) VGG_SHA256={protocol['vgg_sha256']}")


if __name__ == "__main__":
    main()
