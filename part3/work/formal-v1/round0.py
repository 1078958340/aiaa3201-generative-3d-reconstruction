"""Save the unchanged Sparse Gaussian parameters as the R0 checkpoint."""

import sys
from pathlib import Path

from common import artifact, check_sha256, read_json, sha256, write_json
from inputs import open_image, parameter_hash, read_checkpoint, read_gaussians, write_checkpoint


def main(bundle, run, out):
    train = bundle / "train"
    config_file = train / "config.json"
    config = read_json(config_file)
    if config["run_id"] != run.name:
        raise ValueError("The staged training config uses a different run ID")
    check_sha256(bundle / "protocol.json", config["protocol_sha256"])
    for name, checksum in config["source_files_sha256"].items():
        check_sha256(train / name, checksum)
    for name, checksum in config["training_images_sha256"].items():
        path = train / "images" / name
        check_sha256(path, checksum)
        open_image(path, config["size"])

    source_cameras = train / "cameras.json"
    check_sha256(source_cameras, config["cameras_sha256"])
    cameras = read_json(source_cameras)
    if set(cameras["estimated_training"]) != set(config["training_images_sha256"]):
        raise ValueError("R0 has unexpected training cameras")
    (out / "cameras.json").write_bytes(source_cameras.read_bytes())
    arrays, _ = read_gaussians(train / "model/hierarchy.ply", config, config["num_neighbors_for_hierarchy"])
    if parameter_hash(arrays, config) != config["initial_parameter_sha256"]:
        raise ValueError("R0 parameters differ from the local Sparse import")
    checkpoint = write_checkpoint(out / "checkpoint.npz", arrays, config, 0, None,
                                  sha256(config_file), config["cameras_sha256"])
    read_checkpoint(out / "checkpoint.npz", checkpoint, config)
    write_json(out / "report.json", {
        "status": "passed", "scene": config["scene"], "run_id": run.name, "model_round": 0,
        "source_part2_run": config["part2_run"], "source_files_sha256": config["source_files_sha256"],
        "input_plan_sha256": config["input_plan_sha256"], "bundle_manifest": artifact(bundle, bundle / "SHA256SUMS"),
        "keyframes": list(cameras["estimated_training"]), "gaussians": config["num_gaussians"],
        "checkpoint": checkpoint,
    })
    print(f"R0_OK {run.name} gaussians={config['num_gaussians']} "
          f"anchors={len(cameras['estimated_training'])} ckpt={checkpoint['sha256']}")


if __name__ == "__main__":
    main(*(Path(value) for value in sys.argv[1:]))
