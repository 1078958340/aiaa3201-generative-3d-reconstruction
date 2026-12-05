"""Apply Stage 4 stages using the archived formal runtime and fixed inputs."""

import argparse
import shutil
from pathlib import Path
from time import perf_counter

from common import check_sha256, checkpoint_for, read_json, sha256, stage_artifact, verified_artifact, write_json
from inputs import read_checkpoint

HERE = Path(__file__).resolve().parent


def frozen_formal_inputs(project, code, protocol):
    spec = protocol["dl3dv2"]
    archived = project / "runs" / spec["formal_run"]
    bundle = project / "inputs" / spec["formal_run"]
    check_sha256(code / "protocol.json", protocol["formal_protocol_sha256"])
    check_sha256(bundle / "train/config.json", spec["training_config_sha256"])
    check_sha256(bundle / "eval/config.json", spec["evaluation_config_sha256"])
    check_sha256(archived / "round0/cameras.json", spec["r0_cameras_sha256"])
    for stage, digest in spec["checkpoints_sha256"].items():
        if (archived / f"{stage}.exit").read_text(encoding="ascii").strip() != "0":
            raise ValueError(f"Archived {stage} did not succeed")
        check_sha256(archived / stage / "checkpoint.npz", digest)
        if read_json(archived / stage / "report.json")["checkpoint"]["sha256"] != digest:
            raise ValueError(f"Archived {stage} checkpoint identity changed")
    for number in (0, 1, 2):
        stage = f"eval{number}"
        if (archived / f"{stage}.exit").read_text(encoding="ascii").strip() != "0":
            raise ValueError(f"Archived {stage} did not succeed")
        report = read_json(archived / stage / "report.json")
        if (report["count"], report["eval_config_sha256"], report["status"], report["checkpoint"]["sha256"]) != (
            39, spec["evaluation_config_sha256"], "passed", spec["checkpoints_sha256"][f"round{number}"]
        ):
            raise ValueError(f"Archived {stage} is not the accepted fixed evaluation")
        check_sha256(archived / stage / "per-view.csv", report["per_view_sha256"])
    return bundle, archived


class BranchCheckpoints:
    def __init__(self, archived, run, fork_round):
        self.archived = archived
        self.run = run
        self.fork_round = fork_round

    def __call__(self, run, train, number):
        if run != self.run:
            raise ValueError("Unexpected Stage 4 branch")
        if number <= self.fork_round:
            return checkpoint_for(self.archived, train, number)
        config_path = train / "config.json"
        config = read_json(config_path)
        stage = f"round{number}"
        report = read_json(run / stage / "report.json")
        parent_run = self.archived if number == self.fork_round + 1 else run
        previous = read_json(parent_run / f"round{number - 1}/report.json")["checkpoint"]
        verified_artifact(parent_run, previous)
        record = report["checkpoint"]
        check_sha256(run / stage / "cameras.json", config["cameras_sha256"])
        if (report["status"], report["run_id"], report["scene"], report["input_checkpoint"]) != (
            "passed", run.name, config["scene"], previous
        ) or (
            record["path"], record["model_round"], record["cameras_sha256"],
            record["config_sha256"], record["parent_checkpoint_sha256"]
        ) != (
            f"{stage}/checkpoint.npz", number, config["cameras_sha256"], sha256(config_path), previous["sha256"]
        ):
            raise ValueError(f"The branch checkpoint lineage changed for {run.name}/{stage}")
        return read_checkpoint(verified_artifact(run, record), record, config), record


def truck_round0(bundle, run, out, protocol):
    import numpy as np
    import torch
    from cuda_budget import finish_gpu, start_gpu
    from inputs import open_image, parameter_hash, rgb_error, write_checkpoint
    from optimize_control import optimize_control
    from pilot import cuda_parameters, parameter_changes, save_comparison
    from training import render_view

    stage = "round0"
    train = bundle / "train"
    config_path = train / "config.json"
    config = read_json(config_path)
    if config["run_id"] != run.name or config["stage4_protocol_sha256"] != sha256(HERE / "protocol-stage4.json"):
        raise ValueError("The Truck seed does not match the Stage 4 protocol")
    camera_file = train / "cameras.json"
    seed_file = train / "seed.npz"
    check_sha256(camera_file, config["cameras_sha256"])
    check_sha256(seed_file, config["seed_sha256"])
    cameras = read_json(camera_file)
    with np.load(seed_file, allow_pickle=False) as saved:
        seed = {name: saved[name] for name in saved.files}
    if parameter_hash(seed, config) != config["initial_parameter_sha256"]:
        raise ValueError("Truck initial Gaussian parameters differ from the sparse seed")
    shutil.copyfile(camera_file, out / "cameras.json")
    settings = config["training"]
    spec = {**settings, **config["warmup"]}
    truck = protocol["truck"]
    if (spec["steps"], spec["learning_rates"]) != (truck["warmup_steps"], truck["warmup_lr"]):
        raise ValueError("Truck warmup settings changed")
    torch.manual_seed(spec["seed"])
    np.random.seed(spec["seed"])
    gpu = start_gpu(config["budget"])
    start = perf_counter()
    parameters = cuda_parameters(seed)
    training = optimize_control(parameters, cameras, config, train, out, stage, spec, {}, log_every=100)
    trained = {name: p.detach().cpu().numpy() for name, p in parameters.items()}
    changes = parameter_changes(seed, trained)
    if not any(group["changed_values"] for group in changes.values()):
        raise RuntimeError("Truck warmup did not change the Gaussians")
    del parameters
    checkpoint_path = out / "checkpoint.npz"
    record = write_checkpoint(checkpoint_path, trained, config, 0, None, sha256(config_path), config["cameras_sha256"])
    reloaded = read_checkpoint(checkpoint_path, record, config)
    preview_name = next(iter(cameras["estimated_training"]))
    preview_camera = cameras["estimated_training"][preview_name]
    truth = open_image(train / "images" / preview_name, config["size"])
    rendered, stats = render_view(cuda_parameters(reloaded), preview_camera, config, out, "training-preview")
    if stats["black_rgb"]:
        raise RuntimeError("Truck R0 anchor preview is black after warmup")
    save_comparison([[(f"{preview_name}  Real", truth), ("R0  Render", rendered)]], out / "training-comparison.png")
    report = {
        "status": "passed", "scene": config["scene"], "run_id": run.name, "model_round": 0,
        "keyframes": list(cameras["estimated_training"]), "gaussians": config["num_gaussians"],
        "checkpoint": record, "seed_sha256": config["seed_sha256"],
        "seed_parameter_sha256": config["initial_parameter_sha256"], "split_sha256": config["input_plan_sha256"],
        "training": training, "parameter_changes": changes, "preview_image": preview_name,
        "preview_scores": rgb_error(rendered, truth), "preview_coverage": stats,
        "preview": stage_artifact(stage, out, out / "training-comparison.png"),
        "gpu": finish_gpu(gpu), "seconds": perf_counter() - start,
    }
    write_json(out / "report.json", report)
    print(f"R0_OK {run.name} anchors={len(report['keyframes'])} gaussians={report['gaussians']} "
          f"warmup_steps={training['steps']} ckpt={record['sha256']}")


def main(project, run, stage, out):
    protocol = read_json(HERE / "protocol-stage4.json")
    if run.name == protocol["truck"]["run_id"]:
        bundle = project / "inputs" / run.name
        if stage == "round0":
            truck_round0(bundle, run, out, protocol)
        elif stage.startswith("round"):
            from training import main as update
            update(int(stage[-1]), project, bundle, run, out)
        else:
            from evaluate import evaluate
            evaluate(int(stage[-1]), project, bundle, run, out, compare_part2_baseline=False)
        return

    spec = protocol["dl3dv2"]
    bundle, archived = frozen_formal_inputs(project, HERE, protocol)
    extending = run.name == spec["extension_run"]
    checkpoint = BranchCheckpoints(archived, run, 2 if extending else 0)
    number = int(stage[-1])
    if stage.startswith("eval"):
        from evaluate import evaluate
        evaluate(number, project, bundle, run, out, load_checkpoint=checkpoint)
    elif extending:
        from training import main as update
        update(number, project, bundle, run, out, load_checkpoint=checkpoint,
               cameras_path=archived / "round0/cameras.json")
    else:
        from confidence_control import run_control
        run_control(number, project, bundle, run, out, archived, checkpoint, protocol,
                    confidence=run.name == spec["confidence_run"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("stage")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.project, args.run, args.stage, args.out)
