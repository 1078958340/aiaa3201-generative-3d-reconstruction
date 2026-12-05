"""Audit the returned pilot artifacts on the local CPU."""

import argparse
import math
from pathlib import Path

import numpy as np

from inputs import check_sha256, open_image, parameter_shapes, read_checkpoint, read_json, rgb_error, sha256


HERE = Path(__file__).resolve().parent
STAGES = ("round0", "round1", "round2")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_metrics(report, left, right):
    for key, measured in rgb_error(left, right).items():
        expected = report[key]
        matches = expected is None if measured is None else math.isclose(expected, measured, abs_tol=1e-8)
        require(matches, f"Pixel metric differs from the report: {key}")


class Audit:
    def __init__(self, run):
        self.run = run
        self.config = read_json(HERE / "config.json")
        self.config_sha = sha256(HERE / "config.json")
        self.scripts = {name: sha256(HERE / name) for name in ("inputs.py", "pilot.py", "run.sh")}
        self.size = self.config["size"]

    def file(self, record):
        path = Path(record["path"])
        require(len(path.parts) == 2 and path.parts[0] in STAGES and path.name not in (".", ".."),
                f"Unexpected artifact path: {path}")
        result = self.run / path
        check_sha256(result, record["sha256"])
        return result

    def image(self, record, mode="RGB"):
        return open_image(self.file(record), self.size, mode=mode)

    def report(self, stage):
        data = read_json(self.run / stage / "report.json")
        require((self.run / f"{stage}.exit").read_text(encoding="utf-8").strip() == "0", f"{stage} exit was not 0")
        require(data["status"] == "passed" and data["stage"] == stage and data["run_id"] == self.run.name,
                f"Invalid {stage} report")
        require(data["config_sha256"] == self.config_sha and data["scripts_sha256"] == self.scripts,
                f"The local config or scripts differ from the {stage} run")
        require(f"{stage.upper()}_OK " in (self.run / f"{stage}.log").read_text(encoding="utf-8"),
                f"No success record in {stage}.log")
        return data

    def checkpoint(self, record, model_round, camera_sha, parent_sha):
        require(record["path"] == f"round{model_round}/checkpoint.npz" and record["model_round"] == model_round,
                f"Unexpected model round: {record['path']}")
        require(record["parent_checkpoint_sha256"] == parent_sha and record["config_sha256"] == self.config_sha
                and record["cameras_sha256"] == camera_sha, "Checkpoint provenance differs from the run")
        return read_checkpoint(self.file(record), record, self.config)

    def same_views(self, records, previous=None):
        for name, view in records.items():
            truth = self.image(view["truth"])
            require(view["truth"]["sha256"] == self.config["training_images_sha256"][name],
                    f"Wrong source photo: {name}")
            render = self.image(view["rgb"])
            self.image(view["alpha"], mode="L")
            verify_metrics(view, render, truth)
            if previous is not None:
                verify_metrics(view["vs_round0_rgb"], render, self.image(previous[name]["rgb"]))
        require(set(records) == set(self.config["virtual"]["anchors"]), "The training comparison omits an anchor")

    def gradient(self, norms):
        require(norms.keys() == parameter_shapes(self.config).keys()
                and all(math.isfinite(value) and value > 0 for value in norms.values()),
                "A Gaussian parameter group lacks a finite nonzero gradient")

    def round0(self):
        data = self.report("round0")
        local_path = self.run / "local-inputs.json"
        check_sha256(local_path, data["local_inputs_sha256"])
        local = read_json(local_path)
        cameras = read_json(self.file(data["cameras"]))
        require(list(cameras["estimated_training"]) == local["training_images"], "Estimated training cameras changed")
        for name, expected in (
            *local["cameras"]["estimated_training"].items(), ("virtual", local["cameras"]["virtual"]),
        ):
            actual = cameras["virtual"] if name == "virtual" else cameras["estimated_training"][name]
            require(actual["size"] == expected["size"] == self.size, f"Incorrect camera dimensions: {name}")
            for key in ("K_gsplat", "world_to_camera", "camera_to_world"):
                require(np.allclose(actual[key], expected[key], atol=1e-9, rtol=0),
                        f"The remote camera differs from the local estimate: {name} {key}")
        require(cameras["virtual"]["anchor_image_overlap"] == local["anchor_image_overlap"], "Overlap record changed")
        record = data["checkpoint"]
        arrays = self.checkpoint(record, 0, data["cameras"]["sha256"], None)
        require(record["parameter_sha256"] == local["gaussians"]["parameter_sha256"], "Round 0 changed archive values")
        self.same_views(data["same_views"])
        self.gradient(data["backward_check"]["gradient_l2"])
        self.file(data["training_comparison"])
        return data, arrays

    def generation(self, data, expected_checkpoint, camera_record):
        row = data["generation"]
        require(data["cameras"] == camera_record and row["cameras_sha256"] == camera_record["sha256"]
                and row["virtual_camera_key"] == "virtual", "The generation stage changed the virtual camera")
        require(row["input_checkpoint"] == expected_checkpoint, "Generation used a different checkpoint")
        name = self.config["virtual"]["reference"]
        require(row["reference_name"] == name and row["reference"]["sha256"] == self.config["training_images_sha256"][name],
                "Generation used a different reference image")
        self.image(row["reference"])
        raw, repaired = self.image(row["raw"]), self.image(row["repaired"])
        self.image(row["alpha"], mode="L")
        verify_metrics(row["repair_vs_raw"], repaired, raw)
        require(row["repair_vs_raw"]["mae_8bit"] > 0, "Difix output and source render are identical")
        require(row["difix"]["size"] == self.size and row["difix"]["inference_steps"] == 1
                and all(row["difix"][key] == value for key, value in self.config["difix"].items()),
                "Generation settings differ from the pinned Difix configuration")
        log = (self.run / f"{data['stage']}.log").read_text(encoding="utf-8")
        want = f"{data['stage']} virtual render from {expected_checkpoint['path']} SHA-256 {expected_checkpoint['sha256']}"
        require(want in log, "Missing checkpoint dependency in GPU run log")
        self.file(row["comparison"])
        return raw, repaired

    def round1(self, baseline, before):
        data = self.report("round1")
        raw, repaired = self.generation(data, baseline["checkpoint"], baseline["cameras"])
        record = data["checkpoint"]
        after = self.checkpoint(record, 1, baseline["cameras"]["sha256"], baseline["checkpoint"]["sha256"])
        require(data["reloaded_checkpoint_sha256"] == record["sha256"], "Reloaded checkpoint digest differs")
        require(baseline["checkpoint"]["parameter_sha256"] != record["parameter_sha256"], "Model values did not change")
        for name in parameter_shapes(self.config):
            changed = np.count_nonzero(before[name] != after[name])
            require(changed == data["parameter_changes"][name]["changed_values"], f"Incorrect update count for {name}")
        training = data["training"]
        spec = self.config["training"]
        require(all(training[key] == value for key, value in spec.items()) and training["real_weight"] == 1
                and training["pseudo_target"] == data["generation"]["repaired"], "Training settings differ from the config")
        self.gradient(training["first_step_gradient_l2"])
        names = list(self.config["training_images_sha256"])
        history = training["history"]
        require(len(history) == spec["steps"], "The update is missing training steps")
        for i, step in enumerate(history):
            require(step["step"] == i + 1 and step["real_image"] == names[i % len(names)],
                    f"Unexpected real training image at step {i + 1}")
            weight = spec["pseudo_weight"]
            loss = (step["real_l1"] + weight * step["virtual_l1"]) / (1 + weight)
            require(math.isclose(step["loss"], loss, abs_tol=1e-7), f"Incorrect weighted loss at step {i + 1}")
        self.same_views(data["same_views_from_reloaded_checkpoint"], baseline["same_views"])
        self.file(data["training_comparison"])
        return data, raw, repaired

    def round2(self, prior, prior_raw, prior_repaired):
        data = self.report("round2")
        raw, repaired = self.generation(data, prior["checkpoint"], prior["cameras"])
        require(data["previous_generation_raw"] == prior["generation"]["raw"]
                and data["previous_generation_repaired"] == prior["generation"]["repaired"],
                "The previous images in the comparison differ from round 1")
        verify_metrics(data["raw_vs_round1"], raw, prior_raw)
        verify_metrics(data["repaired_vs_round1"], repaired, prior_repaired)
        require(data["raw_vs_round1"]["mae_8bit"] > 0, "The updated-model render matches the original-model render")
        self.file(data["two_round_comparison"])
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--through", choices=STAGES, default="round2")
    args = parser.parse_args()
    audit = Audit(args.run.resolve())
    baseline, parameters = audit.round0()
    if args.through != "round0":
        prior, raw, repaired = audit.round1(baseline, parameters)
        if args.through == "round2":
            audit.round2(prior, raw, repaired)
    print(f"AUDIT_OK {audit.run.name} {args.through}")


if __name__ == "__main__":
    main()
