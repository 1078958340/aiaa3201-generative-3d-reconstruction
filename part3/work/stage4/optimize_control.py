"""Run true-image updates and confidence-weighted optimization on fixed cameras."""

import math

import torch
import torch.nn.functional as F

from common import stage_artifact, write_csv
from inputs import check_sha256, open_image
from pilot import cuda_camera, rasterize, to_tensor


def optimize_control(parameters, cameras, config, train, out, stage, spec, weights, log_every=1):
    real_names = list(cameras["estimated_training"])
    pseudo_names = list(weights)
    if set(real_names) != set(config["training_images_sha256"]) or (
        pseudo_names and pseudo_names != list(cameras["targets"])
    ):
        raise ValueError("The control training schedule disagrees with the fixed cameras")
    if ((spec["steps"] % len(real_names) and not config["training"].get("allow_partial_cycle", False))
        or (pseudo_names and spec["steps"] % len(pseudo_names))):
        raise ValueError("The control must visit all views equally within each set")

    real = {}
    for name in real_names:
        path = train / "images" / name
        check_sha256(path, config["training_images_sha256"][name])
        real[name] = (cuda_camera(cameras["estimated_training"][name]), to_tensor(open_image(path, config["size"])))
    pseudo = {
        name: (cuda_camera(cameras["targets"][name]),
               to_tensor(open_image(out / "generated" / name / "repaired.png", config["size"])))
        for name in pseudo_names
    }
    optimizer = torch.optim.Adam([
        {"params": [value], "lr": spec["learning_rates"][name]} for name, value in parameters.items()
    ])
    w_real = spec["real_weight"]
    history = []
    for index in range(spec["steps"]):
        optimizer.zero_grad(set_to_none=True)
        real_name = real_names[index % len(real_names)]
        real_camera, real_target = real[real_name]
        real_l1 = F.l1_loss(rasterize(parameters, real_camera, config)[0], real_target)
        if pseudo_names:
            pseudo_name = pseudo_names[index % len(pseudo_names)]
            pseudo_camera, pseudo_target = pseudo[pseudo_name]
            pseudo_l1 = F.l1_loss(rasterize(parameters, pseudo_camera, config)[0], pseudo_target)
            pseudo_value = pseudo_l1.item()
            w_pseudo = weights[pseudo_name]
            loss = (w_real * real_l1 + w_pseudo * pseudo_l1) / (w_real + w_pseudo)
        else:
            pseudo_name, pseudo_value, w_pseudo = "", None, 0.0
            loss = real_l1
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"{stage} nonfinite loss at step {index + 1}")
        loss.backward()
        if index == 0:
            first_gradients = {name: p.grad.norm().item() for name, p in parameters.items()}
            if not all(math.isfinite(v) for v in first_gradients.values()) or not any(first_gradients.values()):
                raise RuntimeError(f"{stage} ineffective first-step gradients")
        optimizer.step()
        row = {"step": index + 1, "real_image": real_name, "pseudo_target": pseudo_name,
               "real_l1": real_l1.item(), "pseudo_l1": pseudo_value, "real_weight": w_real,
               "pseudo_weight": w_pseudo, "loss": loss.item()}
        history.append(row)
        if index == 0 or (index + 1) % log_every == 0 or index + 1 == spec["steps"]:
            print(f"{stage} step {index + 1}/{spec['steps']} real={real_name} "
                  f"pseudo={pseudo_name} weight={w_pseudo:.6f} loss={row['loss']:.8f}")

    write_csv(out / "training.csv", history)
    return {
        "steps": spec["steps"], "seed": spec["seed"], "real_weight": w_real, "pseudo_weights": weights,
        "learning_rates": spec["learning_rates"], "optimizer": "Adam", "optimizer_initial_state": "empty",
        "loss": "Normalized weighted full-frame RGB L1" if pseudo_names else "Real-image full-frame RGB L1",
        "first_step_gradient_l2": first_gradients, "first_loss": history[0]["loss"], "last_loss": history[-1]["loss"],
        "training_log": stage_artifact(stage, out, out / "training.csv"),
    }
