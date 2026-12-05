# Part 3 Closed-loop generative reconstruction

Two rounds of reference-guided Difix restoration and Gaussian optimization were completed on the three course scenes and an additional Tanks and Temples Truck scene. DL3DV-2 was extended to four rounds and used for a matched-step comparison of real-only training, fixed pseudo-view weights, and confidence weighting. [Chinese project summary](results/SUMMARY.md) · [Final audit and checkpoint digests](results/audit-summary.json)

| Scene | Held-out views | R0 PSNR | R1 PSNR | R2 PSNR | R2 minus R0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DL3DV-2 | 39 | 19.129 | 19.308 | 19.348 | +0.219 |
| Re10k-1 | 23 | 9.927 | 10.099 | 10.262 | +0.335 |
| Waymo-405841 | 25 | 9.317 | 9.360 | 9.380 | +0.063 |
| Truck | 32 | 15.502 | 15.550 | 15.573 | +0.072 |

PSNR is in dB. The same 15 black Waymo test views are included at every round. DL3DV-2 reached 19.394 dB at R4, gaining 0.045 dB over R2. In the two-round DL3DV-2 control, the real-only arm achieved 19.399 dB and the confidence arm achieved 19.386 dB, compared with 19.348 dB for fixed pseudo-view weights. [Required scenes](results/formal-v1-20261205/summary.csv) · [Four rounds](results/stage4-20261205/dl3dv2-fourround/summary.csv) · [Confidence control](results/stage4-20261205/dl3dv2-controls/summary.csv)

![Held-out Gaussian renders at R0, R1 and R2](results/figures/held-out-comparison.png)

![Raw render, repaired pseudo-view, and post-update Gaussian render at one virtual viewpoint](results/figures/view-restoration.png)

## Prepare the working directories

The archived GPU runs used Linux x86-64, one RTX A6000, CUDA 12.8, Python 3.12.12, PyTorch 2.7.1 and gsplat 1.5.3. Use Python 3.12 or newer with NumPy, Pillow and OpenCV to pack the formal inputs and evaluation assets. The archive verification scripts also run under Python 3.10. Use Python 3.10 and the recorded PyCOLMAP 3.13.0 wheel for Truck SfM. [Environment setup and locked dependencies](work/env-check/README.md) · [Environment validation](results/env-20261205-01/summary.md) · [Truck setup](work/stage4/README.md#truck-数据准备)

Run this from the repository root on the data-preparation host. Set the paths in the runbooks to your project and GPU working directories.

```bash
export P3_PROJECT=/path/to/part3-project
mkdir -p "$P3_PROJECT/work/part3" "$P3_PROJECT/work/part2/part2-formal-v1"
cp -a part3/work/. "$P3_PROJECT/work/part3/"
cp part2/input_plan.json part2/evaluate_dl3dv.py part2/fetch_weights.py "$P3_PROJECT/work/part2/part2-formal-v1/"
```

On the GPU host, place [env-check](work/env-check/) at `work/env-check` relative to the GPU working directory. Follow its setup and weight verification instructions for the pinned NVIDIA `difix_ref` snapshot. The Part 2 setup provides VGG16 for LPIPS. [NVIDIA Difix3D+ model and paper](https://research.nvidia.com/labs/toronto-ai/difix3d/) · [Part 2 data, source and weight instructions](../README.md#reproduce-part-2)

## Pack and run the three course scenes

The historical replay uses the course split and preprocessed images under `splits/part1` and `data/processed/part1`, the course evaluation cameras under `data/reference/part1`, and the Sparse model plus evaluation archive under `runs/part2/<scene>/{sparse,eval}/<run>`. The source and VGG16 archives for the GPU evaluator go at `work/part2/i3dgs-source-cf4d5b9.tar.gz` and `work/part2/weights/torch/hub/checkpoints/vgg16-397923af.pth`. The formal protocol records the required run IDs and checksums. [Formal protocol](work/formal-v1/protocol.json) · [Pinned i3dgs revision](https://github.com/graphdeco-inria/i3dgs/tree/cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42)

```bash
cd "$P3_PROJECT"
python3.12 -B work/part3/formal-v1/prepare_eval_assets.py
for scene in DL3DV-2 Re10k-1 Waymo-405841; do
  python3.12 -B work/part3/formal-v1/prepare.py "$scene"
done
```

The runbook gives upload, setup, two rounds of Gaussian updates, three evaluations and local audit commands. The raw course data, pretrained weights and scene checkpoints are obtained from their respective sources or kept in the experiment archive. To repeat from a newly generated Part 2 baseline, use new run IDs, bind its archived input and alignment digests in a copy of the formal protocol, and verify R0 against that baseline before running the closed loop. The checked-in protocol and published result tables identify the historical runs. [Three-scene GPU commands](work/formal-v1/README.md) · [End-to-end pilot](work/dl3dv2-pilot/README.md)

## Run the supplementary experiments

Prepare Truck from the official 3DGS input ZIP. The [frozen split](results/stage4-20261205/truck/split.json) records the 60 sparse input views and 32 test filenames. The Truck runbook covers CPU SfM, R0 warmup and two GPU update rounds. The remaining branches use the audited DL3DV-2 formal results. The extension starts from R2 and the two control arms start from R0. The confidence arm trains on the same four pseudo-images as the fixed-weight arm. [Supplementary commands](work/stage4/README.md) · [Protocol](work/stage4/protocol-stage4.json) · [Truck data source](https://www.tanksandtemples.org/download/)

From the data-preparation project root, audit the returned `runs/part3` artifacts with the existing input archive. Build the Stage 4 runtime before its audit if it has yet to be packed.

```bash
cd "$P3_PROJECT"
for run in dl3dv2-formal-20261205-01 re10k1-formal-20261205-01 waymo405841-formal-20261205-01; do
  python3 -B work/part3/formal-v1/verify.py "$run"
done
python3 -B work/part3/stage4/pack_stage4.py --code-only
python3 -B work/part3/stage4/verify_stage4.py full
```

## Result tables

- Required scenes · [rounds](results/formal-v1-20261205/summary.csv) · [per-view](results/formal-v1-20261205/per-view.csv)
- Truck · [rounds](results/stage4-20261205/truck/summary.csv) · [per-view](results/stage4-20261205/truck/per-view.csv) · [metric plot](results/stage4-20261205/truck/metrics.png)
- DL3DV-2 four rounds · [rounds](results/stage4-20261205/dl3dv2-fourround/summary.csv) · [per-view](results/stage4-20261205/dl3dv2-fourround/per-view.csv) · [metric plot](results/stage4-20261205/dl3dv2-fourround/metrics.png)
- Confidence control · [rounds](results/stage4-20261205/dl3dv2-controls/summary.csv) · [per-view](results/stage4-20261205/dl3dv2-controls/per-view.csv) · [weights](results/stage4-20261205/dl3dv2-controls/weights.csv)
- [Paired final differences](results/stage4-20261205/paired-final.csv) · [Final audit](results/audit-summary.json)

This work was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use. Access and use of this work are governed by that agreement. [Waymo dataset terms](https://waymo.com/open/terms/)
