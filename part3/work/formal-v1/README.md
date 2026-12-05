# Part 3 三场景正式实验

以下命令沿用归档运行编号。请把 `/path/to/part3-project` 和 `/path/to/part3-gpu` 替换为自己的工作目录。 [项目目录及依赖配置](../../README.md)

D 盘项目根目录为 /path/to/part3-project，WSL 路径为 /path/to/part3-project，A6000 远端路径为 /path/to/part3-gpu。远端登录、运行和传输由用户在终端执行。先核对 DL3DV-2 的 R0，再执行其两轮更新。其余场景各自通过 R0 对照后再更新。

| 场景 | 正式运行编号 | Part 2 Sparse | Part 2 评测 | 真图锚点 | 固定测试图 |
|---|---|---|---|---:|---:|
| DL3DV-2 | dl3dv2-formal-20261205-01 | run.fwuHtW | run.c4cc66il | 8 | 39 |
| Re10k-1 | re10k1-formal-20261205-01 | run.vkT0Uh | run.c7l19u7l | 3 | 23 |
| Waymo-405841 | waymo405841-formal-20261205-01 | run.0XwXaY | run.dnejx4hm | 5 | 25 |

## 固定配置

- R0 直接保存 Part 2 PLY 的原始高斯参数。R1 和 R2 分别从前一轮检查点生成各自的修复监督，再用当轮两张修复图和全部有估计位姿的真图更新。每轮 120 步，每步按固定顺序取一张真图和一张当轮修复图，权重分别为 1.0 和 0.2，使用归一化加权 RGB L1。各轮重置 Adam，沿用小试学习率，固定相机和高斯数量。训练和 Difix 种子均为 0。 [完整配置](protocol.json)
- 按帧号枚举相邻训练锚点，检查两张真实图的 SIFT 几何内点和 R0 高斯中心的共视比例。先选两项均达到阈值的候选，再优先最长帧间隔。间隔相同时优先分散机位，再比较内点数。机位取相机中心直线中点和最短弧旋转中点，参考图为前一个锚点。两轮保持同一对机位，便于观察从 R1 重载后原始渲染和修复如何变化。下表可通过各场景的本机相机清单查到完整数值。结论只覆盖所测试的数据，其中 Waymo 的估计锚点截止于第 41 帧。
- Difix3D+ 固定 NVIDIA difix_ref 快照，FP16，单步 timestep 199，guidance 0。DL3DV-2 和 Re10k-1 使用 256×256，Waymo 使用 960×640。修复和新视角渲染均保存原尺寸和逐图元数据。生成图统一权重，可信度对照安排在第四阶段。
- 按原 Part 2 的 Sim(3)、参考相机、分辨率和 i3dgs 栅格化内核评测三个检查点。PSNR、同尺寸融合 SSIM 和 LPIPS VGG v0.1 对已量化为 8 位的整张 RGB 计算。原始对齐、输入 SHA-256 和固定顺序写入独立评测配置。黑帧、低覆盖帧都进入均值。低覆盖按 i3dgs 贡献掩码中有高斯贡献的像素低于 70% 标记。可恢复的无效渲染写入黑色回退图并计分，同时保存错误原因。
- R0 对逐幅归档的 Sparse 原图和分数核验。每图最大容差为 8 位 RGB MAE 0.25、PSNR 0.05 dB、SSIM 0.002、LPIPS 0.002。还核对逐帧黑图身份以及非有限渲染状态。配置、评测数据和检查点校验都通过后，才可以执行更新。
- 预算为一张 RTX A6000 串行运行，训练和评测启动前至少 22 GiB 空闲，PyTorch 分配器预算 20 GiB。每个 GPU 阶段限时 30 分钟，首次评测依赖编译限时 45 分钟。首次需编译归档中的 i3dgs 栅格化和 fused SSIM。LPIPS 0.1.4 和 SciPy 1.15.3 来自已校验的发行文件，VGG16 直接复用 D 盘归档权重。 [LPIPS 发行文件](https://pypi.org/project/lpips/0.1.4/) · [SciPy 发行文件](https://pypi.org/project/scipy/1.15.3/)

| 场景 | v01 锚点（参考图 → 后锚点） | SIFT 内点 / 共视比例 | v02 锚点（参考图 → 后锚点） | SIFT 内点 / 共视比例 |
|---|---|---:|---|---:|
| DL3DV-2 | 92 → 212 | 31 / 0.878 | 2 → 32 | 47 / 0.967 |
| Re10k-1 | 1 → 143 | 17 / 1.000 | 143 → 238 | 23 / 0.989 |
| Waymo-405841 | 1 → 11 | 406 / 0.998 | 31 → 41 | 49 / 0.726 |

## 第一批 · DL3DV-2 的 R0

### 本机 WSL 上传

在 /path/to/part3-project 执行。输入上一阶段的连接目标和端口。已有 SSH 别名可按原方式连接，端口提示下回车即可。保留此终端供后续取回。

~~~bash
cd /path/to/part3-project
p3_run=dl3dv2-formal-20261205-01
p3_remote=/path/to/part3-gpu
p3_inputs="tmp/part3/${p3_run}-inputs.tar.gz"
p3_assets=tmp/part3/formal-v1-eval-assets.tar.gz
p3_vgg=work/part2/weights/torch/hub/checkpoints/vgg16-397923af.pth
read -rp '当前 SSH 目标（用户名@主机或 SSH 别名） ' p3_host
read -rp '当前 SSH 端口（已由 SSH 配置指定则回车） ' p3_port
p3_scp=()
if [[ -n "$p3_port" ]]; then p3_scp=(-P "$p3_port"); fi
scp "${p3_scp[@]}" "$p3_inputs" "$p3_inputs.sha256" \
    "$p3_assets" "$p3_assets.sha256" "$p3_vgg" "${p3_host}:$p3_remote/tmp/"
~~~

评测依赖包约 36 MiB，VGG16 约 528 MiB，仅首次上传。若前一阶段已将同一 VGG16 SHA-256 的文件放在远端 weights/torch/hub/checkpoints 目录，可从这条 scp 命令省去 "$p3_vgg" 参数。

### 远端建立和评测 R0

进入已验收的 A6000 远端。可先在远端执行 tmux new-session -A -s p3-formal-dl3dv2，再粘贴整段。此批包含环境扩展、R0 导入和 R0 测试。

~~~bash
(
  set -euo pipefail
  cd /path/to/part3-gpu
  p3_run=dl3dv2-formal-20261205-01
  (cd tmp && sha256sum -c "${p3_run}-inputs.tar.gz.sha256")
  if [[ ! -d "inputs/$p3_run" ]]; then
    mkdir -p inputs
    p3_unpack=$(mktemp -d "inputs/.${p3_run}.XXXXXX")
    tar -xzf "tmp/${p3_run}-inputs.tar.gz" -C "$p3_unpack"
    (cd "$p3_unpack" && sha256sum --quiet -c SHA256SUMS)
    mv -T -- "$p3_unpack" "inputs/$p3_run"
  fi
  for p3_phase in setup round0 eval0; do
    bash "inputs/$p3_run/run.sh" "$p3_run" "$p3_phase"
    printf '%s exit=' "$p3_phase"
    cat "runs/$p3_run/$p3_phase.exit"
  done
  grep -hE '^(R0_OK|PART2_MATCH|EVAL0_OK) ' "runs/$p3_run/"{round0,eval0}.log | tail -n 3
)
~~~

预期三个退出码均为 0，R0 含 29,368 个高斯、8 张锚点。eval0 处理 39 张测试图，基线门禁打印 PART2_MATCH passed。远端 runs/dl3dv2-formal-20261205-01 内保存 setup.log、round0/checkpoint.npz、round0/cameras.json、eval0/per-view.csv、eval0/vs-part2.csv、eval0/render/、eval0/coverage/ 及各阶段报告和退出码。失败时回传失败阶段退出行和对应日志末尾约 35 行。

### 取回并核验 R0

回到上传时的本机 WSL 终端。取回阶段文件会与本机预检目录合并。验收只需回传 PART2_MATCH、EVAL0_OK、AUDIT_OK 三行。

~~~bash
cd /path/to/part3-project
scp -r "${p3_scp[@]}" "${p3_host}:$p3_remote/runs/$p3_run" runs/part3/ &&
  python3 -B work/part3/formal-v1/verify.py "$p3_run" --through eval0
~~~

本机核验复算逐图 PSNR，检查测试名单、黑帧、覆盖图、对照偏差和检查点的归档来源。通过后在 results/part3/ 对应运行目录写入 R0 的逐图表、汇总和 audit.json。

## 后续批次

DL3DV-2 的 R0 核验通过后，在远端 /path/to/part3-gpu 执行两轮真实更新，再评测 R1 和 R2。在评测前固定两轮训练产物和相同的预算。

~~~bash
(
  set -euo pipefail
  cd /path/to/part3-gpu
  p3_run=dl3dv2-formal-20261205-01
  for p3_phase in round1 round2 eval1 eval2; do
    bash "inputs/$p3_run/run.sh" "$p3_run" "$p3_phase"
    printf '%s exit=' "$p3_phase"
    cat "runs/$p3_run/$p3_phase.exit"
  done
)
~~~

round1 和 round2 各输出 checkpoint.npz、cameras.json、training.csv、report.json、generation.png 及每个补图机位的参考图、修复前后和重载更新模型后的渲染。eval1 和 eval2 输出对应的 per-view.csv、render、coverage 及汇总报告。每批回传各阶段的 _OK 行和退出码，失败时回传对应日志末尾约 35 行。

Re10k-1 和 Waymo-405841 分别将首批命令中的 p3_run 替换为上表运行编号。上传该场景的两个输入包文件即可。已经编译的评测依赖和 VGG16 会重用。各场景先进行 setup、round0 和 eval0。R0 核验通过后才执行 round1、round2、eval1 和 eval2。

每场景收齐后，在本机 /path/to/part3-project 取回相应的完整运行目录并使用默认终态核验。

~~~bash
scp -r "${p3_scp[@]}" "${p3_host}:$p3_remote/runs/$p3_run" runs/part3/ &&
  python3 -B work/part3/formal-v1/verify.py "$p3_run"
~~~

核验确认两轮均更新了高斯，R2 使用 R1 检查点，逐图表没有丢帧。results/part3/ 对应运行目录提供 summary.csv、per-view.csv、examples.csv、same-view.png、generation-r1.png、generation-r2.png 和 audit.json。逐图表保留全部固定测试行，样图将参考图与 R0、R1、R2 放在同一机位下比较。

## 第三批 · Re10k-1 和 Waymo-405841

DL3DV-2 两轮完成并通过本机核验后，在之前上传使用的 WSL 终端执行。评测依赖和 VGG16 沿用远端已验收的文件。

~~~bash
cd /path/to/part3-project
p3_runs=(re10k1-formal-20261205-01 waymo405841-formal-20261205-01)
p3_uploads=()
for p3_run in "${p3_runs[@]}"; do
  p3_pack="tmp/part3/${p3_run}-inputs.tar.gz"
  p3_uploads+=("$p3_pack" "$p3_pack.sha256")
done
scp "${p3_scp[@]}" "${p3_uploads[@]}" "${p3_host}:/path/to/part3-gpu/tmp/"
~~~

在已登录的远端 /path/to/part3-gpu 串行运行。每场景先核对 R0，再更新两轮和评测。任一场景失败时保留其日志，继续运行另一个场景。

~~~bash
(
  cd /path/to/part3-gpu || exit
  p3_failed=0
  for p3_run in re10k1-formal-20261205-01 waymo405841-formal-20261205-01; do
    if ! bash -euo pipefail -s -- "$p3_run" <<'P3_RUN'
p3_run=$1
(cd tmp && sha256sum -c "${p3_run}-inputs.tar.gz.sha256")
if [[ ! -d "inputs/$p3_run" ]]; then
  mkdir -p inputs
  p3_unpack=$(mktemp -d "inputs/.${p3_run}.XXXXXX")
  tar -xzf "tmp/${p3_run}-inputs.tar.gz" -C "$p3_unpack"
  (cd "$p3_unpack" && sha256sum --quiet -c SHA256SUMS)
  mv -T -- "$p3_unpack" "inputs/$p3_run"
fi
for p3_phase in setup round0 eval0 round1 round2 eval1 eval2; do
  if bash "inputs/$p3_run/run.sh" "$p3_run" "$p3_phase"; then
    printf '%s %s exit=' "$p3_run" "$p3_phase"
    cat "runs/$p3_run/$p3_phase.exit"
  else
    p3_status=$?
    printf '%s %s exit=%s；日志 runs/%s/%s.log\n' "$p3_run" "$p3_phase" "$p3_status" "$p3_run" "$p3_phase" >&2
    exit "$p3_status"
  fi
done
P3_RUN
    then
      p3_failed=1
    fi
  done
  exit "$p3_failed"
)
~~~

两个运行目录各包含 3 份检查点、2 轮补图和训练日志、3 轮完整测试渲染与逐图表。Re10k-1 每轮 23 张，Waymo-405841 每轮 25 张。成功时回本机 WSL 取回。

~~~bash
cd /path/to/part3-project
for p3_run in re10k1-formal-20261205-01 waymo405841-formal-20261205-01; do
  scp -r "${p3_scp[@]}" "${p3_host}:/path/to/part3-gpu/runs/$p3_run" runs/part3/
done
~~~

取回后可在本机直接核验。每个运行的预期标记为 AUDIT_OK 和 full。若某场景失败，回传该阶段的退出行和日志末尾约 35 行。

## 已验收结果

三场景的两轮正式结果和证据索引已归档。 [第三阶段交接](../../results/formal-v1-20261205/summary.csv)
