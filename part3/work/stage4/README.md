# Part 3 第四阶段复跑

以下命令沿用归档运行编号。请把 `/path/to/part3-project` 和 `/path/to/part3-gpu` 替换为自己的工作目录。 [项目目录及依赖配置](../../README.md)

本机项目 /path/to/part3-project，Ubuntu WSL 路径 /path/to/part3-project。远端项目 /path/to/part3-gpu，沿用单张 RTX A6000、正式 torch/gsplat、Difix3D+ 和评测内核。用户执行 SSH、远端作业及文件传输。所有大依赖和数据从本机校验后上传。

| 实验 | 运行编号 | 起点 | 新的轮次 |
|---|---|---|---|
| Truck | truck-formal-20261205-02 | 本机 COLMAP 估计及 2400 步真图预训练 | R0、R1、R2 |
| DL3DV-2 延长 | dl3dv2-fourround-20261205-01 | 正式归档 dl3dv2-formal-20261205-01 的 R2 | R3、R4 |
| DL3DV-2 真图续训 | dl3dv2-real-20261205-01 | 同一正式 R0 | R1、R2 |
| DL3DV-2 可信度加权 | dl3dv2-confidence-20261205-01 | 同一正式 R0 | R1、R2 |
| DL3DV-2 固定补图 | dl3dv2-formal-20261205-01 | 同一正式 R0 | 复用第三阶段 R1、R2 |

固定预算、版本、种子和可信度公式见 [第四阶段配置](protocol-stage4.json) 及 [第三阶段协议](../formal-v1/README.md)。第四阶段打包时在独立目录复用正式训练和评测代码，差异见 [复用入口补丁](formal-stage4.patch)。三个正式运行的历史输入包继续作为复跑来源。

## Truck 数据准备

Truck 来自 3DGS 作者发布的 SfM 数据，包含 251 个文件名连续的 JPEG。按排序后的 0、8、16 等位置固定 32 张测试图，219 张为训练候选。从第一个和最后一个可用训练图之间均匀采样，挑最近的合格训练图，距离相同取较早帧。第一组 40 张在 768×432 上做 COLMAP，只注册 28 张，尝试记录在 runs/part3/truck-formal-20261205-01/local。第二组先冻结 60 张训练候选和同一 32 张测试名单。用原始 JPEG 的 979×546 跑 CPU COLMAP，采用全对匹配与引导匹配、共享 PINHOLE、独立估计焦距。正式分割的注册门槛为 85%，已注册帧与边界间最长允许 14 个源帧，初始化点至少 500。训练仅使用已注册训练图，逐帧记录缺失图；光栅化和 Difix 统一用 768×432。 [3DGS 源数据说明](https://github.com/graphdeco-inria/gaussian-splatting#training) · [Truck 数据集](https://www.tanksandtemples.org/download/) · [PyCOLMAP 3.13.0](https://pypi.org/project/pycolmap/3.13.0/)

作者 ZIP 的 Truck 范围已从其 README 列出的镜像取回，并按作者 ZIP 目录校验每个成员的 CRC。D 盘供复跑的子包在 data/downloads/part3/truck-source.zip。下载原套装时可用作者链接或其 README 列出的镜像。镜像给出的完整 ZIP SHA-256 为 816e62f22a161abbfe841d2a6b10cdf036e297c9fa289b3bfeee9c6ec526d7e1。原套装和本机子包均可作为 freeze 的输入。若复现组装子包，先从作者 ZIP 取含尾记录的 682547759–682628994 字节，命名为 tandt_db.directory；再从镜像取 524654980–682547758 字节，按 16 MiB 分块存为 hf-truck-0.range 至 hf-truck-9.range，使用 truck_source.py 组装并核验。 [3DGS 作者 ZIP](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip) · [作者 README 列出的镜像](https://huggingface.co/camenduru/gaussian-splatting/blob/main/tandt_db.zip)

本机 WSL 使用已有的 NumPy、OpenCV、Pillow 和已校验的 PyCOLMAP 3.13.0 cp310 Linux wheel。以下为新建同协议工作区的复跑入口。已打包目录通过原配置直接核对。

~~~bash
cd /path/to/part3-project
p3_local=runs/part3/truck-formal-20261205-02/local
p3_cache=tmp/part3/stage4
p3_zip=data/downloads/part3/truck-source.zip
p3_wheel=$p3_cache/pycolmap-3.13.0-cp310-cp310-manylinux_2_28_x86_64.whl
printf '%s  %s\n' 40c03735760a97f6e242cb7c6c748aed9314d0425afb8e590f684dbc47581888 "$p3_wheel" | sha256sum -c -
python3 -B -m zipfile -e "$p3_wheel" "$p3_cache/colmap-local"
export PYTHONPATH="$PWD/$p3_cache/colmap-local" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python3 -B work/part3/stage4/truck_prepare.py freeze "$p3_zip" "$p3_local/frozen"
python3 -B work/part3/stage4/truck_prepare.py sfm "$p3_local/frozen" "$p3_local/sfm"
python3 -B work/part3/stage4/truck_bundle.py train "$p3_local"
python3 -B work/part3/stage4/truck_bundle.py eval "$p3_local" "$p3_zip"
python3 -B work/part3/stage4/pack_stage4.py
~~~

初始高斯由 COLMAP 稀疏点生成。用三近邻距离初始化各向同性尺度，相机中心的中位半径归一到 4 个模型单位。R0 用真图预训练 2400 步。R1 和 R2 各做 120 步和两张补图，沿用正式学习率、Difix 和权重。注册真图数量不能整除步数时按固定顺序循环并保留末尾的部分周期。两个补图机位和参考图由已注册训练锚点及初始化点云固定。

评测独立读取作者 COLMAP PINHOLE 和参考位姿，以已注册的训练相机中心计算一次 LO-RANSAC Sim(3)。阈值为参考训练相机中位半径的 10%，种子为 0。60 个注册锚点中有 41 个纳入拟合，另外 19 个估计方向与参考相差约 179.5°。这 19 张图仍属于实际 Sparse 和训练输入。拟合内点的中心 RMSE 为 0.00282 个参考坐标单位，全体训练锚点的 RMSE 为 4.49231。内参按作者相机标定分辨率 1957×1091 缩放至 768×432。沿用 Part 3 整图量化 RGB PSNR、融合 SSIM、LPIPS VGG v0.1 和 70% 覆盖门槛，32 张测试图全计入各轮。作者参考对应 SfM 坐标。

## Truck 首批 GPU 命令

从本机 Ubuntu WSL 上传两个包及校验文件。沿用第三阶段连接。保留此终端以便取回。

~~~bash
cd /path/to/part3-project
p3_remote=/path/to/part3-gpu
p3_run=truck-formal-20261205-02
p3_cache=tmp/part3/stage4
if [[ -z "${p3_host:-}" ]]; then read -rp 'SSH 目标（用户名@主机或别名） ' p3_host; fi
if [[ ! -v p3_port ]]; then read -rp 'SSH 端口（SSH 配置指定则回车） ' p3_port; fi
p3_scp=()
if [[ -n "$p3_port" ]]; then p3_scp=(-P "$p3_port"); fi
scp "${p3_scp[@]}" "$p3_cache/p3-stage4-v1-code.tar.gz"{,.sha256} \
  "$p3_cache/$p3_run-inputs.tar.gz"{,.sha256} "$p3_host:$p3_remote/tmp/"
~~~

在 A6000 远端执行。可在远端 tmux 会话 p3-stage4-truck 中运行。

~~~bash
(
  set -euo pipefail
  cd /path/to/part3-gpu
  p3_run=truck-formal-20261205-02
  p3_unpack() {
    local pack=$1 target=$2 scratch
    (cd tmp && sha256sum -c "$pack.sha256")
    if [[ -d "$target" ]]; then
      tar -xOzf "tmp/$pack" SHA256SUMS | cmp "$target/SHA256SUMS" -
      (cd "$target" && sha256sum --quiet -c SHA256SUMS)
      return
    fi
    mkdir -p -- "$(dirname -- "$target")"
    scratch=$(mktemp -d "${target}.unpack.XXXXXX")
    tar -xzf "tmp/$pack" -C "$scratch"
    (cd "$scratch" && sha256sum --quiet -c SHA256SUMS)
    mv -T -- "$scratch" "$target"
  }
  p3_unpack p3-stage4-v1-code.tar.gz work/part3-stage4-v1
  p3_unpack "$p3_run-inputs.tar.gz" "inputs/$p3_run"
  for p3_phase in setup round0 eval0; do
    bash work/part3-stage4-v1/run.sh "$p3_run" "$p3_phase"
    printf '%s exit=' "$p3_phase"
    cat "runs/$p3_run/$p3_phase.exit"
  done
)
~~~

预期 SETUP_OK、R0_OK、EVAL0_OK 和三个退出码 0。eval0 有 32 行及每张渲染、覆盖图。失败时回传出错阶段及对应日志末尾约 35 行。成功后在原本机 WSL 终端取回。

~~~bash
cd /path/to/part3-project
scp -r "${p3_scp[@]}" "$p3_host:$p3_remote/runs/$p3_run" runs/part3/
python3 -B work/part3/stage4/verify_stage4.py truck --r0-only
~~~

## Truck 后续轮次

在远端串行运行并在原本机 WSL 终端取回整个运行目录。

~~~bash
(
  set -euo pipefail
  cd /path/to/part3-gpu
  p3_run=truck-formal-20261205-02
  for p3_phase in round1 eval1 round2 eval2; do
    bash work/part3-stage4-v1/run.sh "$p3_run" "$p3_phase"
    printf '%s exit=' "$p3_phase"
    cat "runs/$p3_run/$p3_phase.exit"
  done
)
~~~

本机命令。

~~~bash
cd /path/to/part3-project
scp -r "${p3_scp[@]}" "$p3_host:$p3_remote/runs/truck-formal-20261205-02" runs/part3/
python3 -B work/part3/stage4/verify_stage4.py truck
~~~

## DL3DV-2 延长

检查点从第三阶段 R2 分支，目标机位、真实锚点、步数、权重和 39 个测试视角保持一致。在远端串行执行。

~~~bash
(
  set -euo pipefail
  cd /path/to/part3-gpu
  p3_run=dl3dv2-fourround-20261205-01
  for p3_phase in round3 eval3 round4 eval4; do
    bash work/part3-stage4-v1/run.sh "$p3_run" "$p3_phase"
    printf '%s exit=' "$p3_phase"
    cat "runs/$p3_run/$p3_phase.exit"
  done
)
~~~

本机命令。

~~~bash
cd /path/to/part3-project
scp -r "${p3_scp[@]}" "$p3_host:$p3_remote/runs/dl3dv2-fourround-20261205-01" runs/part3/
python3 -B work/part3/stage4/verify_stage4.py extension
~~~

## DL3DV-2 可信度对照

从同一 R0 加载真实训练锚点，沿用 120 步两轮、每轮重置的 Adam 和固定测试。真图组每步只计算真图 RGB L1；固定和可信度两组用字节一致的归档左参考修复监督。可信度组针对同一个归档渲染用右真实锚点再修复，计算两张修复图全图归一化 RGB MAE（记为 d）。每张监督权重为 max(0.02, 0.2 exp(−d/0.08))。该公式衡量修复对参考选择的敏感度，平均补图权重也可能随之下降。可信度分支的第二轮复用固定补图分支的第二轮监督，供控制监督内容的消融。两组在远端串行运行并分别归档。

~~~bash
(
  set -euo pipefail
  cd /path/to/part3-gpu
  for p3_run in dl3dv2-real-20261205-01 dl3dv2-confidence-20261205-01; do
    for p3_phase in round1 eval1 round2 eval2; do
      bash work/part3-stage4-v1/run.sh "$p3_run" "$p3_phase"
      printf '%s %s exit=' "$p3_run" "$p3_phase"
      cat "runs/$p3_run/$p3_phase.exit"
    done
  done
)
~~~

本机命令。

~~~bash
cd /path/to/part3-project
for p3_run in dl3dv2-real-20261205-01 dl3dv2-confidence-20261205-01; do
  scp -r "${p3_scp[@]}" "$p3_host:$p3_remote/runs/$p3_run" runs/part3/ || break
done
python3 -B work/part3/stage4/verify_stage4.py controls
~~~


## 汇总报告素材

在本机 WSL 核验实验后执行以下命令。部分回传时也可生成当前报告素材。

~~~bash
cd /path/to/part3-project
MPLCONFIGDIR="$PWD/tmp/part3/stage4/mpl-cache" python3 -B work/part3/stage4/plot_stage4.py
python3 -B work/part3/stage4/report_stage4.py
~~~

[Part 3 报告素材](../../results/SUMMARY.md)
