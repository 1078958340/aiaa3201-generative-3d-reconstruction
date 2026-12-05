# DL3DV-2 单场景闭环小试

以下命令沿用归档运行编号。请把 `/path/to/part3-project` 和 `/path/to/part3-gpu` 替换为自己的工作目录。 [项目目录及依赖配置](../../README.md)

运行编号为 `dl3dv2-pilot-20261205-01`。起点是 Part 2 Sparse `run.fwuHtW`，远端复用第一阶段的 `/path/to/part3-gpu`。每次新实验使用新运行编号。

## 配置

- `prepare.py` 对照 Part 2 固定清单、固定测试名单和训练图校验值。上传包使用 Part 2 的四个模型与估计相机文件、8 张已估计位姿的训练 PNG、本小试脚本和配置。
- `hierarchy.ply` 的 29,368 个节点全部为叶节点。按 i3dgs 内部 PLY 的系数优先 RGB 顺序读取 3 阶球谐。以 `exp(log_scale)`、`sigmoid(opacity_logit)` 和归一化 WXYZ 四元数渲染，检查点保留对应的可训练参数。 [归档 i3dgs 源码](https://github.com/graphdeco-inria/i3dgs/tree/cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42) · [gsplat 1.5.3 API](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/rendering.py)
- 估计相机采用 `metadata.json` 的世界到相机变换，并逐项与 COLMAP 导出对照。分辨率为 256×256，焦距为 203.535 px。将 i3dgs 的整数像素中心内参 `cx=cy=127.5` 转为 gsplat 的半整数像素中心内参 `cx=cy=128`。 [gsplat 采样代码](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/cuda/csrc/RasterizeToPixels3DGSFwd.cu#L44-L58)
- 以训练帧 `frame_00032.png` 和 `frame_00062.png` 的相机中心做线性插值，以两者的相机到世界旋转四元数做最短弧 SLERP，插值比例为 0.5。第 1 和第 2 轮共用该机位，参考图取 `frame_00032.png`。
- Difix3D+ 沿用 NVIDIA `difix_ref` 固定快照、FP16、seed 0、单步 timestep 199 和 guidance 0。输入、参考和修复图均须通过 256×256 RGB 检查。更新用 Adam 进行 16 步，每步用一张真实图和同一张修复图，8 张真实图各用两次。两个 RGB L1 损失的权重为 1.0 和 0.2，再除以 1.2。高斯数量和相机固定。 [运行配置](config.json) · [NVIDIA 管线](https://github.com/nv-tlabs/Difix3D/blob/c76edc595586e16732c91ddee82f3a6d83a8a9cc/src/pipeline_difix.py)

## 本机准备和上传

在 Ubuntu WSL 的 `/path/to/part3-project` 执行。打包使用已有 Python 3、NumPy、Pillow 和 OpenCV。修订配置后，给新实验换运行编号，并重新生成上传包和校验文件。

```bash
cd /path/to/part3-project
p3_run=dl3dv2-pilot-20261205-01
python3 -B work/part3/dl3dv2-pilot/prepare.py "$p3_run"
```

成功时打印 `LOCAL_OK`，预检报告写入 `runs/part3/$p3_run/local-inputs.json`。本轮上传包和校验文件已生成，可以在本机 WSL 直接执行以下命令，两份文件会传到远端 `/path/to/part3-gpu/tmp/`。输入当前连接所用的目标和端口，或使用已配置的 SSH 别名。保留这个 WSL 窗口，取回结果时会用到其中的传输参数。

```bash
cd /path/to/part3-project
p3_run=dl3dv2-pilot-20261205-01
p3_pack="tmp/part3/${p3_run}-inputs.tar.gz"
{
  read -rp '当前传输目标（用户名@主机或 SSH 别名） ' p3_host
  read -rp '当前传输端口（SSH 配置已有则直接回车） ' p3_port
  p3_scp=()
  if [[ -n "$p3_port" ]]; then p3_scp=(-P "$p3_port"); fi
  scp "${p3_scp[@]}" "$p3_pack" "$p3_pack.sha256" "${p3_host}:/path/to/part3-gpu/tmp/"
}
```

## 远端第 0 轮

在已登录的远端终端执行。先核验并解开上传包，再从第 0 轮检查点重载参数，渲染两个原训练机位，并对一个原训练机位做一次反传检查。

```bash
(
  set -euo pipefail
  cd /path/to/part3-gpu
  p3_run=dl3dv2-pilot-20261205-01
  (cd tmp && sha256sum -c "${p3_run}-inputs.tar.gz.sha256")
  if [[ ! -d "inputs/$p3_run" ]]; then
    mkdir -p inputs
    p3_unpack=$(mktemp -d "inputs/.${p3_run}.XXXXXX")
    tar -xzf "tmp/${p3_run}-inputs.tar.gz" -C "$p3_unpack"
    mv -T "$p3_unpack" "inputs/$p3_run"
  fi
  bash "inputs/$p3_run/run.sh" "$p3_run" round0
  cat "runs/$p3_run/round0.exit"
  grep '^ROUND0_OK ' "runs/$p3_run/round0.log" | tail -n 1
)
```

成功时退出码为 0，`ROUND0_OK` 附上包含 29,368 个高斯和 8 个相机的摘要，以及两个训练机位的 PSNR。产物在 `runs/$p3_run/round0/`，包括 `checkpoint.npz`、`cameras.json`、`report.json` 和 `training_comparison.png`。回传退出码和 `ROUND0_OK` 一行即可。失败时回传终端上的首个报错。上传成功后可以重新执行整段命令重试。

## 远端第 1 和第 2 轮

第 0 轮通过后，在远端 `/path/to/part3-gpu` 执行。第 1 轮用第 0 轮检查点渲染虚拟机位、修复并更新，保存第 1 轮检查点并从中重渲染两个训练机位。第 2 轮从第 1 轮检查点重新渲染并修复同一虚拟机位。日志记录实际参与渲染的检查点路径和 SHA-256。

```bash
cd /path/to/part3-gpu
p3_run=dl3dv2-pilot-20261205-01
bash "inputs/$p3_run/run.sh" "$p3_run" round1 &&
  bash "inputs/$p3_run/run.sh" "$p3_run" round2
for p3_stage in round1 round2; do
  if [[ -f "runs/$p3_run/$p3_stage.exit" ]]; then
    printf '%s exit ' "$p3_stage"
    cat "runs/$p3_run/$p3_stage.exit"
    grep '^ROUND[12]_OK ' "runs/$p3_run/$p3_stage.log" | tail -n 1
  fi
done
```

成功时两项均退出 0。第 1 轮产物包括 `round1/checkpoint.npz` 和 `round1/training_comparison.png`。两轮各保存 `virtual_raw.png`、`virtual_repaired.png`、`difix_reference.png`、`virtual_alpha.png`、`virtual_comparison.png` 与 `report.json`。第 2 轮另有 `round2/two_round_comparison.png`。回传两条 `ROUND*_OK` 和退出码，失败时回传对应阶段日志的末尾 35 行。

## 取回及本机核验

回到上传时使用的本机 WSL 窗口执行。产物会取回到 `/path/to/part3-project\runs\part3\dl3dv2-pilot-20261205-01\`，与本地预检报告放在同一个目录，并运行本机核验。

```bash
cd /path/to/part3-project
p3_run=dl3dv2-pilot-20261205-01
scp -r "${p3_scp[@]}" "${p3_host}:/path/to/part3-gpu/runs/$p3_run" runs/part3/ &&
  python3 -B work/part3/dl3dv2-pilot/verify.py "runs/part3/$p3_run"
```

本机关联两份检查点中的参数哈希、父检查点哈希和两轮生成报告，核对实际 PNG 尺寸并复算图像差异和训练损失。可用 `--through round0` 或 `--through round1` 核对已返回的前几个阶段。验收两轮全套证据时应打印 `AUDIT_OK dl3dv2-pilot-20261205-01 round2`。
