# Part 3 · Closed-loop generative reconstruction

Part 3 uses the reference-guided Difix3D+ model to restore rendered views. The setup script fetches a pinned [NVIDIA difix_ref snapshot](https://huggingface.co/nvidia/difix_ref/tree/d4830559772a5795c9d136302c5b197d6418d3fb) and checks every file against its published digest.

## Prepare the model weights

Run from the repository root on a host that can reach Hugging Face. The download is about 4.8 GiB. Use a writable destination with room for the downloaded files and temporary ranges.

```bash
cd part3
python work/env-check/difix_snapshot.py download cache/difix_ref
python work/env-check/difix_snapshot.py check cache/difix_ref
```

The script uses Python 3 and curl. If the GPU server has limited network access, download and check the snapshot on a local machine, then copy the verified snapshot directory to the server. The three model weight digests are also listed in [difix_weights.sha256](work/env-check/difix_weights.sha256).

## GPU environment and validation

- [Set up the environment and run the CUDA checks](work/env-check/README.md)
- [RTX A6000 validation results](results/env-20261205-01/summary.md)
