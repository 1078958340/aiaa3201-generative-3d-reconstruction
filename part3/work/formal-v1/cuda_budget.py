"""Apply the same single-GPU budget to each formal rendering and training stage."""

import torch


def start_gpu(budget):
    if not torch.cuda.is_available() or torch.cuda.device_count() != budget["devices"]:
        raise RuntimeError("Formal Part 3 requires exactly one visible CUDA GPU")
    name = torch.cuda.get_device_name(0)
    if budget["gpu_model"] not in name:
        raise RuntimeError(f"Expected the accepted GPU ({budget['gpu_model']}), found {name}")
    free, total = torch.cuda.mem_get_info(0)
    free_mib = free // (1024 ** 2)
    if free_mib < budget["min_free_gpu_mib"]:
        raise RuntimeError(f"Need {budget['min_free_gpu_mib']} MiB free on the selected A6000; found {free_mib} MiB")
    cap = budget["max_torch_peak_reserved_gib"] * 1024 ** 3
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total), 0)
    torch.cuda.reset_peak_memory_stats(0)
    print(f"GPU | {name} | {free_mib} MiB free | allocator cap {budget['max_torch_peak_reserved_gib']} GiB")
    return {"name": name, "total_mib": total // (1024 ** 2), "free_mib_at_start": free_mib,
            "torch_version": torch.__version__, "torch_cuda": torch.version.cuda,
            "allocator_cap_gib": budget["max_torch_peak_reserved_gib"]}


def finish_gpu(info):
    torch.cuda.synchronize()
    return {**info, "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)}
