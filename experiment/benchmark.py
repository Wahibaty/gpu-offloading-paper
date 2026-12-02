"""
GPU offloading benchmark: when does a GPU beat the CPU for small CNN inference?

What this script does (in plain words):
  For each model (MobileNetV3-Small, ResNet-18, ResNet-50) and each batch size
  (1, 2, 4, ... 256) it measures:
    * CPU time  : run the model on the CPU.
    * GPU times : (1) H2D  = copy the input images from CPU memory to GPU memory
                  (2) compute = run the model on the GPU
                  (3) D2H  = copy the answers (logits) back to the CPU
                  total = H2D + compute + D2H   (this is what Gregg & Hazelwood ask for)
  Each setting is warmed up first, then timed many times. We save every single
  repetition to a CSV file so nothing is hidden.

How to run:
  On Google Colab (Runtime -> Change runtime type -> GPU):
      !python benchmark.py --out results_colab.csv
  On a machine without a GPU it only measures the CPU (useful for testing).

Timing notes:
  * GPU calls are "asynchronous": Python gets control back before the GPU is done.
    So we use torch.cuda.Event timers and call synchronize() before reading them.
  * Inputs are random tensors of the right shape (3x224x224, float32). The values
    of the pixels do not change how long a CNN takes; only the shape matters.
    (Planned for the final paper: a short accuracy check of the pretrained models
    on real Imagenette images, to show the models work correctly.)
  * Input copies use normal (pageable) CPU memory by default, which is what a
    simple PyTorch program does. --pinned uses pinned memory (faster copies).
  * If a batch does not fit in GPU memory, that GPU point is skipped (no rows in
    the CSV) and written to <out>.skipped.txt, and the run goes on. This happens
    on GPUs with little memory (e.g. 4 GB) for ResNet-50 at large batches.
"""

import argparse
import csv
import os
import platform
import statistics
import time

import torch
import torchvision.models as tvm

MODELS = {
    "mobilenet_v3_small": tvm.mobilenet_v3_small,
    "resnet18": tvm.resnet18,
    "resnet50": tvm.resnet50,
}


def build_model(name, pretrained):
    if pretrained:
        weights = {
            "mobilenet_v3_small": tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
            "resnet18": tvm.ResNet18_Weights.IMAGENET1K_V1,
            "resnet50": tvm.ResNet50_Weights.IMAGENET1K_V1,
        }[name]
        model = MODELS[name](weights=weights)
    else:
        model = MODELS[name](weights=None)  # same layers, random weights: same speed
    return model.eval()


def time_cpu(model, x, warmup, reps):
    """Run the model on the CPU and return a list of times in milliseconds."""
    times = []
    with torch.inference_mode():
        for i in range(warmup + reps):
            t0 = time.perf_counter()
            model(x)
            t1 = time.perf_counter()
            if i >= warmup:
                times.append((t1 - t0) * 1e3)
    return times


def time_gpu(model, x_cpu, warmup, reps):
    """Copy in, compute, copy out on the GPU. Returns a list of (h2d, compute, d2h, total) in ms."""
    dev = torch.device("cuda")
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    rows = []
    with torch.inference_mode():
        for i in range(warmup + reps):
            torch.cuda.synchronize()
            wall0 = time.perf_counter()
            ev[0].record()
            x_gpu = x_cpu.to(dev, non_blocking=False)   # (1) host -> device copy
            ev[1].record()
            y_gpu = model(x_gpu)                        # (2) compute on GPU
            ev[2].record()
            y_cpu = y_gpu.to("cpu")                     # (3) device -> host copy
            ev[3].record()
            torch.cuda.synchronize()
            wall1 = time.perf_counter()
            if i >= warmup:
                h2d = ev[0].elapsed_time(ev[1])
                comp = ev[1].elapsed_time(ev[2])
                d2h = ev[2].elapsed_time(ev[3])
                # wall-clock total also includes Python / framework time that GPU events cannot see
                rows.append((h2d, comp, d2h, (wall1 - wall0) * 1e3))
            del x_gpu, y_gpu, y_cpu
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--batches", nargs="+", type=int,
                   default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--cpu-reps", type=int, default=None,
                   help="fewer reps on CPU for big batches (CPU is slow); default = --reps")
    p.add_argument("--threads", type=int, default=None, help="CPU threads (default: PyTorch default)")
    p.add_argument("--pretrained", action="store_true", help="download ImageNet weights")
    p.add_argument("--pinned", action="store_true", help="use pinned CPU memory for inputs")
    p.add_argument("--no-cpu", action="store_true")
    p.add_argument("--out", default="results.csv")
    a = p.parse_args()

    if a.threads:
        torch.set_num_threads(a.threads)
    has_gpu = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_gpu else "none"
    gpu_mem_gb = (torch.cuda.get_device_properties(0).total_memory / 2**30) if has_gpu else 0
    info = dict(
        torch=torch.__version__, cpu=platform.processor() or platform.machine(),
        cpu_threads=torch.get_num_threads(), gpu=gpu_name,
        gpu_mem_gb=round(gpu_mem_gb, 2), pinned=a.pinned,
    )
    print("Environment:", info)

    fields = ["model", "batch", "device", "rep", "h2d_ms", "compute_ms", "d2h_ms",
              "total_ms", "in_bytes", "out_bytes", "gpu", "cpu_threads", "torch", "pinned"]
    new = not os.path.exists(a.out)
    f = open(a.out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=fields)
    if new:
        w.writeheader()
    skipped_path = a.out + ".skipped.txt"

    for name in a.models:
        model = build_model(name, a.pretrained)
        for b in a.batches:
            x = torch.randn(b, 3, 224, 224)
            if a.pinned and has_gpu:
                x = x.pin_memory()
            in_bytes = x.numel() * x.element_size()
            out_bytes = b * 1000 * 4  # 1000 ImageNet classes, float32
            base = dict(model=name, batch=b, in_bytes=in_bytes, out_bytes=out_bytes,
                        gpu=gpu_name, cpu_threads=info["cpu_threads"],
                        torch=torch.__version__, pinned=a.pinned)

            if not a.no_cpu:
                reps = a.cpu_reps or a.reps
                warm = min(a.warmup, 3) if b >= 64 else a.warmup
                ts = time_cpu(model, x, warm, reps)
                for r, t in enumerate(ts):
                    w.writerow({**base, "device": "cpu", "rep": r, "h2d_ms": 0,
                                "compute_ms": t, "d2h_ms": 0, "total_ms": t})
                print(f"{name:20s} b={b:4d} CPU median {statistics.median(ts):9.2f} ms")

            if has_gpu:
                model_gpu = model.to("cuda")
                try:
                    rows = time_gpu(model_gpu, x, a.warmup, a.reps)
                except torch.cuda.OutOfMemoryError:
                    # The batch does not fit in GPU memory: skip this GPU point, keep going.
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    msg = f"{name} batch={b}: GPU out of memory ({gpu_name}, {gpu_mem_gb:.1f} GB)"
                    print(f"{name:20s} b={b:4d} GPU SKIPPED: out of memory")
                    with open(skipped_path, "a") as sf:
                        sf.write(msg + "\n")
                    rows = []
                for r, (h, c, d, tot) in enumerate(rows):
                    w.writerow({**base, "device": "gpu", "rep": r, "h2d_ms": h,
                                "compute_ms": c, "d2h_ms": d, "total_ms": tot})
                if rows:
                    med = statistics.median([r[3] for r in rows])
                    medh = statistics.median([r[0] for r in rows])
                    print(f"{name:20s} b={b:4d} GPU median total {med:9.2f} ms (H2D {medh:.2f} ms)")
                model = model_gpu.to("cpu")
                torch.cuda.empty_cache()
            f.flush()
    f.close()
    print("Saved", a.out)
    if os.path.exists(skipped_path):
        print("Some GPU points did not fit in memory; see", skipped_path)


if __name__ == "__main__":
    main()
