"""Where does GPU memory go? Allocated memory after loading, after applying a variant, after a 1080p request, and
which weight storages are shared, for the HF baseline vs our runtime.

    python profiling/mem_probe.py [--variant fused_gemv_pf_vfused]
"""

import argparse
import gc
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lfm2opt.model import build_inputs, load  # noqa: E402
from lfm2opt.preprocess import GpuImageProcessor  # noqa: E402
from lfm2opt.variants import apply_variant  # noqa: E402
from lfm2opt.workloads import WORKLOADS  # noqa: E402


def gb(x):
    return f"{x / 2**30:.3f} GB"


def storages(net):
    """Distinct CUDA storages behind the model's parameters and buffers, and their total size."""
    seen = {}
    for t in list(net.parameters()) + list(net.buffers()):
        if t.is_cuda and t.numel():
            s = t.untyped_storage()
            seen[s.data_ptr()] = s.nbytes()
    return len(seen), sum(seen.values())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="fused_gemv_pf_vfused")
    ap.add_argument("--like-bench", action="store_true", help="as benchmarks/bench.py: no gc, inference_mode")
    a = ap.parse_args()
    net, processor = load()
    torch.cuda.synchronize()
    print(f"loaded            allocated {gb(torch.cuda.memory_allocated())}  storages {storages(net)[0]} "
          f"= {gb(storages(net)[1])}")
    q = net.model.language_model.layers[0].feed_forward
    print(f"w1 / w3 storage    {q.w1.weight.untyped_storage().data_ptr():#x} / {q.w3.weight.untyped_storage().data_ptr():#x}")
    net = apply_variant(a.variant, net, processor)
    if not a.like_bench:
        gc.collect()
        torch.cuda.empty_cache()
    torch.cuda.synchronize()
    print(f"after {a.variant:<12} allocated {gb(torch.cuda.memory_allocated())}  storages {storages(net)[0]} "
          f"= {gb(storages(net)[1])}")
    dec = getattr(net, "_static_decoder", None)
    if dec is not None and dec.w_13:
        print(f"w1 shares merged  {q.w1.weight.untyped_storage().data_ptr() == dec.w_13[0].untyped_storage().data_ptr()}")
    # who still holds big CUDA tensors that are not the model's parameters?
    params = {t.untyped_storage().data_ptr() for t in net.parameters() if t.is_cuda}
    extra = {}
    for o in gc.get_objects():
        try:
            if torch.is_tensor(o) and o.is_cuda and o.untyped_storage().data_ptr() not in params:
                extra[o.untyped_storage().data_ptr()] = (o.untyped_storage().nbytes(), tuple(o.shape), o.dtype)
        except Exception:
            pass
    big = sorted(extra.values(), key=lambda v: -v[0])
    print(f"non-parameter CUDA storages: {len(big)} = {gb(sum(v[0] for v in big))}; largest:")
    for n, shape, dt in big[:12]:
        print(f"   {gb(n)}  {shape} {dt}")
    proc = GpuImageProcessor.wrap(processor)
    wl = WORKLOADS["img_fhd"]
    inp = build_inputs(proc, wl.image(), wl.prompt)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    net.generate(**inp, max_new_tokens=1, do_sample=False)
    torch.cuda.synchronize()
    print(f"1080p first word  peak {gb(torch.cuda.max_memory_allocated())} (= {gb(base)} resident "
          f"+ {gb(torch.cuda.max_memory_allocated() - base)} for the request)")
    # the benchmark's sequence: every workload x (1, 128) words, warm-ups included; graphs are captured on the way
    # (decode: one per length bucket; vision encoder: one per image shape, on its second use)
    for wl_name in ("text", "img_small", "img_fhd"):
        wl = WORKLOADS[wl_name]
        inp = build_inputs(proc, wl.image(), wl.prompt)
        for n in (1, 128):
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode() if a.like_bench else torch.no_grad():
                for _ in range(3):
                    net.generate(**inp, max_new_tokens=n, min_new_tokens=n, do_sample=False)
            torch.cuda.synchronize()
            print(f"{wl_name:9s} gen {n:<3d}    resident {gb(torch.cuda.memory_allocated())}  "
                  f"peak {gb(torch.cuda.max_memory_allocated())}  reserved {gb(torch.cuda.memory_reserved())}")
    if dec is not None:
        print(f"decode graphs held: {sorted(dec.graphs)}")
    vt = getattr(net.model.vision_tower, "_fused", None) or getattr(net.model, "_fused_vision", None)
    print(f"vision graphs held: {len(getattr(vt, 'graphs', {}) or {})}")


if __name__ == "__main__":
    main()
