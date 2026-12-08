## vLLM Architecture Map — A/B Regression Pipeline

For OpenShift manifests, prerequisites, and cluster dry-run results, see the
[deployment guide](deploy/README.md).

### Pipeline Steps
```
1. bench     → A/B benchmark metrics (TTFT, TPOT, throughput)
2. nsys      → A/B nsys kernel profiling
3. classify  → ab_regression.py: tag each kernel as kernel_b or regression
4. profile   → profile_serve.py + profiler_to_diagram.py → model_execution.json
               also saves recorder.json (walk_model hooks: shapes, strides, dtypes)
5. enrich    → match kernels to modules, extract dispatch chains, detect layout ops
6. ncu       → NCU on B-specific kernels (requires sudo)
```

### Report Structure (ab_regression_report.json)

Each regression kernel gets these fields:

| Field | Source | Description |
|-------|--------|-------------|
| `kernel` / `kernel_full` | nsys diff | Short and full kernel name |
| `category` | classify | `kernel_b` (B-only) or `regression` (shared) |
| `action` | enrich + NCU | `optimize`, `fuse`, `change_signature`, `fix_dispatch`, `pending`, `skip_ncu` |
| `target` | action mapping | `optimizer`, `kernel_gen`, or `integration` |
| `suggestion` | action mapping | One-line actionable text |
| `parent_op_b` | model_execution | ATen op that launches the kernel (e.g. `vllm::moe_forward`) |
| `module` | model_execution | vLLM module path (e.g. `Qwen3MoeForCausalLM...MoERunner`) |
| `dispatch` | model_execution | Full dispatch chain: ops before kernel launch with shapes and durations |
| `shapes` / `dtypes` | model_execution | Input tensor shapes and dtypes |
| `layout_ops` | enrich | Layout ops found in dispatch (e.g. `aten::permute`, `aten::copy_`) |
| `layout_cost_us` | enrich | Total CPU time of layout ops in dispatch chain |
| `ncu` | NCU profiling | `memory_throughput_pct`, `compute_throughput_pct`, `occupancy`, `bottleneck` |
| `recommendation` | NCU + enrich | Specific optimization recommendation |

### Action → Target Mapping

| Action | Target Agent | When |
|--------|-------------|------|
| `optimize` | optimizer | NCU shows memory/compute bound kernel |
| `fuse` | kernel_gen | NCU shows latency-bound (tiny kernel) |
| `change_signature` | kernel_gen | Dispatch chain has layout ops (permute, copy_) before kernel |
| `fix_dispatch` | integration | Unnecessary copies, casts, or routing in dispatch |
| `pending` | — | B-unique kernel, awaiting NCU profiling |
| `skip_ncu` | — | Shared regression, not an NCU target |

### Data Files

| File | Produced by | Contains |
|------|------------|----------|
| `model_execution.json` | profiler_to_diagram.py | Module tree, op→kernel mapping, dispatch chains, shapes |
| `recorder.json` | profile_serve.py (walk_model hooks) | Per-module invocations with tensor shapes, strides, dtypes |
| `kernel_diff_all.json` | ab_nsys.py | Raw nsys kernel diff between A and B |
| `ab_regression_report.json` | run_ab_regression.py | Final enriched report with all fields above |

**Note:** `recorder.json` captures full stride/shape data for every module, but stride_flow
is not yet connected to the report. The module name bridge between PyTorch paths
(`model.layers.0.mlp`) and class paths (`Qwen3MoeForCausalLM...MoERunner`) is TODO.

### Example: Real Report Entries

**change_signature** — MoE kernel with layout ops in dispatch chain:
```json
{
  "kernel": "kernel_cutlass_kernel_flashinferfused_moe...MoEDynamicKernel...",
  "ms_a": 0.0,
  "ms_b": 242.56,
  "delta_ms": 242.56,
  "category": "kernel_b",
  "action": "change_signature",
  "target": "kernel_gen",
  "suggestion": "Accept original input layout to eliminate dispatch ops.",
  "parent_op_b": "vllm::moe_forward",
  "module": "Qwen3MoeForCausalLM.Qwen3MoeDecoderLayer.Qwen3MoeSparseMoeBlock.MoERunner",
  "layout_ops": ["aten::copy_", "aten::permute"],
  "layout_cost_us": 23.7,
  "dispatch": [
    {"op": "aten::permute", "dur_us": 1.9, "dims": "[1536,1024,128]"},
    {"op": "aten::permute", "dur_us": 1.4, "dims": "[2048,384,128]"},
    {"op": "aten::copy_",   "dur_us": 20.4, "dims": "[1024,2048]"}
  ]
}
```
Reading: the MoE kernel gets its inputs permuted then copied before launch.
If the kernel accepted the original layout, those 3 ops (23.7us CPU × 48 layers) disappear.

**fuse** — tiny kernel, latency-bound:
```json
{
  "kernel": "vllm::rms_norm_kernel<...>",
  "ms_b": 29.87,
  "delta_ms": 29.87,
  "category": "kernel_b",
  "action": "fuse",
  "target": "kernel_gen",
  "suggestion": "Fuse with neighboring ops to amortize launch overhead.",
  "ncu": {
    "compute_throughput_pct": 3.15,
    "memory_throughput_pct": 2.79,
    "achieved_occupancy_pct": 5.62,
    "bottleneck": "latency"
  },
  "recommendation": "Latency-bound: compute=3.15%, memory=2.79%, occupancy=5.62%. Tiny kernel — fuse with neighboring ops."
}
```
Reading: kernel doesn't saturate anything — too small to run alone. Fuse with adjacent ops.

**optimize** — memory-bound kernel:
```json
{
  "kernel": "kernel_cutlass_kernel_flashinfer...DenseGemmKernel...",
  "ms_b": 44.43,
  "delta_ms": 44.43,
  "category": "kernel_b",
  "action": "optimize",
  "target": "optimizer",
  "suggestion": "Optimize kernel using NCU roofline — see recommendation.",
  "ncu": {
    "memory_throughput_pct": 26.04,
    "l1_throughput_pct": 57.6,
    "compute_throughput_pct": 9.82,
    "achieved_occupancy_pct": 17.7,
    "bottleneck": "memory"
  },
  "recommendation": "Memory-bound at 26.04% DRAM throughput. Low bandwidth utilization — check coalescing and alignment. L1 at 57.6% — data is L1-cached, optimize for cache reuse. Occupancy 17.7% — register pressure or small block size limits memory latency hiding."
}
```
Reading: memory-bound but only using 26% bandwidth with 17.7% occupancy. Optimization target.

### Running the Pipeline

#### Docker (API mode)
```
# Build
cd ~/vllm_arch_map/agents/vllm_arch_map
sudo docker build -f Containerfile.nvidia -t arch-map-api .

# Run
sudo docker run -d --rm \
  --name arch-map-api \
  --user 0 \
  --runtime nvidia \
  --gpus '"device=3"' \
  --ipc=host \
  --cap-add=SYS_ADMIN \
  -p 8080:8080 \
  -v ~/vllm_arch_map/out:/work/out \
  -v ~/vllm_arch_map/vllm_arch_map:/opt/vllm_arch_map/vllm_arch_map \
  -v ~/.cache/huggingface:/work/.cache/huggingface \
  -e HF_HOME=/work/.cache/huggingface \
  arch-map-api

# Submit
curl -s -X POST localhost:8080/jobs/ab-regression \
  -H 'Content-Type: application/json' \
  -d '{}' | python3 -m json.tool

# Monitor
curl -s localhost:8080/jobs/<job_id> | python3 -m json.tool
watch -n 5 'curl -s localhost:8080/jobs/<job_id>/logs?tail=20'
```

#### Direct (CLI mode)
```
python run_ab_regression.py \
    --model nvidia/Qwen3-30B-A3B-NVFP4 \
    --config-a "cutlass: --linear-backend cutlass" \
    --config-b "b12x: --linear-backend flashinfer_b12x --moe-backend flashinfer_b12x --enforce-eager" \
    --common-flags "--trust-remote-code --gpu-memory-utilization 0.8" \
    --workload "prefill:1024,1,50" \
    --ncu \
    -o traces/ab/
```
