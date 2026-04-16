# BaB GPU Performance Summary

Date: 2026-04-13

## Goal

Make `method=gnn` in `bab_gpu/` fully GPU-native and faster than `bab/` by removing CPU-GPU churn and making the heuristic GPU-friendly.

## Why It Was Slower Before

Initial GPU versions were slower for two main reasons:

1. The heuristic path (`GW + 1-opt`) was not GPU-friendly:
- many small sequential operations,
- repeated kernel launches,
- synchronization-heavy control flow.

2. Extra overhead in per-node graph-build code:
- repeated creation of static tensors in `_build_gnn_batch_from_pp`,
- unnecessary data movement calls in the hot path.

This made `bab_gpu` spend much more time in heuristic/bound evaluation even when model forward time was already near parity.

## Root Cause and Fixes

### 1) Fully GPU-native batched heuristic (major fix)

File: `bab_gpu/heuristic.py`

- Removed CPU fallback path.
- Implemented batched GPU GW sampling:
  - generate all hyperplanes at once on CUDA,
  - evaluate all candidate scores in batch.
- Implemented `mc_1opt_batch`:
  - local search update done in batched tensor form,
  - avoids per-sample Python overhead.
- Batched objective evaluation (`_evaluate_solutions_batch`) to pick best candidate in one pass.

Result: heuristic time dropped from dominant bottleneck to below CPU baseline.

### 2) Reduce per-node graph-build overhead

File: `bab_gpu/bounding.py`

- Removed redundant `.to(device)` in the hot forward path when tensors are already on target CUDA device.
- Reconstructed Laplacian/adjacency directly from `pp.L` on CUDA.
- Added per-`(device, n)` template cache for static tensors used in graph build:
  - `c2v_idx`, `c2v_value`, `flip_tensor`, `first_order_batch`.

Result: less allocation/churn during each node evaluation.

### 3) Better timing instrumentation to verify bottlenecks

File: `bab/benchmark_gnn_vs_bab_gpu.py`

- Added fine-grained timers for heuristic internals including:
  - `mc_1opt_batch`,
  - batch evaluation stage.
- Kept CUDA synchronization around timed sections so timings reflect actual GPU work.

## Benchmark Evidence

From `bab_outputs/bab_benchmark/` summaries:

| Run | `wall ratio` (gpu/bab) | `heuristic ratio` (gpu/bab) | status mismatches |
|---|---:|---:|---:|
| `1776041836` | `3.303` | `10.344` | `6` |
| `1776063845` | `1.439` | `1.984` | `2` |
| `1776092878` | `0.740` | `0.274` | `1` |

Latest run (`1776092878`) key means:

- `bab_gnn wall_time_sec_mean`: `231.57`
- `bab_gpu_gnn wall_time_sec_mean`: `170.63`
- `bab_gnn heuristic mean`: `93.79`
- `bab_gpu heuristic mean`: `25.26`

So `bab_gpu` is now faster overall and much faster in heuristic time.

## Why It Works Now

- The biggest bottleneck was the heuristic implementation style, not the GNN forward.
- By turning heuristic sampling/local-search/evaluation into batched CUDA tensor ops, GPU parallelism is now actually used.
- Removing CPU fallback and reducing graph-build overhead removed transfer/churn penalties from the hot path.

## Remaining Gap

Latest data still shows `time_build_gnn_batch_sec` is somewhat higher on GPU than CPU.  
This is now the main remaining optimization target if further speedup is needed.
