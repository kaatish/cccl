# Segmented sort capacity partition: optimizations on top of the merged branch

Review notes only; drop this file before merging.

The baseline is `origin/draft/segmented-sort-capacity-partition` at `a91ea0d021`. It has the squashed port,
Anika's SortOrder, review, MSVC and clang-tidy fixes, and the merge with main. The commits after it on this branch are:

| Commit | Change | B200 end-to-end time vs previous (uint32 / double) |
|---|---|---|
| Size the tiny walk tile from the number of segments | O1 | 0.90x / 0.92x |
| Fold the bin prefix into the scatter and launch one wave of sort blocks | O2 | 0.75x / 0.72x |
| Load one-thread tiny segments without a warp exchange | direct load | 0.98x / 0.985x |

Together the three take about 0.66x of the baseline's time for both key types.

## How it was measured

- 21 SuiteSparse graphs (row lengths as segments), `uint32` and `double` keys, out of place.
- Each data point is the median of 50 calls timed with CUDA events, end to end through
  `segmented_sort_lrb::dispatch`, including its overflow readback and stream sync. Every output is checked against
  `cub::DeviceSegmentedSort`.
- Each variant is built from a `git archive` snapshot of its commit with nvcc 13.1, `-O3 -arch=sm_100`.
- Three rounds ran in parallel on three idle B200 GPUs of one node. Within a round, all variants run back to back
  on each graph and key type, so drift affects them equally. No power-brake or thermal slowdown was reported before or
  after.
- Noise floor: comparing the same binary across rounds, geomeans differ by at most 1%; single graphs by up to 1.06–1.09x.
- Only B200 was measured for these versions; H100 was not.

## O1: size the walk tile from the number of segments

- Before: every walk thread visited 4 segments, regardless of input size. Below about a million segments the walk
  launched less than two waves of blocks and left most SMs idle.
- Now: `segments_per_thread` is a runtime kernel argument. Dispatch halves it from 4 to 2 to 1 while the grid would be
  short of `tiny_walk_constants::min_waves` (2) waves of resident blocks, computed from occupancy and SM count. The
  shared queues stay sized for the maximum of 4.
- Result: 0.90x / 0.92x, with 11 / 14 of 21 graphs faster in every round.
- Known regression: amazon0601 with `double` keys is 1.08x slower at this step. After O2 it is 0.72x of the baseline.
- Tests: the walk kernel test runs at 4, 2 and 1 segments per thread. A new dispatch test uses 2000, 700k and 3M
  segments, which select all three tile sizes.

## O2: fold the bin prefix into the scatter and launch one wave of sort blocks

- Before: a separate kernel scanned the bin counts into offsets, and the warp and small sort kernels always launched
  `sm_count * 128` blocks, most of which found no work.
- Now: `compact_scatter_kernel` scans the counts itself with `BlockScan`, and block 0 writes the offsets and the end
  sentinel. The memset already clears the offsets, so they are correct when nothing is deferred. The scan and the early
  exit use `min(deferred_count, max_deferred)` to match the walk's `max_deferred` guard.
- Sort grids are one resident wave, `sm_count * min(occupancy, grid_size_multiplier)`. The kernels already stride over
  their work.
- Result: 0.75x / 0.72x of O1, with 20 / 21 of 21 graphs faster in every round.
- Tests: the scatter test checks the offsets the scatter writes, and that each bin's cursor ends at its count.

## Direct load for one-thread logical warps

- The tiny sorter loaded one-thread logical warps with `WARP_LOAD_TRANSPOSE`: a store to shared memory, a warp sync, and
  a load back. With one thread, blocked and striped arrangements are identical, so this was pure overhead. It now uses
  `WARP_LOAD_DIRECT`; two- and four-thread logical warps still transpose, for coalescing.
- Result: 0.979–0.985x (uint32) and 0.982–0.988x (double) per round. The gain is largest on graphs with many very short
  rows: ecology1 0.81x, europe_osm 0.89x / 0.94x, G3_circuit 0.96x / 0.975x. The worst single graph is imagesensor
  `uint32` at 1.035x, inside the single-graph noise floor.

## Tried and not kept

### O4: full-warp sync in the merge rounds

- What it did: a `BlockMergeSortStrategy` whose merge rounds call `__syncwarp()` on the full warp instead of each
  logical warp's mask. Logical warps without a segment sort a full zero tile, so every lane reaches every sync. It needed
  a usage contract: a segment must fill more than half of a multi-thread logical warp, checked with asserts.
- Before the merge it gave 0.958x / 0.977x on B200. On the merged branch it is within noise: 0.995–1.004 per round,
  and still neutral on top of the direct load (0.996–1.013). It is not worth the contract, so it was dropped.

### Removing the runtime convergence checks behind the `max_deferred` guard

- Observation: the walk kernel still contains `MATCH.ANY` / `REDUX.OR` / `VOTEU` sequences at the tiny sorter's
  `__syncwarp(member_mask)` calls. Before the merge there were none.
- Cause, found by elimination: the `if (deferred_idx < max_deferred)` branch around the bin-count atomic. With that
  branch the compiler can no longer prove the warp converged at the later syncs, so it checks at run time. Restoring
  `LOAD_LDG`, restoring the `__syncwarp()` calls in `sort_segment`, or using the pre-merge `sort_segment` body verbatim
  did not change it. Removing the guard (unsafe, reference only) did.
- Branch-free rewrites of the guard remove every `MATCH.ANY` but are slower:

  | Rewrite | vs the guard (uint32 / double) |
  |---|---|
  | `atomicAdd(&bin, fits)` | 1.01–1.025x / 1.01–1.02x |
  | `atomicAdd(&bin[fits ? b : spare], 1u)` | 1.015x / 1.02–1.03x |
  | no guard at all | 1.015x / 1.006–1.013x |

  The worst graph is G3_circuit `uint32` at 1.15x. The first rewrite also loses the warp-aggregated
  `ATOMS.POPC.INC`, because the addend is no longer a constant, but the other two keep it and are just as slow.
- Why, from Nsight Compute on the G3_circuit walk kernel: without the runtime check the kernel executes 4% fewer
  instructions but takes 14% longer. Cycles per issued instruction go from 14.8 to 18.1, and branch-resolving stalls
  from 0.19 to 4.0. When convergence is proven, the compiler emits a real `WARPSYNC` with a register mask in the
  one-thread exchange, and 18.7% of stall samples land on the instruction after it. The runtime check instead takes a
  fast path that skips the `WARPSYNC`. Inferred: on SM100 a register-mask `WARPSYNC` costs more than the check that
  avoids it.
- Conclusion: the guard stays as written. The cheaper fix was to remove that exchange, which is the direct-load commit.

## Correctness

- The LRB test passed after O1 and O2 on B200 (SM100).
- At the old O4 tip, which was O2 plus O4: the four `segmented_sort_keys` binaries passed on B200, and the LRB test was
  clean under memcheck, racecheck, synccheck and initcheck.
- On the final tip, with the direct load, the LRB test passes on H200 (SM90 build, 22 cases, 76,854 assertions). It is
  clean there under racecheck, synccheck and memcheck. The final tip has not been run on B200.
