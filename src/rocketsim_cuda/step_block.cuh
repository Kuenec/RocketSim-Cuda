#pragma once

#include <cstdint>

#include "rocketsim_cuda/convert.hpp"
#include "rsc/sim/arena.hpp"

namespace rsc {

struct ArenaRows {
  unsigned char *base;
  uint32_t row_bytes;

  __host__ __device__ __forceinline__ unsigned char *row(uint32_t i) const {
    return base + static_cast<size_t>(i) * row_bytes;
  }

  __device__ __forceinline__ Arena &operator[](uint32_t i) const {
    return *reinterpret_cast<Arena *>(row(i));
  }
};

struct QueuedControls {
  const rocketsim_cuda::CarControls *rows;
  uint32_t cars_per_arena;
  uint32_t after_ticks;
};

__device__ __forceinline__ void step_arena_block(
    const ArenaStatic *__restrict__ st, ArenaRows arenas, StepScratch *scratch,
    uint32_t num_arenas, uint32_t lanes_per_arena, uint32_t ticks,
    QueuedControls queued, uint32_t block, uint32_t slot, uint32_t block_mask) {
  uint32_t thread = block * blockDim.x + threadIdx.x;
  uint32_t i = thread / lanes_per_arena;
  uint32_t live = __ballot_sync(block_mask, i < num_arenas);
  if (i >= num_arenas) {
    return;
  }
  uint32_t team_lane = threadIdx.x % 32;
  uint32_t slot_thread = slot * blockDim.x + threadIdx.x;
  LaneGroup lanes{thread % lanes_per_arena,
                  lanes_per_arena,
                  live,
                  team_lane,
                  static_cast<uint32_t>(__popc(live)),
                  scratch + (slot_thread - team_lane) / lanes_per_arena};
  Arena &a = arenas[i];
  if (lanes.leader()) {
    a.counters = ArenaEventCounters{};
  }
  for (uint32_t t = 0;; ++t) {
    if (queued.rows && t == queued.after_ticks) {
      const rocketsim_cuda::CarControls *rows =
          queued.rows + static_cast<size_t>(i) * queued.cars_per_arena;
      for (uint32_t c = lanes.lane; c < queued.cars_per_arena;
           c += lanes.size) {
        a.cars[c].state.controls =
            rocketsim_cuda::convert::to_internal(rows[c]);
      }
      lanes.barrier();
    }
    if (t == ticks) {
      break;
    }
    arena_step_tick(*st, a, scratch[slot_thread / lanes_per_arena], lanes);
  }
}

__global__ void persistent_step_kernel(
    const ArenaStatic *__restrict__ st, ArenaRows arenas, StepScratch *scratch,
    uint32_t num_arenas, uint32_t lanes_per_arena, uint32_t ticks,
    QueuedControls queued, uint32_t blocks, const uint32_t *block_order,
    uint32_t *block_cycles, uint32_t *next_block);
}
