#pragma once

#include <cstdint>

#include "rsc/bullet/world_types.hpp"
#include "rsc/math/shared.hpp"

namespace rsc {

inline constexpr uint16_t k_sweep_handle_mask = 0xfffe;
inline constexpr uint16_t k_sweep_sentinel = 0xffff;

struct QuantizedAabb {
  uint16_t min[3];
  uint16_t max[3];
};

RS_HDI float sweep_world_half_extent() { return u32_to_f32(0x4623d6f6u); }

RS_HDI int32_t x86_cvtt_f32_to_i32(float x) {
  if (!(x > -2147483904.0f && x < 2147483648.0f)) {
    return INT32_MIN;
  }
  return static_cast<int32_t>(x);
}

RS_HD void sweep_quantize_point(Vec3A point, uint16_t is_max, uint16_t *out) {
  float half = sweep_world_half_extent();
  Vec3A world_min = Vec3A::splat(-half);
  float quant = static_cast<float>(k_sweep_sentinel) / (half - -half);
  Vec3A scaled = (point - world_min) * Vec3A::splat(quant);
  Vec3A clamped = Vec3A::select(
      scaled.cmpge(Vec3A::zero()),
      scaled.min(Vec3A::splat(static_cast<float>(k_sweep_sentinel))),
      Vec3A::zero());
  for (int i = 0; i < 3; ++i) {
    uint16_t q = static_cast<uint16_t>(static_cast<int32_t>(clamped[i]));
    out[i] = static_cast<uint16_t>((q & k_sweep_handle_mask) | is_max);
  }
}

RS_HDI bool proxies_need_collision(const BroadphaseProxy &p0,
                                   const BroadphaseProxy &p1) {
  return (p0.collision_filter_group & p1.collision_filter_mask) != 0 &&
         (p1.collision_filter_group & p0.collision_filter_mask) != 0;
}

RS_HDI bool proxy_is_static(const BroadphaseProxy &p) {
  return (p.collision_filter_group & k_group_static) != 0;
}

RS_HDI uint32_t proxy_dynamic_pair_order(const BroadphaseProxy &p,
                                         uint16_t handle) {
  return (static_cast<uint32_t>(p.pair_order) << 16) | handle;
}

RS_HDI bool pair_first(const BroadphaseProxy &p0, uint16_t handle0,
                       const BroadphaseProxy &p1, uint16_t handle1) {
  if (proxy_is_static(p0) || proxy_is_static(p1)) {
    return handle0 <= handle1;
  }
  return proxy_dynamic_pair_order(p0, handle0) <=
         proxy_dynamic_pair_order(p1, handle1);
}

RS_HD BroadphasePair oriented_pair(const World &w, uint16_t handle_a,
                                   uint16_t handle_b) {
  if (pair_first(w.proxy(handle_a), handle_a, w.proxy(handle_b), handle_b)) {
    return {handle_a, handle_b};
  }
  return {handle_b, handle_a};
}

RS_HD int find_pair(const ArenaPhysics &a, uint16_t first, uint16_t second) {
  for (uint32_t i = 0; i < a.num_pairs; ++i) {
    if (a.pairs[i].proxy0 == first && a.pairs[i].proxy1 == second) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

RS_HD void pair_cache_add(World &w, uint16_t handle_a, uint16_t handle_b) {
  if (handle_a <= w.num_static() && handle_b <= w.num_static()) {
    return;
  }
  if (!proxies_need_collision(w.proxy(handle_a), w.proxy(handle_b))) {
    return;
  }
  BroadphasePair pair = oriented_pair(w, handle_a, handle_b);
  if (find_pair(*w.a, pair.proxy0, pair.proxy1) >= 0) {
    return;
  }
  if (w.a->num_pairs >= static_cast<uint32_t>(k_max_pairs)) {
    w.flag_error(k_error_pairs_overflow);
    return;
  }
  w.a->pairs[w.a->num_pairs++] = pair;
}

RS_HD void pair_cache_restore_order(ArenaPhysics &a, const uint8_t *source) {
  uint32_t placed[k_max_pairs / 32] = {};
  for (uint32_t start = 0; start < a.num_pairs; ++start) {
    if ((placed[start / 32] >> (start % 32) & 1u) != 0) {
      continue;
    }
    BroadphasePair first = a.pairs[start];
    uint32_t slot = start;
    while (source[slot] != start) {
      a.pairs[slot] = a.pairs[source[slot]];
      placed[slot / 32] |= 1u << (slot % 32);
      slot = source[slot];
    }
    a.pairs[slot] = first;
    placed[slot / 32] |= 1u << (slot % 32);
  }
}

RS_HD void pair_cache_reorient(World &w) {
  ArenaPhysics &a = *w.a;
  for (uint32_t i = 0; i < a.num_pairs; ++i) {
    a.pairs[i] = oriented_pair(w, a.pairs[i].proxy0, a.pairs[i].proxy1);
  }
}

RS_HD void dispatcher_release_manifold(World &w, uint32_t body0,
                                       uint32_t body1);

RS_HD void pair_cache_remove(World &w, uint16_t handle_a, uint16_t handle_b) {
  BroadphasePair pair = oriented_pair(w, handle_a, handle_b);
  int index = find_pair(*w.a, pair.proxy0, pair.proxy1);
  if (index < 0) {
    return;
  }
  ArenaPhysics &a = *w.a;
  BroadphasePair removed = a.pairs[index];
  uint32_t last = a.num_pairs - 1;
  if (static_cast<uint32_t>(index) != last) {
    BroadphasePair tmp = a.pairs[index];
    a.pairs[index] = a.pairs[last];
    a.pairs[last] = tmp;
  }
  a.num_pairs -= 1;
  dispatcher_release_manifold(w, w.proxy(removed.proxy0).client_obj_idx,
                              w.proxy(removed.proxy1).client_obj_idx);
}

RS_HD void pair_cache_remove_provisional(ArenaPhysics &a, uint32_t index) {
  for (uint32_t i = index + 1; i < a.num_pairs; ++i) {
    a.pairs[i - 1] = a.pairs[i];
  }
  a.num_pairs -= 1;
}

RS_HD uint8_t overlapped_plane_bits(const StaticWorldData &s,
                                    const uint16_t *min, const uint16_t *max) {
  const PlaneBounds &planes = s.planes;
#if defined(__SSE2__) && !defined(__CUDACC__)
  __m128i apart = _mm_setzero_si128();
  for (int axis = 0; axis < 3; ++axis) {
    __m128i plane_min =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(planes.min[axis]));
    __m128i plane_max =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(planes.max[axis]));
    __m128i body_min = _mm_set1_epi16(static_cast<int16_t>(min[axis]));
    __m128i body_max = _mm_set1_epi16(static_cast<int16_t>(max[axis]));
    apart =
        _mm_or_si128(apart, _mm_or_si128(_mm_subs_epu16(body_min, plane_max),
                                         _mm_subs_epu16(plane_min, body_max)));
  }
  __m128i overlapped = _mm_cmpeq_epi16(apart, _mm_setzero_si128());
  uint32_t bits = static_cast<uint32_t>(
      _mm_movemask_epi8(_mm_packs_epi16(overlapped, _mm_setzero_si128())));
  return static_cast<uint8_t>(bits & ((1u << s.num_planes) - 1u));
#else
  uint32_t bits = 0;
  for (uint32_t p = 0; p < s.num_planes; ++p) {
    bool overlapped =
        min[0] <= planes.max[0][p] && planes.min[0][p] <= max[0] &&
        min[1] <= planes.max[1][p] && planes.min[1][p] <= max[1] &&
        min[2] <= planes.max[2][p] && planes.min[2][p] <= max[2];
    bits |= static_cast<uint32_t>(overlapped) << p;
  }
  return static_cast<uint8_t>(bits);
#endif
}

struct PlanePairs {
  uint8_t present[k_max_dyn_bodies];
  uint8_t retained[k_max_dyn_bodies];
};

RS_HD PlanePairs sweep_plane_pairs(const World &w) {
  const StaticWorldData &s = *w.s;
  const ArenaPhysics &a = *w.a;
  PlanePairs planes = {};
  if (s.num_planes == 0) {
    return planes;
  }
  for (uint32_t i = 0; i < a.num_pairs; ++i) {
    BroadphasePair pair = a.pairs[i];
    if (pair.proxy0 <= s.num_static_bodies &&
        pair.proxy1 > s.num_static_bodies) {
      planes.present[pair.proxy1 - s.num_static_bodies - 1] |=
          s.plane_bit_by_body[w.proxy(pair.proxy0).client_obj_idx];
    }
  }
  for (uint32_t m = 0; m < a.num_manifolds; ++m) {
    uint32_t body0 = manifold_key_body0(a.manifold_keys[m]);
    uint32_t body1 = manifold_key_body1(a.manifold_keys[m]);
    if (body0 < s.num_static_bodies && body1 >= s.num_static_bodies) {
      planes.retained[body1 - s.num_static_bodies] |=
          s.plane_bit_by_body[body0];
    } else if (body1 < s.num_static_bodies && body0 >= s.num_static_bodies) {
      planes.retained[body0 - s.num_static_bodies] |=
          s.plane_bit_by_body[body1];
    }
  }
  return planes;
}

RS_HD void sweep_reconcile_plane_pairs(World &w, const PlanePairs &planes,
                                       const uint8_t *overlapped_planes) {
  const StaticWorldData &s = *w.s;
  ArenaPhysics &a = *w.a;
  for (uint32_t i = 0; i < a.num_dyn_bodies; ++i) {
    uint16_t handle = static_cast<uint16_t>(a.dyn_bodies[i].broadphase_handle);
    uint32_t held = planes.present[handle - s.num_static_bodies - 1];
    uint32_t retained = planes.retained[i];
    uint32_t overlapped = overlapped_planes[i];
    for (uint32_t stale = (overlapped ^ held) | (retained & ~overlapped);
         stale != 0; stale &= stale - 1) {
      uint32_t p = lowest_set_bit(stale);
      uint16_t plane_handle = s.planes.handle[p];
      bool has_pair = (held >> p) & 1u;
      bool has_manifold = ((retained >> p) & 1u) != 0;
      if ((overlapped >> p) & 1u) {
        pair_cache_add(w, handle, plane_handle);
      } else if (has_pair && has_manifold) {
        pair_cache_remove(w, handle, plane_handle);
      } else if (has_pair) {
        pair_cache_remove_provisional(
            a, static_cast<uint32_t>(find_pair(a, plane_handle, handle)));
      } else {
        dispatcher_release_manifold(w, a.dyn_bodies[i].world_array_idx,
                                    w.proxy(plane_handle).client_obj_idx);
      }
    }
  }
}

RS_HD bool sweep_test_overlap_2d(const ArenaPhysics &a, uint16_t ha,
                                 uint16_t hb, int axis) {
  int axis1 = (1 << axis) & 3;
  int axis2 = (1 << axis1) & 3;
  const HandleEdges &ea = a.handle_edges[ha];
  const HandleEdges &eb = a.handle_edges[hb];
  return !(ea.max[axis1] < eb.min[axis1] || eb.max[axis1] < ea.min[axis1] ||
           ea.max[axis2] < eb.min[axis2] || eb.max[axis2] < ea.min[axis2]);
}

RS_HDI bool edge_is_max(SweepEdge e) { return (e.pos & 1) != 0; }

RS_HD void sweep_sort_min_down(World &w, int axis, uint16_t edge,
                               bool update_overlaps) {
  ArenaPhysics &a = *w.a;
  int index = edge;
  uint16_t moving = a.edges[axis][index].handle;
  while (index > 0 && a.edges[axis][index].pos < a.edges[axis][index - 1].pos) {
    SweepEdge prev = a.edges[axis][index - 1];
    if (edge_is_max(prev)) {
      if (update_overlaps &&
          sweep_test_overlap_2d(a, moving, prev.handle, axis)) {
        pair_cache_add(w, moving, prev.handle);
      }
      a.handle_edges[prev.handle].max[axis] =
          static_cast<uint16_t>(a.handle_edges[prev.handle].max[axis] + 1);
    } else {
      a.handle_edges[prev.handle].min[axis] =
          static_cast<uint16_t>(a.handle_edges[prev.handle].min[axis] + 1);
    }
    a.handle_edges[moving].min[axis] =
        static_cast<uint16_t>(a.handle_edges[moving].min[axis] - 1);
    SweepEdge tmp = a.edges[axis][index];
    a.edges[axis][index] = a.edges[axis][index - 1];
    a.edges[axis][index - 1] = tmp;
    --index;
  }
}

RS_HD void sweep_sort_max_up(World &w, int axis, uint16_t edge,
                             bool update_overlaps) {
  ArenaPhysics &a = *w.a;
  int index = edge;
  uint16_t moving = a.edges[axis][index].handle;
  int len = a.num_edges;
  while (index + 1 < len && a.edges[axis][index + 1].handle != 0 &&
         a.edges[axis][index].pos >= a.edges[axis][index + 1].pos) {
    SweepEdge next = a.edges[axis][index + 1];
    if (!edge_is_max(next)) {
      if (update_overlaps &&
          sweep_test_overlap_2d(a, moving, next.handle, axis)) {
        pair_cache_add(w, moving, next.handle);
      }
      a.handle_edges[next.handle].min[axis] =
          static_cast<uint16_t>(a.handle_edges[next.handle].min[axis] - 1);
    } else {
      a.handle_edges[next.handle].max[axis] =
          static_cast<uint16_t>(a.handle_edges[next.handle].max[axis] - 1);
    }
    a.handle_edges[moving].max[axis] =
        static_cast<uint16_t>(a.handle_edges[moving].max[axis] + 1);
    SweepEdge tmp = a.edges[axis][index];
    a.edges[axis][index] = a.edges[axis][index + 1];
    a.edges[axis][index + 1] = tmp;
    ++index;
  }
}

RS_HD void sweep_sort_min_up(World &w, int axis, uint16_t edge,
                             bool update_overlaps) {
  ArenaPhysics &a = *w.a;
  int index = edge;
  uint16_t moving = a.edges[axis][index].handle;
  int len = a.num_edges;
  while (index + 1 < len && a.edges[axis][index + 1].handle != 0 &&
         a.edges[axis][index].pos >= a.edges[axis][index + 1].pos) {
    SweepEdge next = a.edges[axis][index + 1];
    if (edge_is_max(next)) {
      if (update_overlaps &&
          sweep_test_overlap_2d(a, moving, next.handle, axis)) {
        pair_cache_remove(w, moving, next.handle);
      }
      a.handle_edges[next.handle].max[axis] =
          static_cast<uint16_t>(a.handle_edges[next.handle].max[axis] - 1);
    } else {
      a.handle_edges[next.handle].min[axis] =
          static_cast<uint16_t>(a.handle_edges[next.handle].min[axis] - 1);
    }
    a.handle_edges[moving].min[axis] =
        static_cast<uint16_t>(a.handle_edges[moving].min[axis] + 1);
    SweepEdge tmp = a.edges[axis][index];
    a.edges[axis][index] = a.edges[axis][index + 1];
    a.edges[axis][index + 1] = tmp;
    ++index;
  }
}

RS_HD void sweep_sort_max_down(World &w, int axis, uint16_t edge,
                               bool update_overlaps) {
  ArenaPhysics &a = *w.a;
  int index = edge;
  uint16_t moving = a.edges[axis][index].handle;
  while (index > 0 && a.edges[axis][index].pos < a.edges[axis][index - 1].pos) {
    SweepEdge prev = a.edges[axis][index - 1];
    if (!edge_is_max(prev)) {
      if (update_overlaps &&
          sweep_test_overlap_2d(a, moving, prev.handle, axis)) {
        pair_cache_remove(w, moving, prev.handle);
      }
      a.handle_edges[prev.handle].min[axis] =
          static_cast<uint16_t>(a.handle_edges[prev.handle].min[axis] + 1);
    } else {
      a.handle_edges[prev.handle].max[axis] =
          static_cast<uint16_t>(a.handle_edges[prev.handle].max[axis] + 1);
    }
    a.handle_edges[moving].max[axis] =
        static_cast<uint16_t>(a.handle_edges[moving].max[axis] - 1);
    SweepEdge tmp = a.edges[axis][index];
    a.edges[axis][index] = a.edges[axis][index - 1];
    a.edges[axis][index - 1] = tmp;
    --index;
  }
}

RS_HDI bool sweep_edge_in_order(const SweepEdge *edges, uint16_t edge) {
  uint16_t pos = edges[edge].pos;
  SweepEdge next = edges[edge + 1];
  return edges[edge - 1].pos <= pos && (pos < next.pos || next.handle == 0);
}

RS_HOST_NOINLINE RS_HD void sweep_sort_axis(World &w, int axis,
                                            uint16_t min_edge,
                                            uint16_t max_edge, int32_t dmin,
                                            int32_t dmax) {
  if (dmin < 0) {
    sweep_sort_min_down(w, axis, min_edge, true);
  }
  if (dmax > 0) {
    sweep_sort_max_up(w, axis, max_edge, true);
  }
  if (dmin > 0) {
    sweep_sort_min_up(w, axis, min_edge, true);
  }
  if (dmax < 0) {
    sweep_sort_max_down(w, axis, max_edge, true);
  }
}

RS_HDI bool sweep_update_axis(World &w, int axis, uint16_t handle,
                              const QuantizedAabb &held,
                              const QuantizedAabb &bounds) {
  int32_t dmin = static_cast<int32_t>(bounds.min[axis]) -
                 static_cast<int32_t>(held.min[axis]);
  int32_t dmax = static_cast<int32_t>(bounds.max[axis]) -
                 static_cast<int32_t>(held.max[axis]);
  if (dmin == 0 && dmax == 0) {
    return false;
  }
  ArenaPhysics &a = *w.a;
  SweepEdge *edges = a.edges[axis];
  uint16_t min_edge = a.handle_edges[handle].min[axis];
  uint16_t max_edge = a.handle_edges[handle].max[axis];
  edges[min_edge].pos = bounds.min[axis];
  edges[max_edge].pos = bounds.max[axis];
  if (sweep_edge_in_order(edges, min_edge) &&
      sweep_edge_in_order(edges, max_edge)) {
    return false;
  }
  sweep_sort_axis(w, axis, min_edge, max_edge, dmin, dmax);
  return true;
}

RS_HD QuantizedAabb sweep_quantize_aabb(const Aabb &aabb) {
  QuantizedAabb bounds;
  sweep_quantize_point(aabb.min, 0, bounds.min);
  sweep_quantize_point(aabb.max, 1, bounds.max);
  return bounds;
}

RS_HD QuantizedAabb sweep_held_bounds(const ArenaPhysics &a, uint16_t handle) {
  const HandleEdges &handle_edges = a.handle_edges[handle];
  QuantizedAabb held;
  for (int axis = 0; axis < 3; ++axis) {
    held.min[axis] = a.edges[axis][handle_edges.min[axis]].pos;
    held.max[axis] = a.edges[axis][handle_edges.max[axis]].pos;
  }
  return held;
}

RS_HD bool sweep_set_bounds(World &w, uint16_t handle,
                            const QuantizedAabb &held,
                            const QuantizedAabb &bounds) {
  bool sorted = sweep_update_axis(w, 0, handle, held, bounds);
  sorted |= sweep_update_axis(w, 1, handle, held, bounds);
  sorted |= sweep_update_axis(w, 2, handle, held, bounds);
  return sorted;
}

RS_HD void sweep_add_handle_edges(World &w, uint16_t handle, Aabb aabb) {
  ArenaPhysics &a = *w.a;
  uint16_t qmin[3];
  uint16_t qmax[3];
  sweep_quantize_point(aabb.min, 0, qmin);
  sweep_quantize_point(aabb.max, 1, qmax);
  uint16_t limit = static_cast<uint16_t>(a.num_handles * 2);
  a.handle_edges[handle] = HandleEdges{};
  for (int axis = 0; axis < 3; ++axis) {
    a.handle_edges[0].max[axis] =
        static_cast<uint16_t>(a.handle_edges[0].max[axis] + 2);
    a.edges[axis][limit + 1] = a.edges[axis][limit - 1];
    a.edges[axis][limit - 1] = {qmin[axis], handle};
    a.edges[axis][limit] = {qmax[axis], handle};
    a.handle_edges[handle].min[axis] = static_cast<uint16_t>(limit - 1);
    a.handle_edges[handle].max[axis] = limit;
  }
  a.num_edges = static_cast<uint16_t>(limit + 2);
  for (int axis = 0; axis < 3; ++axis) {
    bool update = axis == 2;
    sweep_sort_min_down(w, axis, a.handle_edges[handle].min[axis], update);
    sweep_sort_max_down(w, axis, a.handle_edges[handle].max[axis], update);
  }
}

RS_HDI uint32_t grid_cell_index(const StaticWorldData &s, const uint32_t *idx) {
  return idx[0] * s.num_cells[1] * s.num_cells[2] + idx[1] * s.num_cells[2] +
         idx[2];
}

RS_HD void grid_cell_indices(const StaticWorldData &s, Vec3A pos,
                             uint32_t *out) {
  Vec3A f = (pos - s.grid_min) / s.cell_size;
  for (int i = 0; i < 3; ++i) {
    int32_t v = x86_cvtt_f32_to_i32(f[i]);
    if (v < 0) {
      v = 0;
    }
    uint32_t u = static_cast<uint32_t>(v);
    uint32_t max = s.num_cells[i] - 1;
    out[i] = u < max ? u : max;
  }
}

RS_HD void grid_update_dynamic(World &w, uint16_t handle, Vec3A min) {
  BroadphaseProxy &p = w.dyn_proxy(handle);
  uint32_t idx[3];
  grid_cell_indices(*w.s, min, idx);
  uint32_t new_idx = grid_cell_index(*w.s, idx);
  if (new_idx != p.cell_idx) {
    p.cell_idx = new_idx;
    p.indices[0] = idx[0];
    p.indices[1] = idx[1];
    p.indices[2] = idx[2];
    p.stamp = w.a->next_stamp++;
  }
}

RS_HD bool grid_dyn_in_cell(const BroadphaseProxy &p, const uint32_t *cell) {
  for (int i = 0; i < 3; ++i) {
    uint32_t lo = p.indices[i] > 0 ? p.indices[i] - 1 : 0;
    uint32_t hi = p.indices[i] + 1;
    if (cell[i] < lo || cell[i] > hi) {
      return false;
    }
  }
  return true;
}

}
