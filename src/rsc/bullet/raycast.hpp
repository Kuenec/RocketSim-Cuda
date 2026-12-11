#pragma once

#include <cstdint>

#include "rsc/bullet/broadphase.hpp"
#include "rsc/bullet/gjk.hpp"
#include "rsc/bullet/wheel_ray.hpp"
#include "rsc/bullet/world_types.hpp"
#include "rsc/math/shared.hpp"

namespace rsc {

RS_HDI bool ray_filter_accepts(int ignore_obj_world_idx, uint8_t group,
                               uint8_t mask, const BroadphaseProxy &p) {
  if (ignore_obj_world_idx >= 0 &&
      static_cast<uint32_t>(ignore_obj_world_idx) == p.client_obj_idx) {
    return false;
  }
  return (p.collision_filter_group & mask) != 0 &&
         (group & p.collision_filter_mask) != 0;
}

RS_HDI bool ray_hit_point(Vec3A from, Vec3A to, float hit_fraction,
                          float min_hit_dist_sq, Vec3A &candidate) {
  float s = 1.0f - hit_fraction;
  candidate = s * from + hit_fraction * to;
  return !(min_hit_dist_sq > 0.0f &&
           (candidate - from).length_squared() < min_hit_dist_sq);
}

struct QuadRayResult {
  Vec4 closest_hit_fraction;
  int collision_obj_idx[4];
  int ignore_obj_world_idx;
  uint8_t collision_filter_group;
  uint8_t collision_filter_mask;
  uint8_t active_rays;
  float min_hit_dist_sq;
  const Vec3A *ray_from_world;
  const Vec3A *ray_to_world;
  Vec3A hit_normal_world[4];
  Vec3A hit_point_world[4];

  RS_HD static QuadRayResult make(const Vec3A *from, const Vec3A *to,
                                  int ignore_idx) {
    QuadRayResult r;
    r.closest_hit_fraction = Vec4::splat(1.0f);
    for (int i = 0; i < 4; ++i) {
      r.collision_obj_idx[i] = -1;
      r.hit_normal_world[i] = Vec3A::zero();
      r.hit_point_world[i] = Vec3A::zero();
    }
    r.ignore_obj_world_idx = ignore_idx;
    r.collision_filter_group = k_group_default;
    r.collision_filter_mask = k_group_all;
    r.active_rays = 0xf;
    r.min_hit_dist_sq = 0.0f;
    r.ray_from_world = from;
    r.ray_to_world = to;
    return r;
  }

  RS_HD bool needs_collision(const BroadphaseProxy &p) const {
    return ray_filter_accepts(ignore_obj_world_idx, collision_filter_group,
                              collision_filter_mask, p);
  }

  RS_HD void add_single_result(int obj_idx, Vec3A normal_world,
                               float hit_fraction, int ray_idx) {
    if (hit_fraction >= closest_hit_fraction[ray_idx]) {
      return;
    }
    Vec3A candidate;
    if (!ray_hit_point(ray_from_world[ray_idx], ray_to_world[ray_idx],
                       hit_fraction, min_hit_dist_sq, candidate)) {
      return;
    }
    closest_hit_fraction[ray_idx] = hit_fraction;
    hit_normal_world[ray_idx] = normal_world;
    collision_obj_idx[ray_idx] = obj_idx;
    hit_point_world[ray_idx] = candidate;
  }
};

template <typename Closest, typename Report>
RS_HD void ray_triangle_visit(const TriangleShape &tri, Vec3A from, Vec3A to,
                              Closest closest, Report report) {
  constexpr float unit_edge_tolerance = -0.0001f;
  Vec3A face =
      (tri.points[1] - tri.points[0]).cross(tri.points[2] - tri.points[0]);
  float edge_tolerance = unit_edge_tolerance * face.length_squared();
  float dist = tri.points[0].dot(face);
  float dist_a = face.dot(from) - dist;
  float dist_b = face.dot(to) - dist;
  if (dist_a * dist_b >= 0.0f) {
    return;
  }
  float proj_length = dist_a - dist_b;
  float distance = dist_a / proj_length;
  if (distance >= closest()) {
    return;
  }
  float s = 1.0f - distance;
  Vec3A point = from * s + to * distance;
  Vec3A v0p = tri.points[0] - point;
  Vec3A v1p = tri.points[1] - point;
  Vec3A cp0 = v0p.cross(v1p);
  if (cp0.dot(face) < edge_tolerance) {
    return;
  }
  Vec3A v2p = tri.points[2] - point;
  Vec3A cp1 = v1p.cross(v2p);
  if (cp1.dot(face) < edge_tolerance) {
    return;
  }
  Vec3A cp2 = v2p.cross(v0p);
  if (cp2.dot(face) < edge_tolerance) {
    return;
  }
  if (dist_a <= 0.0f) {
    report(-tri.normal, distance);
  } else {
    report(tri.normal, distance);
  }
}

struct BridgeTriQuadRay {
  const Vec3A *to;
  const Vec3A *from;
  Vec4 hit_fraction;
  const RigidBody *obj;
  int obj_idx;
  QuadRayResult *result;
  const TriangleShape *tris;

  RS_HD void internal_report_hit(Vec3A normal_local, float fraction,
                                 int ray_idx) {
    Vec3A normal_world = obj->world_trans.matrix3 * normal_local;
    result->add_single_result(obj_idx, normal_world, fraction, ray_idx);
  }

  RS_HD void report_hit(Vec3A normal_local, float fraction, int ray_idx) {
    if (fraction >= hit_fraction[ray_idx]) {
      return;
    }
    internal_report_hit(normal_local, fraction, ray_idx);
  }

  RS_HD void process_triangle(const TriangleShape &tri, int ray_idx) {
    ray_triangle_visit(
        tri, from[ray_idx], to[ray_idx],
        [&] { return result->closest_hit_fraction[ray_idx]; },
        [&](Vec3A normal, float distance) {
          internal_report_hit(normal, distance, ray_idx);
        });
  }

  RS_HD void process_node(uint32_t tri_idx, uint32_t mask) {
    uint32_t active = mask & result->active_rays;
    for (int i = 0; i < 4; ++i) {
      if (active & (1u << i)) {
        process_triangle(tris[tri_idx], i);
      }
    }
  }
};

inline constexpr float k_slab_relative_slack = 1e-5f;
inline constexpr float k_slab_absolute_slack = 1e-30f;

RS_HD Aabb single_ray_node_cull(const Aabb &quad_aabb, Vec3A source,
                                Vec3A target) {
  if (!source.is_finite() || !target.is_finite()) {
    return quad_aabb;
  }
  Vec3A slack = (target - source).abs() * k_slab_relative_slack +
                Vec3A::splat(k_slab_absolute_slack);
  Vec3A lo = source.min(target) - slack;
  Vec3A hi = source.max(target) + slack;
  return {lo.max(quad_aabb.min), hi.min(quad_aabb.max)};
}

RS_HD Aabb quad_ray_node_cull(const QuadRayInfo &ray_info,
                              uint8_t active_rays) {
  if (active_rays == 0 || (active_rays & (active_rays - 1)) != 0) {
    return ray_info.aabb;
  }
  int ray = 0;
  while ((active_rays & (1u << ray)) == 0) {
    ++ray;
  }
  return single_ray_node_cull(ray_info.aabb, ray_info.ray_sources[ray],
                              ray_info.ray_targets[ray]);
}

RS_HD void shape_quad_raycast(const World &w, const Shape &shape,
                              BridgeTriQuadRay &cb,
                              const QuadRayInfo &ray_info) {
  switch (shape.kind) {
  case ShapeKind::Compound:
  case ShapeKind::Sphere:
    return;
  case ShapeKind::StaticPlane: {
    const StaticPlaneShape &plane = shape.plane;
    if (plane.has_contact_half_extents ||
        !ray_info.aabb.intersects(plane.aabb_ident_cache)) {
      return;
    }
    const Vec3A *s = ray_info.ray_sources;
    const Vec3A *t = ray_info.ray_targets;
    Vec4 sx{s[0].x, s[1].x, s[2].x, s[3].x};
    Vec4 sy{s[0].y, s[1].y, s[2].y, s[3].y};
    Vec4 sz{s[0].z, s[1].z, s[2].z, s[3].z};
    Vec4 tx{t[0].x, t[1].x, t[2].x, t[3].x};
    Vec4 ty{t[0].y, t[1].y, t[2].y, t[3].y};
    Vec4 tz{t[0].z, t[1].z, t[2].z, t[3].z};
    Vec4 dx = tx - sx;
    Vec4 dy = ty - sy;
    Vec4 dz = tz - sz;
    Vec4 one = Vec4::splat(1.0f);
    Vec4 origins[3] = {sx, sy, sz};
    Vec4 invs[3] = {one / dx, one / dy, one / dz};
    uint32_t ray_mask = QuadRayInfo::intersect_quad_ray_aabb(
        origins, invs, plane.aabb_ident_cache, cb.hit_fraction);
    if (ray_mask == 0) {
      return;
    }
    Vec3A n = plane.ray_normal;
    Vec4 hf;
    uint32_t hit_mask = 0;
    switch (plane.ray_fraction) {
    case PlaneRayFraction::UnitDirection: {
      Vec4 dist = (dx * dx + dy * dy + dz * dz).sqrt();
      Vec4 inv_dist = one / dist;
      Vec4 dirx = dx * inv_dist;
      Vec4 diry = dy * inv_dist;
      Vec4 dirz = dz * inv_dist;
      Vec4 dir_align = dirx * n.x + diry * n.y + dirz * n.z;
      BVec4 align_mask = dir_align.abs().cmpge(Vec4::splat(k_f32_epsilon));
      if (!align_mask.any()) {
        return;
      }
      Vec4 normal_start = sx * n.x + sy * n.y + sz * n.z;
      Vec4 tt = -normal_start / dir_align;
      BVec4 t_mask = tt.cmpge(Vec4::splat(0.0f)) & tt.cmplt(dist);
      hit_mask =
          ray_mask & (align_mask & t_mask).bitmask() & cb.result->active_rays;
      hf = tt / dist;
      break;
    }
    case PlaneRayFraction::PlaneOffset: {
      Vec4 numer = (sy * n.y + sx * n.x) + sz * n.z;
      Vec4 denom = -((dy * n.y + dx * n.x) + dz * n.z);
      Vec4 eps = Vec4::splat(k_f32_epsilon);
      BVec4 valid = eps.cmplt(denom) & eps.cmplt(numer) & numer.cmple(denom);
      hit_mask = ray_mask & valid.bitmask() & cb.result->active_rays;
      hf = numer / denom;
      break;
    }
    }
    if (hit_mask == 0) {
      return;
    }
    for (int i = 0; i < 4; ++i) {
      if (hit_mask & (1u << i)) {
        cb.report_hit(n, hf[i], i);
      }
    }
    return;
  }
  case ShapeKind::TriangleMesh: {
    const MeshView &mesh = w.mesh(shape.mesh);
    cb.tris = mesh.tris;
    mesh.bvh.report_quad_ray_overlapping_node(
        cb, ray_info, quad_ray_node_cull(ray_info, cb.result->active_rays));
    return;
  }
  case ShapeKind::ConvexHull: {
    const ConvexHullShape &hull = shape.hull;
    if (!ray_info.aabb.intersects(hull.local_aabb)) {
      return;
    }
    QuadRayPack pack = ray_info.calc_pos_dir();
    uint32_t mask =
        QuadRayInfo::intersect_quad_ray_aabb(pack.origins, pack.inv_dirs,
                                             hull.local_aabb, cb.hit_fraction) &
        cb.result->active_rays;
    ConvexShape cs = ConvexShape::hull_shape(w.hull_view(hull));
    for (int i = 0; i < 4; ++i) {
      if (!(mask & (1u << i))) {
        continue;
      }
      ConvexCastResult r;
      if (calc_time_of_impact(cs, ray_info.ray_sources[i],
                              ray_info.ray_targets[i], r)) {
        cb.report_hit(r.normal, r.fraction, i);
      }
    }
    return;
  }
  }
}

RS_HD void quad_ray_test_body(const World &w, const Vec3A *ray_from,
                              const Vec3A *ray_to, const RigidBody &co,
                              int obj_idx, QuadRayResult &result) {
  Vec3A from_local[4];
  Vec3A to_local[4];
  if (co.collision_flags & k_flag_identity_transform) {
    for (int i = 0; i < 4; ++i) {
      from_local[i] = ray_from[i];
      to_local[i] = ray_to[i];
    }
  } else if (co.collision_flags & k_flag_no_angular_motion) {
    Vec3A t = co.world_trans.translation;
    for (int i = 0; i < 4; ++i) {
      from_local[i] = ray_from[i] - t;
      to_local[i] = ray_to[i] - t;
    }
  } else {
    Affine3A world_to_co = co.world_trans.ext_transpose();
    for (int i = 0; i < 4; ++i) {
      from_local[i] = world_to_co.transform_point3a(ray_from[i]);
      to_local[i] = world_to_co.transform_point3a(ray_to[i]);
    }
  }
  BridgeTriQuadRay cb{to_local, from_local, result.closest_hit_fraction,
                      &co,      obj_idx,    &result,
                      nullptr};
  shape_quad_raycast(w, co.shape, cb, QuadRayInfo::make(from_local, to_local));
}

struct SoloRayLanes {
  static constexpr uint32_t size = 1;
  static constexpr uint32_t index = 0;

  RS_HDI static constexpr uint32_t ballot(bool pred) { return pred ? 1u : 0u; }
  RS_HDI static uint32_t shfl(uint32_t v, uint32_t) { return v; }
  RS_HDI static Vec3A shfl(Vec3A v, uint32_t) { return v; }
};

struct CarRayLanes {
  static constexpr uint32_t size = 4;
  uint32_t mask;
  uint32_t base;
  uint32_t index;

  RS_HDI uint32_t ballot(bool pred) const {
#ifdef __CUDA_ARCH__
    return __ballot_sync(mask, pred) >> base;
#else
    return pred ? 1u << index : 0u;
#endif
  }
  RS_HDI uint32_t shfl(uint32_t v, uint32_t src) const {
#ifdef __CUDA_ARCH__
    return __shfl_sync(mask, v, static_cast<int>(base + src));
#else
    static_cast<void>(src);
    return v;
#endif
  }
  RS_HDI float shfl(float v, uint32_t src) const {
#ifdef __CUDA_ARCH__
    return __shfl_sync(mask, v, static_cast<int>(base + src));
#else
    static_cast<void>(src);
    return v;
#endif
  }
  RS_HDI Vec3A shfl(Vec3A v, uint32_t src) const {
    return {shfl(v.x, src), shfl(v.y, src), shfl(v.z, src)};
  }
};

struct RayCells {
  uint32_t idxs[4];
  uint32_t coords[4][3];
  uint32_t unique;
};

RS_HD Aabb shfl_aabb(const CarRayLanes &lanes, const Aabb &box, uint32_t src) {
  return {lanes.shfl(box.min, src), lanes.shfl(box.max, src)};
}

RS_HD Aabb ray_aabb_lanes(Vec3A own_from, Vec3A own_to,
                          const CarRayLanes &lanes) {
  Aabb own_segment{own_from.min(own_to), own_from.max(own_to)};
  Aabb ray_aabb = shfl_aabb(lanes, own_segment, 0);
  for (uint32_t i = 1; i < 4; ++i) {
    ray_aabb = ray_aabb.combine(shfl_aabb(lanes, own_segment, i));
  }
  return ray_aabb;
}

RS_HD RayCells ray_cells_lanes(const StaticWorldData &s, Vec3A own_from,
                               const CarRayLanes &lanes) {
  RayCells cells;
  cells.unique = 0;
  uint32_t own[3];
  grid_cell_indices(s, own_from, own);
  for (uint32_t r = 0; r < 4; ++r) {
    for (uint32_t k = 0; k < 3; ++k) {
      cells.coords[r][k] = lanes.shfl(own[k], r);
    }
    cells.idxs[r] = grid_cell_index(s, cells.coords[r]);
    bool found = false;
    for (uint32_t c = 0; c < r; ++c) {
      found = found || cells.idxs[c] == cells.idxs[r];
    }
    if (!found) {
      cells.unique |= 1u << r;
    }
  }
  return cells;
}

RS_HD bool wheel_rays_reach_grid_bodies(const World &w, const Aabb &ray_aabb) {
  const Aabb &open = w.s->open_space;
  if (!(ray_aabb.min.cmpgt(open.min).all() &&
        ray_aabb.max.cmplt(open.max).all())) {
    return true;
  }
  for (uint32_t d = 0; d < w.a->num_dyn_bodies; ++d) {
    if (!wheel_ray_casts_directly(w.a->dyn_bodies[d].shape.kind)) {
      return true;
    }
  }
  return false;
}

template <typename Filter, typename RayLanes>
RS_HDI uint32_t gather_cell_bodies(const World &w, const Aabb &ray_aabb,
                                   const uint32_t *cell_idxs,
                                   const uint32_t (*cell_coords)[3],
                                   uint32_t unique_cells, const Filter &filter,
                                   const RayLanes &lanes, uint32_t *bodies) {
  const StaticWorldData &s = *w.s;
  uint32_t num_cells = popcount32(unique_cells);
  uint32_t dyn_order[k_max_dyn_bodies];
  uint32_t num_dyn = 0;
  for (uint32_t d = 0; d < w.a->num_dyn_bodies; ++d) {
    const RigidBody &body = w.a->dyn_bodies[d];
    if (wheel_ray_casts_directly(body.shape.kind)) {
      continue;
    }
    uint32_t handle = body.broadphase_handle;
    uint32_t pos = num_dyn;
    uint64_t stamp = w.proxy(handle).stamp;
    while (pos > 0 && w.proxy(dyn_order[pos - 1]).stamp > stamp) {
      dyn_order[pos] = dyn_order[pos - 1];
      --pos;
    }
    dyn_order[pos] = handle;
    ++num_dyn;
  }
  uint32_t seen_static[k_cell_mask_words] = {};
  uint32_t seen_dyn = 0;
  uint32_t num_bodies = 0;
  for (uint32_t c = 0; c < 4; ++c) {
    if (!(unique_cells & (1u << c))) {
      continue;
    }
    const uint32_t *mask =
        s.cell_static_masks + cell_idxs[c] * s.cell_mask_words;
    for (uint32_t m = 0; m < s.cell_mask_words; ++m) {
      uint32_t bits = mask[m];
      if (num_cells > 1) {
        bits &= ~seen_static[m];
        seen_static[m] |= bits;
      }
      while (bits != 0) {
        uint32_t mine = bits;
        for (uint32_t k = 0; k < lanes.index && mine != 0; ++k) {
          mine &= mine - 1;
        }
        bool accepted = false;
        uint32_t candidate = 0;
        if (mine != 0) {
          const BroadphaseProxy &p =
              s.static_proxies[m * 32 + lowest_set_bit(mine)];
          accepted = ray_aabb.intersects(p.aabb) && filter.needs_collision(p);
          candidate = p.client_obj_idx;
        }
        uint32_t round = lanes.ballot(accepted);
        for (uint32_t k = 0; k < RayLanes::size && bits != 0; ++k) {
          bits &= bits - 1;
          if (round & (1u << k)) {
            bodies[num_bodies++] = lanes.shfl(candidate, k);
          }
        }
      }
    }
    for (uint32_t d = 0; d < num_dyn; ++d) {
      const BroadphaseProxy &p = w.proxy(dyn_order[d]);
      if (!grid_dyn_in_cell(p, cell_coords[c])) {
        continue;
      }
      if (num_cells > 1) {
        uint32_t bit = 1u << (dyn_order[d] - s.num_static_bodies - 1);
        if (seen_dyn & bit) {
          continue;
        }
        seen_dyn |= bit;
      }
      if (ray_aabb.intersects(p.aabb) && filter.needs_collision(p)) {
        bodies[num_bodies++] = p.client_obj_idx;
      }
    }
  }
  return num_bodies;
}

template <typename Filter>
RS_HOST_NOINLINE RS_HD uint32_t gather_ray_bodies(const World &w,
                                                  const Vec3A *ray_from,
                                                  const Aabb &ray_aabb,
                                                  const Filter &filter,
                                                  uint32_t *bodies) {
  const StaticWorldData &s = *w.s;
  uint32_t cell_idxs[4];
  uint32_t cell_coords[4][3];
  uint32_t count = 0;
  for (uint32_t r = 0; r < 4; ++r) {
    uint32_t idx3[3];
    grid_cell_indices(s, ray_from[r], idx3);
    uint32_t idx = grid_cell_index(s, idx3);
    bool found = false;
    for (uint32_t c = 0; c < count; ++c) {
      if (cell_idxs[c] == idx) {
        found = true;
        break;
      }
    }
    if (!found) {
      cell_idxs[count] = idx;
      cell_coords[count][0] = idx3[0];
      cell_coords[count][1] = idx3[1];
      cell_coords[count][2] = idx3[2];
      ++count;
    }
  }
  return gather_cell_bodies(w, ray_aabb, cell_idxs, cell_coords,
                            (1u << count) - 1u, filter, SoloRayLanes{}, bodies);
}

RS_HD void wheel_ray_car_bounds(const World &w, Aabb *bounds) {
  for (uint32_t d = 0; d < w.a->num_dyn_bodies; ++d) {
    const RigidBody &body = w.a->dyn_bodies[d];
    if (body.shape.kind == ShapeKind::Compound) {
      bounds[d] = WheelRayCar::make(body.shape.compound, body.world_trans)
                      .padded_bounds();
    }
  }
}

template <typename Report>
RS_HD void wheel_ray_dynamics(const World &w, int ignore_obj_world_idx,
                              const Vec3A *ray_from, const Vec3A *ray_to,
                              int num_rays, const Aabb &ray_aabb,
                              Report report) {
  for (uint32_t d = 0; d < w.a->num_dyn_bodies; ++d) {
    int obj_idx = static_cast<int>(w.s->num_static_bodies + d);
    const RigidBody &body = w.a->dyn_bodies[d];
    if (obj_idx == ignore_obj_world_idx || !body.has_contact_response()) {
      continue;
    }
    switch (body.shape.kind) {
    case ShapeKind::Compound: {
      if (w.wheel_ray_car_bounds &&
          wheel_rays_miss(ray_aabb, w.wheel_ray_car_bounds[d])) {
        break;
      }
      WheelRayCar car =
          WheelRayCar::make(body.shape.compound, body.world_trans);
      if (wheel_rays_miss(ray_aabb, car.padded_bounds())) {
        break;
      }
      for (int i = 0; i < num_rays; ++i) {
        ConvexCastResult hit;
        if (car.cast(ray_from[i], ray_to[i], hit)) {
          report(i, obj_idx, hit.normal, hit.fraction);
        }
      }
      break;
    }
    case ShapeKind::Sphere: {
      Vec3A center = body.world_trans.translation;
      float radius = body.shape.sphere.radius;
      if (wheel_rays_miss(ray_aabb, padded_wheel_ray_bounds(
                                        center, Vec3A::splat(radius)))) {
        break;
      }
      for (int i = 0; i < num_rays; ++i) {
        ConvexCastResult hit;
        if (wheel_ray_vs_ball(ray_from[i], ray_to[i], center, radius, hit)) {
          report(i, obj_idx, hit.normal, hit.fraction);
        }
      }
      break;
    }
    case ShapeKind::ConvexHull:
    case ShapeKind::StaticPlane:
    case ShapeKind::TriangleMesh:
      break;
    }
  }
}

RS_HD void wheel_ray_test(const World &w, const Vec3A *ray_from,
                          const Vec3A *ray_to, QuadRayResult &result) {
  Aabb ray_aabb = QuadRayInfo::make(ray_from, ray_to).aabb;
  if (wheel_rays_reach_grid_bodies(w, ray_aabb)) {
    uint32_t bodies[k_max_handles];
    uint32_t num_bodies =
        gather_ray_bodies(w, ray_from, ray_aabb, result, bodies);
    for (uint32_t k = 0; k < num_bodies; ++k) {
      quad_ray_test_body(w, ray_from, ray_to, w.body(bodies[k]),
                         static_cast<int>(bodies[k]), result);
    }
  }
  wheel_ray_dynamics(w, result.ignore_obj_world_idx, ray_from, ray_to, 4,
                     ray_aabb, [&](int i, int obj_idx, Vec3A n, float f) {
                       result.add_single_result(obj_idx, n, f, i);
                     });
}

struct SingleRay {
  Vec3A from_world;
  Vec3A to_world;
  int ignore_obj_world_idx;
  uint8_t collision_filter_group;
  uint8_t collision_filter_mask;
  float min_hit_dist_sq;
  float closest_hit_fraction;
  int collision_obj_idx;
  Vec3A hit_normal_world;
  Vec3A hit_point_world;

  RS_HD bool needs_collision(const BroadphaseProxy &p) const {
    return ray_filter_accepts(ignore_obj_world_idx, collision_filter_group,
                              collision_filter_mask, p);
  }

  RS_HD void add_single_result(int obj_idx, Vec3A normal_world,
                               float hit_fraction) {
    if (hit_fraction >= closest_hit_fraction) {
      return;
    }
    Vec3A candidate;
    if (!ray_hit_point(from_world, to_world, hit_fraction, min_hit_dist_sq,
                       candidate)) {
      return;
    }
    closest_hit_fraction = hit_fraction;
    hit_normal_world = normal_world;
    collision_obj_idx = obj_idx;
    hit_point_world = candidate;
  }
};

struct BridgeTriSingleRay {
  Vec3A from;
  Vec3A to;
  float hit_fraction;
  const RigidBody *obj;
  int obj_idx;
  SingleRay *result;
  const TriangleShape *tris;

  RS_HD void internal_report_hit(Vec3A normal_local, float fraction) {
    Vec3A normal_world = obj->world_trans.matrix3 * normal_local;
    result->add_single_result(obj_idx, normal_world, fraction);
  }

  RS_HD void report_hit(Vec3A normal_local, float fraction, int) {
    if (fraction >= hit_fraction) {
      return;
    }
    internal_report_hit(normal_local, fraction);
  }

  RS_HD void process_node(uint32_t tri_idx) {
    ray_triangle_visit(
        tris[tri_idx], from, to, [&] { return result->closest_hit_fraction; },
        [&](Vec3A normal, float distance) {
          internal_report_hit(normal, distance);
        });
  }
};

RS_HD void single_ray_lane_frame(const RigidBody &co, Vec3A own_from,
                                 Vec3A own_to, const Aabb &world_aabb,
                                 const CarRayLanes &lanes, Vec3A &from_local,
                                 Vec3A &to_local, Aabb &ray_aabb) {
  if (co.collision_flags & k_flag_identity_transform) {
    from_local = own_from;
    to_local = own_to;
    ray_aabb = world_aabb;
    return;
  }
  Vec3A f = own_from;
  Vec3A t = own_to;
  if (co.collision_flags & k_flag_no_angular_motion) {
    f = f - co.world_trans.translation;
    t = t - co.world_trans.translation;
  } else {
    Affine3A world_to_co = co.world_trans.ext_transpose();
    f = world_to_co.transform_point3a(f);
    t = world_to_co.transform_point3a(t);
  }
  from_local = f;
  to_local = t;
  Aabb own{f.min(t), f.max(t)};
  ray_aabb = shfl_aabb(lanes, own, 0);
  for (uint32_t i = 1; i < 4; ++i) {
    ray_aabb += shfl_aabb(lanes, own, i);
  }
}

RS_HD void single_ray_test_shape(const World &w, const RigidBody &co,
                                 int obj_idx, Vec3A from_local, Vec3A to_local,
                                 const Aabb &ray_aabb, SingleRay &result) {
  BridgeTriSingleRay cb{from_local, to_local, result.closest_hit_fraction,
                        &co,        obj_idx,  &result,
                        nullptr};
  const Shape &shape = co.shape;
  switch (shape.kind) {
  case ShapeKind::Compound:
  case ShapeKind::Sphere:
    return;
  case ShapeKind::StaticPlane: {
    const StaticPlaneShape &plane = shape.plane;
    if (plane.has_contact_half_extents ||
        !ray_aabb.intersects(plane.aabb_ident_cache)) {
      return;
    }
    float dx = to_local.x - from_local.x;
    float dy = to_local.y - from_local.y;
    float dz = to_local.z - from_local.z;
    Vec3A inv{1.0f / dx, 1.0f / dy, 1.0f / dz};
    if (!single_ray_slab(from_local, inv, plane.aabb_ident_cache,
                         cb.hit_fraction)) {
      return;
    }
    Vec3A n = plane.ray_normal;
    switch (plane.ray_fraction) {
    case PlaneRayFraction::UnitDirection: {
      float dist = sqrt_f32(dx * dx + dy * dy + dz * dz);
      float inv_dist = 1.0f / dist;
      float dir_align =
          dx * inv_dist * n.x + dy * inv_dist * n.y + dz * inv_dist * n.z;
      if (!(abs_f32(dir_align) >= k_f32_epsilon)) {
        return;
      }
      float normal_start =
          from_local.x * n.x + from_local.y * n.y + from_local.z * n.z;
      float tt = -normal_start / dir_align;
      if (tt >= 0.0f && tt < dist) {
        cb.report_hit(n, tt / dist, 0);
      }
      return;
    }
    case PlaneRayFraction::PlaneOffset: {
      float numer =
          (from_local.y * n.y + from_local.x * n.x) + from_local.z * n.z;
      float denom = -((dy * n.y + dx * n.x) + dz * n.z);
      if (denom > k_f32_epsilon && numer > k_f32_epsilon && numer <= denom) {
        cb.report_hit(n, numer / denom, 0);
      }
      return;
    }
    }
    return;
  }
  case ShapeKind::TriangleMesh: {
    const MeshView &mesh = w.mesh(shape.mesh);
    cb.tris = mesh.tris;
    mesh.bvh.report_single_ray_overlapping_node(
        cb, ray_aabb, from_local, to_local,
        single_ray_node_cull(ray_aabb, from_local, to_local));
    return;
  }
  case ShapeKind::ConvexHull: {
    const ConvexHullShape &hull = shape.hull;
    if (!ray_aabb.intersects(hull.local_aabb)) {
      return;
    }
    SingleRayPack pack = single_ray_pack(from_local, to_local);
    if (!single_ray_slab(pack.origin, pack.inv_dir, hull.local_aabb,
                         cb.hit_fraction)) {
      return;
    }
    ConvexShape cs = ConvexShape::hull_shape(w.hull_view(hull));
    ConvexCastResult r;
    if (calc_time_of_impact(cs, from_local, to_local, r)) {
      cb.report_hit(r.normal, r.fraction, 0);
    }
    return;
  }
  }
}

RS_HD void lane_wheel_ray_test(const World &w, Vec3A own_from, Vec3A own_to,
                               const CarRayLanes &lanes, SingleRay &result) {
  Aabb ray_aabb = ray_aabb_lanes(own_from, own_to, lanes);
  if (wheel_rays_reach_grid_bodies(w, ray_aabb)) {
    RayCells cells = ray_cells_lanes(*w.s, own_from, lanes);
    uint32_t bodies[k_max_handles];
    uint32_t num_bodies =
        gather_cell_bodies(w, ray_aabb, cells.idxs, cells.coords, cells.unique,
                           result, lanes, bodies);
    for (uint32_t k = 0; k < num_bodies; ++k) {
      const RigidBody &co = w.body(bodies[k]);
      Vec3A from_local;
      Vec3A to_local;
      Aabb local_aabb;
      single_ray_lane_frame(co, own_from, own_to, ray_aabb, lanes, from_local,
                            to_local, local_aabb);
      single_ray_test_shape(w, co, static_cast<int>(bodies[k]), from_local,
                            to_local, local_aabb, result);
    }
  }
  wheel_ray_dynamics(w, result.ignore_obj_world_idx, &own_from, &own_to, 1,
                     ray_aabb, [&](int, int obj_idx, Vec3A n, float f) {
                       result.add_single_result(obj_idx, n, f);
                     });
}

}
