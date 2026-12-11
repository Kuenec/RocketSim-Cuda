#pragma once

#include <cstdint>

#include "rsc/bullet/dispatch.hpp"
#include "rsc/bullet/solver.hpp"
#include "rsc/bullet/world_types.hpp"

namespace rsc {

inline constexpr int32_t k_no_solver_body = -1;
inline constexpr int32_t k_rowless_solver_body = -2;

RS_HD int solver_fixed_body(SolverScratch &sc) {
  if (sc.fixed_body_id >= 0) {
    return sc.fixed_body_id;
  }
  int id = sc.num_bodies;
  sc.fixed_body_id = id;
  Staging<SolverBody> body(sc.bodies[sc.num_bodies++]);
  body.value().set_fixed();
  body.commit();
  return id;
}

RS_HD int solver_get_or_init_body(World &w, SolverScratch &sc, uint32_t idx) {
  if (idx < w.num_static()) {
    return solver_fixed_body(sc);
  }
  RigidBody &rb = w.dyn_body(idx);
  if (rb.companion_id >= 0) {
    return rb.companion_id;
  }
  if (rb.is_active() || rb.inv_mass != 0.0f) {
    int id = sc.num_bodies;
    rb.companion_id = id;
    Staging<SolverBody> body(sc.bodies[sc.num_bodies++]);
    body.value().set_from(rb);
    body.commit();
    return id;
  }
  int id = solver_fixed_body(sc);
  rb.companion_id = id;
  return id;
}

RS_HD void solver_keep_rowless_body(World &w, uint32_t idx) {
  if (idx < w.num_static()) {
    return;
  }
  RigidBody &rb = w.dyn_body(idx);
  if (rb.companion_id == k_no_solver_body && rb.inv_mass != 0.0f) {
    rb.companion_id = k_rowless_solver_body;
  }
}

RS_HD bool solver_rows_full(World &w, const SolverScratch &sc,
                            bool with_friction) {
  if (sc.num_contacts < k_max_constraints &&
      (!with_friction || sc.num_frictions < k_max_constraints)) {
    return false;
  }
  w.flag_error(k_error_solver_overflow);
  return true;
}

RS_HD void accumulate_special(SolverScratch &sc, uint32_t obj_idx, Vec3A normal,
                              float lever_len, float friction,
                              float restitution) {
  for (int i = 0; i < sc.num_specials; ++i) {
    SpecialAccumulator &acc = sc.specials[i];
    if (acc.obj_idx == obj_idx) {
      acc.total_normal += normal;
      acc.total_lever_len += lever_len;
      acc.total_friction += friction;
      acc.total_restitution += restitution;
      acc.count += 1;
      return;
    }
  }
  sc.specials[sc.num_specials++] = {obj_idx,  normal,      lever_len,
                                    friction, restitution, 1};
}

RS_HDI void solver_setup(World &w, SolverScratch &sc, float time_step) {
  bool skip = w.a->skip_separated_special_rows;
  sc.fixed_body_id = -1;
  sc.num_bodies = 0;
  sc.num_contacts = 0;
  sc.num_frictions = 0;
  sc.num_specials = 0;
  for (uint32_t i = 0; i < w.a->num_dyn_bodies; ++i) {
    RigidBody &rb = w.a->dyn_bodies[i];
    rb.companion_id = rb.is_active() ? k_rowless_solver_body : k_no_solver_body;
  }
  for (uint32_t ai = 0; ai < w.a->num_active; ++ai) {
    PersistentManifold &m = w.a->manifolds[w.a->active[ai]];
    if (m.num_points == 0) {
      solver_keep_rowless_body(w, m.body0_idx);
      solver_keep_rowless_body(w, m.body1_idx);
      continue;
    }
    int id_a = solver_get_or_init_body(w, sc, m.body0_idx);
    int id_b = solver_get_or_init_body(w, sc, m.body1_idx);
    const RigidBody &body0 = w.body(m.body0_idx);
    const RigidBody &body1 = w.body(m.body1_idx);
    Vec3A trans0 = body0.world_trans.translation;
    Vec3A trans1 = body1.world_trans.translation;
    for (int pi = 0; pi < m.num_points; ++pi) {
      ManifoldPoint &cp = m.points[pi];
      if (cp.distance_1 > m.contact_processing_threshold) {
        continue;
      }
      SolverBody &sa = sc.bodies[id_a];
      SolverBody &sb = sc.bodies[id_b];
      Vec3A rel_pos1 = cp.pos_world_on_a - trans0;
      Vec3A rel_pos2 = cp.pos_world_on_b - trans1;
      const RigidBody *rb0 = sa.original_body >= 0 ? &body0 : nullptr;
      const RigidBody *rb1 = sb.original_body >= 0 ? &body1 : nullptr;
      if (cp.is_special) {
        if ((!skip || cp.distance_1 < 0.0f) &&
            !solver_rows_full(w, sc, false)) {
          Staging<SolverConstraint> row(sc.contacts[sc.num_contacts++]);
          SolverConstraint &c = row.value();
          c.reset(id_a, id_b);
          c.friction_idx = -1;
          c.friction = cp.combined_friction;
          c.lower_limit = 0.0f;
          c.upper_limit = 1e10f;
          c.is_split_only = true;
          c.setup_split(rb0, rb1, rel_pos1, rel_pos2, cp, time_step);
          if (skip) {
            c.make_dynamic_side_a(rb0 == nullptr && rb1 != nullptr);
          }
          row.commit();
        }
        bool has_side = true;
        uint32_t obj_idx = 0;
        Vec3A lever = Vec3A::zero();
        if (!body0.is_static_obj()) {
          obj_idx = body0.world_array_idx;
          lever = rel_pos1;
        } else if (!body1.is_static_obj()) {
          obj_idx = body1.world_array_idx;
          lever = rel_pos2;
        } else {
          has_side = false;
        }
        if (has_side) {
          float lever_len = lever.length();
          if (skip && sc.num_specials > 0 &&
              sc.specials[0].obj_idx == obj_idx) {
            SpecialAccumulator &acc = sc.specials[0];
            acc.total_normal += cp.normal_world_on_b;
            acc.total_lever_len += lever_len;
            acc.total_friction += cp.combined_friction;
            acc.total_restitution += cp.combined_restitution;
            acc.count += 1;
          } else {
            accumulate_special(sc, obj_idx, cp.normal_world_on_b, lever_len,
                               cp.combined_friction, cp.combined_restitution);
          }
        }
        continue;
      }
      if (solver_rows_full(w, sc, true)) {
        continue;
      }
      int friction_idx = sc.num_contacts;
      Vec3A lat = calc_lat_friction_dir(cp, sa, sb, rel_pos1, rel_pos2);
      Staging<SolverConstraint> contact(sc.contacts[sc.num_contacts++]);
      SolverConstraint &c = contact.value();
      c.reset(id_a, id_b);
      c.friction_idx = friction_idx;
      c.friction = cp.combined_friction;
      c.lower_limit = 0.0f;
      c.upper_limit = 1e10f;
      c.setup_contact(sa, sb, rb0, rb1, rel_pos1, rel_pos2, cp, time_step);
      contact.commit();
      Staging<SolverConstraint> friction(sc.frictions[sc.num_frictions++]);
      SolverConstraint &f = friction.value();
      f.reset(id_a, id_b);
      f.friction_idx = friction_idx;
      f.lower_limit = -cp.combined_friction;
      f.upper_limit = cp.combined_friction;
      f.friction = cp.combined_friction;
      f.setup_friction(sa, sb, rb0, rb1, rel_pos1, rel_pos2, lat);
      friction.commit();
    }
  }
  w.a->num_active = 0;
  for (int i = 0; i < sc.num_specials; ++i) {
    SpecialAccumulator acc = sc.specials[i];
    float inv_count = 1.0f / static_cast<float>(acc.count);
    Vec3A mean_normal = acc.total_normal;
    float mean_lever_len = acc.total_lever_len;
    if (acc.count > 1) {
      float l2 = mean_normal.length_squared();
      mean_normal = l2 >= k_f32_epsilon * k_f32_epsilon
                        ? mean_normal * (1.0f / sqrt_f32(l2))
                        : Vec3A{1.0f, 0.0f, 0.0f};
      mean_lever_len *= inv_count;
    }
    float mean_friction = inv_count * acc.total_friction;
    float mean_restitution = inv_count * acc.total_restitution;
    const RigidBody &body = w.body(acc.obj_idx);
    int id_a = body.companion_id;
    int id_b = solver_fixed_body(sc);
    SolverBody &sa = sc.bodies[id_a];
    SolverBody &sb = sc.bodies[id_b];
    Vec3A rel_pos1 = mean_normal * -mean_lever_len;
    Vec3A rel_pos2 = Vec3A::zero();
    ManifoldPoint pt = ManifoldPoint::zero();
    pt.normal_world_on_b = mean_normal;
    pt.combined_friction = mean_friction;
    pt.combined_restitution = mean_restitution;
    pt.distance_1 = 0.0f;
    pt.applied_impulse = 0.0f;
    const RigidBody *rb0 = sa.original_body >= 0 ? &body : nullptr;
    if (solver_rows_full(w, sc, true)) {
      continue;
    }
    int friction_idx = sc.num_contacts;
    Staging<SolverConstraint> contact(sc.contacts[sc.num_contacts++]);
    SolverConstraint &c = contact.value();
    c.reset(id_a, id_b);
    c.friction_idx = friction_idx;
    c.friction = pt.combined_friction;
    c.lower_limit = 0.0f;
    c.upper_limit = 1e10f;
    c.setup_contact(sa, sb, rb0, nullptr, rel_pos1, rel_pos2, pt, time_step);
    contact.commit();
    Vec3A lat = calc_lat_friction_dir(pt, sa, sb, rel_pos1, rel_pos2);
    Staging<SolverConstraint> friction(sc.frictions[sc.num_frictions++]);
    SolverConstraint &f = friction.value();
    f.reset(id_a, id_b);
    f.friction_idx = friction_idx;
    f.lower_limit = -pt.combined_friction;
    f.upper_limit = pt.combined_friction;
    f.friction = pt.combined_friction;
    f.setup_friction(sa, sb, rb0, nullptr, rel_pos1, rel_pos2, lat);
    friction.commit();
  }
}

RS_HDI void solver_split_iterations(World &w, SolverScratch &sc) {
  int row_count = sc.num_contacts;
  if (!w.a->skip_separated_special_rows) {
    for (int it = 0; it < k_solver_iterations; ++it) {
      bool changed = false;
      for (int i = 0; i < row_count; ++i) {
        SolverConstraint &c = sc.contacts[i];
        float residual = c.resolve_split_two(sc.bodies[c.solver_body_id_a],
                                             sc.bodies[c.solver_body_id_b]);
        changed |= residual != 0.0f;
      }
      if (!changed) {
        break;
      }
    }
    return;
  }
  for (int i = 0; i < row_count; ++i) {
    sc.split_should_run[i] = true;
  }
  int remaining = row_count;
  for (int it = 0; it < k_solver_iterations; ++it) {
    if (remaining == 0) {
      break;
    }
    for (int i = 0; i < row_count; ++i) {
      if (!sc.split_should_run[i]) {
        continue;
      }
      SolverConstraint &c = sc.contacts[i];
      float residual =
          c.resolve_split_one_dynamic(sc.bodies[c.solver_body_id_a]);
      if (residual * residual == 0.0f) {
        sc.split_should_run[i] = false;
        --remaining;
      }
    }
  }
}

RS_HDI float solver_single_iteration(World &w, SolverScratch &sc) {
  if (w.a->skip_separated_special_rows) {
    if (sc.num_contacts == 0) {
      return 0.0f;
    }
    SolverConstraint &c = sc.contacts[sc.num_contacts - 1];
    float residual =
        c.resolve_lower_limit_one_dynamic(sc.bodies[c.solver_body_id_a]);
    float lsr = residual * residual;
    for (int i = 0; i < sc.num_frictions; ++i) {
      SolverConstraint &f = sc.frictions[i];
      float total = sc.contacts[f.friction_idx].applied_impulse;
      if (total <= 0.0f) {
        continue;
      }
      float limit = f.friction * total;
      f.lower_limit = -limit;
      f.upper_limit = limit;
      float r = f.resolve_generic_one_dynamic(sc.bodies[f.solver_body_id_a]);
      lsr = max_f32(r * r, lsr);
    }
    return lsr;
  }
  float lsr = 0.0f;
  for (int i = 0; i < sc.num_contacts; ++i) {
    SolverConstraint &c = sc.contacts[i];
    if (c.is_split_only) {
      continue;
    }
    float r = c.resolve_two(sc.bodies[c.solver_body_id_a],
                            sc.bodies[c.solver_body_id_b], false);
    lsr = max_f32(r * r, lsr);
  }
  for (int i = 0; i < sc.num_frictions; ++i) {
    SolverConstraint &f = sc.frictions[i];
    float total = sc.contacts[f.friction_idx].applied_impulse;
    if (total <= 0.0f) {
      continue;
    }
    float limit = f.friction * total;
    f.lower_limit = -limit;
    f.upper_limit = limit;
    float r = f.resolve_two(sc.bodies[f.solver_body_id_a],
                            sc.bodies[f.solver_body_id_b], true);
    lsr = max_f32(r * r, lsr);
  }
  return lsr;
}

RS_HD void solver_store_velocities(RigidBody &body, Vec3A lin_vel,
                                   Vec3A ang_vel, Vec3A external_force_impulse,
                                   Vec3A external_torque_impulse) {
  Vec3A lin = lin_vel + external_force_impulse;
  Vec3A ang = ang_vel + external_torque_impulse;
  bool was_sleeping = body.activation == ActivationState::Sleeping;
  body.lin_vel = lin;
  body.ang_vel = ang;
  if (was_sleeping && (lin != Vec3A::zero() || ang != Vec3A::zero())) {
    body.set_activation_state(ActivationState::WantsDeactivation);
    body.deactivation_time = 0.0f;
  }
}

RS_HD void solver_finish_body(RigidBody &body, const SolverBody &s,
                              float time_step) {
  Vec3A lin_vel = s.lin_vel + s.delta_lin_vel;
  Vec3A ang_vel = s.ang_vel + s.delta_ang_vel;
  if (s.push_vel.length_squared() != 0.0f ||
      s.turn_vel.length_squared() != 0.0f) {
    Affine3A world_trans = body.world_trans;
    Quat world_rot = body.world_quat;
    if (!body.applies_split_turn()) {
      integrate_trans_no_rot(world_trans.translation, s.push_vel, time_step);
    } else {
      integrate_trans(world_trans, world_rot, body.basis_rotation(), s.push_vel,
                      s.turn_vel * k_split_impulse_turn_erp, time_step);
    }
    body.set_world_trans_and_rot(world_trans, world_rot);
  }
  solver_store_velocities(body, lin_vel, ang_vel, s.external_force_impulse,
                          s.external_torque_impulse);
}

RS_HD void dynamics_finish_body(ArenaPhysics &a, const SolverScratch &sc,
                                uint32_t i, float time_step) {
  RigidBody &body = a.dyn_bodies[i];
  if (body.companion_id == k_rowless_solver_body) {
    solver_store_velocities(body, body.lin_vel + Vec3A::zero(),
                            body.ang_vel + Vec3A::zero(), body.accum_lin_vel,
                            body.accum_ang_vel);
    return;
  }
  if (body.companion_id < 0) {
    return;
  }
  const SolverBody &s = sc.bodies[body.companion_id];
  if (s.original_body >= 0) {
    solver_finish_body(body, s, time_step);
  }
}

RS_HDI void solver_finish(World &w, const SolverScratch &sc, float time_step) {
  for (uint32_t i = 0; i < w.a->num_dyn_bodies; ++i) {
    dynamics_finish_body(*w.a, sc, i, time_step);
  }
}

RS_HD void solve_group(World &w, SolverScratch &sc, float time_step) {
  solver_setup(w, sc, time_step);
  solver_split_iterations(w, sc);
  for (int it = 0; it < k_solver_iterations; ++it) {
    if (solver_single_iteration(w, sc) == 0.0f) {
      break;
    }
  }
}

RS_HD uint32_t island_find_recursive(uint32_t *parents, uint32_t index) {
  uint32_t root = index;
  while (parents[root] != root) {
    root = parents[root];
  }
  uint32_t cur = index;
  while (parents[cur] != root) {
    uint32_t next = parents[cur];
    parents[cur] = root;
    cur = next;
  }
  return root;
}

RS_HD uint32_t island_find(uint32_t *parents, uint32_t index) {
  uint32_t root = index;
  while (parents[root] != root) {
    root = parents[root];
  }
  uint32_t cur = index;
  while (parents[cur] != cur) {
    uint32_t parent = parents[cur];
    parents[cur] = root;
    cur = parent;
  }
  return root;
}

inline constexpr int k_sort_pending_ranges = 8;
static_assert((1 << (k_sort_pending_ranges - 1)) >= k_max_manifolds);

RS_HD void hoare_sort(uint16_t *indices, const int32_t *keys, int lo, int hi) {
  int range_lo[k_sort_pending_ranges];
  int range_hi[k_sort_pending_ranges];
  int num_ranges = 0;
  if (lo < hi) {
    range_lo[0] = lo;
    range_hi[0] = hi;
    num_ranges = 1;
  }
  while (num_ranges > 0) {
    --num_ranges;
    int first = range_lo[num_ranges];
    int last = range_hi[num_ranges];
    int i = first;
    int j = last;
    int32_t pivot = keys[indices[(first + last) / 2]];
    for (;;) {
      while (keys[indices[i]] < pivot) {
        ++i;
      }
      while (pivot < keys[indices[j]]) {
        --j;
      }
      if (i > j) {
        break;
      }
      uint16_t t = indices[i];
      indices[i] = indices[j];
      indices[j] = t;
      ++i;
      if (j == 0) {
        break;
      }
      --j;
      if (i > j) {
        break;
      }
    }
    bool left_larger = j - first > last - i;
    for (int side = 0; side < 2; ++side) {
      bool left = (side == 0) == left_larger;
      int sub_first = left ? first : i;
      int sub_last = left ? j : last;
      if (sub_first < sub_last) {
        range_lo[num_ranges] = sub_first;
        range_hi[num_ranges] = sub_last;
        ++num_ranges;
      }
    }
  }
}

struct MeshContactGroup {
  uint32_t car;
  Vec3A translation;
  int32_t order;

  RS_HDI bool same_group(const MeshContactGroup &o) const {
    return car == o.car && translation == o.translation;
  }
};

RS_HDI bool translation_only_mesh(const RigidBody &body, Vec3A &translation) {
  bool identity = (body.collision_flags & k_flag_identity_transform) != 0;
  bool static_translation =
      body.is_static_obj() && body.world_trans.matrix3 == Mat3A::identity();
  translation = body.world_trans.translation;
  return identity || static_translation;
}

RS_HDI bool world_mesh_contact(const World &w, uint16_t slot,
                               MeshContactGroup &group) {
  const PersistentManifold &m = w.a->manifolds[slot];
  const RigidBody &b0 = w.body(m.body0_idx);
  const RigidBody &b1 = w.body(m.body1_idx);
  uint32_t car;
  uint32_t mesh;
  if (b0.shape.kind == ShapeKind::Compound &&
      b1.shape.kind == ShapeKind::TriangleMesh) {
    car = m.body0_idx;
    mesh = m.body1_idx;
  } else if (b0.shape.kind == ShapeKind::TriangleMesh &&
             b1.shape.kind == ShapeKind::Compound) {
    car = m.body1_idx;
    mesh = m.body0_idx;
  } else {
    return false;
  }
  if (!translation_only_mesh(w.body(mesh), group.translation)) {
    return false;
  }
  group.car = car;
  group.order = group.translation == Vec3A::zero()
                    ? static_cast<int32_t>(slot)
                    : -static_cast<int32_t>(mesh);
  return true;
}

static_assert(k_max_dyn_bodies <= 32);

RS_HDI void island_sort_manifolds(World &w) {
  ArenaPhysics &a = *w.a;
  uint32_t ns = w.num_static();
  uint32_t nd = a.num_dyn_bodies;
  uint32_t parents[k_max_dyn_bodies];
  int32_t tags[k_max_dyn_bodies];
  for (uint32_t i = 0; i < nd; ++i) {
    parents[i] = i;
  }
  for (uint32_t p = 0; p < a.num_pairs; ++p) {
    BroadphasePair pair = a.pairs[p];
    if (pair.proxy0 <= ns || pair.proxy1 <= ns) {
      continue;
    }
    const BroadphaseProxy &p0 = w.proxy(pair.proxy0);
    const BroadphaseProxy &p1 = w.proxy(pair.proxy1);
    if ((p0.collision_filter_group & k_group_static) != 0 ||
        (p1.collision_filter_group & k_group_static) != 0) {
      continue;
    }
    uint32_t b0 = p0.client_obj_idx;
    uint32_t b1 = p1.client_obj_idx;
    if (b0 < ns || b1 < ns || !w.has_contact_response(b0) ||
        !w.has_contact_response(b1)) {
      continue;
    }
    uint32_t r0 = island_find_recursive(parents, b0 - ns);
    uint32_t r1 = island_find_recursive(parents, b1 - ns);
    if (r0 != r1) {
      parents[r0] = r1;
    }
  }
  uint32_t active_islands = 0;
  uint32_t resting_bodies = 0;
  for (uint32_t i = 0; i < nd; ++i) {
    tags[i] = static_cast<int32_t>(island_find(parents, i));
    ActivationState activation = a.dyn_bodies[i].activation;
    if (activation == ActivationState::Active) {
      active_islands |= 1u << tags[i];
    } else if (activation == ActivationState::WantsDeactivation) {
      resting_bodies |= 1u << i;
    }
  }
  for (uint64_t m = resting_bodies; m != 0; m &= m - 1) {
    uint32_t i = lowest_set_bit(m);
    if ((active_islands >> tags[i] & 1u) == 0) {
      a.dyn_bodies[i].sleep();
    }
  }
  uint32_t with_points = 0;
  for (uint32_t i = 0; i < a.num_active; ++i) {
    if (a.manifolds[a.active[i]].num_points != 0) {
      ++with_points;
    }
  }
  if (with_points <= 1) {
    return;
  }
  int32_t keys[k_max_manifolds];
  for (uint32_t i = 0; i < a.num_active; ++i) {
    const PersistentManifold &m = a.manifolds[a.active[i]];
    int32_t tag0 = m.body0_idx >= ns ? tags[m.body0_idx - ns] : -1;
    int32_t tag1 = m.body1_idx >= ns ? tags[m.body1_idx - ns] : -1;
    keys[a.active[i]] = tag0 >= 0 ? tag0 : tag1;
  }
  for (uint32_t i = 1; i < a.num_active; ++i) {
    uint16_t v = a.active[i];
    uint32_t j = i;
    while (j > 0 && a.active[j - 1] > v) {
      a.active[j] = a.active[j - 1];
      --j;
    }
    a.active[j] = v;
  }
  hoare_sort(a.active, keys, 0, static_cast<int>(a.num_active) - 1);
  if (a.supplied_manifold_order) {
    return;
  }
  uint32_t start = 0;
  while (start < a.num_active) {
    MeshContactGroup group;
    uint32_t end = start + 1;
    if (world_mesh_contact(w, a.active[start], group)) {
      keys[a.active[start]] = group.order;
      MeshContactGroup next;
      while (end < a.num_active && world_mesh_contact(w, a.active[end], next) &&
             next.same_group(group)) {
        keys[a.active[end]] = next.order;
        ++end;
      }
      for (uint32_t i = start + 1; i < end; ++i) {
        uint16_t v = a.active[i];
        uint32_t j = i;
        while (j > start && keys[a.active[j - 1]] > keys[v]) {
          a.active[j] = a.active[j - 1];
          --j;
        }
        a.active[j] = v;
      }
    }
    start = end;
  }
}

enum class BallDamping : uint8_t { InPredict, AtTickStart };

RS_HDI bool predict_damps(const RigidBody &body, BallDamping ball_damping) {
  return ball_damping == BallDamping::InPredict ||
         body.user_idx != UserInfoType::Ball;
}

enum class PredictedBodies : uint8_t { Cars, NonCars };

RS_HDI bool predicted_with(const RigidBody &body, PredictedBodies bodies) {
  return (body.user_idx == UserInfoType::Car) ==
         (bodies == PredictedBodies::Cars);
}

RS_HD void dynamics_predict_body(ArenaPhysics &a, uint32_t i, float time_step,
                                 BallDamping ball_damping) {
  RigidBody &body = a.dyn_bodies[i];
  if (body.user_idx != UserInfoType::Car && body.is_active()) {
    body.add_linear_impulse(a.gravity * time_step, false, true);
  }
  if (body.activation == ActivationState::Sleeping) {
    body.interp_world_trans = body.world_trans;
    return;
  }
  if (predict_damps(body, ball_damping)) {
    body.apply_damping();
  }
  body.interp_world_trans = body.predict_integration_trans(time_step);
}

RS_HD void dynamics_predict_bodies(ArenaPhysics &a, float time_step,
                                   BallDamping ball_damping,
                                   PredictedBodies bodies) {
  RigidBody *rotating[k_max_dyn_bodies];
  const Mat3A *bases[k_max_dyn_bodies];
  Quat steps[k_max_dyn_bodies];
  uint32_t n = 0;
  for (uint32_t i = 0; i < a.num_dyn_bodies; ++i) {
    RigidBody &body = a.dyn_bodies[i];
    if (!predicted_with(body, bodies)) {
      continue;
    }
    if (body.user_idx != UserInfoType::Car && body.is_active()) {
      body.add_linear_impulse(a.gravity * time_step, false, true);
    }
    if (body.activation == ActivationState::Sleeping) {
      body.interp_world_trans = body.world_trans;
      continue;
    }
    if (predict_damps(body, ball_damping)) {
      body.apply_damping();
    }
    body.interp_world_trans.translation = body.world_trans.translation;
    integrate_trans_no_rot(body.interp_world_trans.translation, body.lin_vel,
                           time_step);
    if (body.collision_flags &
        (k_flag_no_angular_motion | k_flag_lock_rotation)) {
      body.interp_world_trans.matrix3 = body.world_trans.matrix3;
      continue;
    }
    steps[n] = game_rotation_step(body.ang_vel, time_step);
    bases[n] = &body.world_trans.matrix3;
    rotating[n++] = &body;
  }
  Quat sources[k_max_dyn_bodies];
  Quat rotations[k_max_dyn_bodies];
  Mat3A columns[k_max_dyn_bodies];
  game_basis_rotations(bases, n, sources);
  game_apply_rotation_steps(steps, sources, n, rotations, columns);
  for (uint32_t k = 0; k < n; ++k) {
    rotating[k]->remember_basis_rotation(sources[k]);
    rotating[k]->interp_world_trans.matrix3 = columns[k];
  }
}

RS_HD void dynamics_solve(World &w, SolverScratch &sc, float time_step) {
  ArenaPhysics &a = *w.a;
  a.skip_separated_special_rows =
      a.ball_only && a.num_dyn_bodies == 1 &&
      a.dyn_bodies[0].user_idx == UserInfoType::Ball &&
      a.dyn_bodies[0].shape.kind == ShapeKind::Sphere;
  solve_group(w, sc, time_step);
}

RS_HD void dynamics_integrate_body(ArenaPhysics &a, uint32_t i,
                                   float time_step) {
  RigidBody &body = a.dyn_bodies[i];
  if (body.is_active()) {
    Quat quat;
    Affine3A trans = body.predict_integration_trans_and_rot(time_step, quat);
    body.set_center_of_mass_trans_and_rot(trans, quat);
  }
  body.update_activation_state(time_step);
}

}
