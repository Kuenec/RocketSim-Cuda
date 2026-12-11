#pragma once

#include <cstdint>

#include "rsc/bullet/algorithms.hpp"
#include "rsc/bullet/box_box.hpp"
#include "rsc/bullet/broadphase.hpp"
#include "rsc/bullet/mesh_algorithms.hpp"
#include "rsc/bullet/world_types.hpp"

namespace rsc {

RS_HD int dispatcher_lookup(const ArenaPhysics &a, uint32_t b0, uint32_t b1) {
  uint32_t forward = manifold_key(b0, b1);
  uint32_t reverse = manifold_key(b1, b0);
  for (uint32_t i = 0; i < a.num_manifolds; ++i) {
    uint32_t key = a.manifold_keys[i];
    if (key == forward || key == reverse) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

RS_HD int dispatcher_insert(World &w, const PersistentManifold &m) {
  ArenaPhysics &a = *w.a;
  if (a.num_manifolds >= w.s->max_manifolds) {
    w.flag_error(k_error_manifolds_overflow);
    return -1;
  }
  a.manifold_keys[a.num_manifolds] = manifold_key(m.body0_idx, m.body1_idx);
  a.manifolds[a.num_manifolds].copy_used_from(m);
  return static_cast<int>(a.num_manifolds++);
}

RS_HD int dispatcher_insert_empty(World &w, const RigidBody &body0,
                                  const RigidBody &body1) {
  ArenaPhysics &a = *w.a;
  if (a.num_manifolds >= w.s->max_manifolds) {
    w.flag_error(k_error_manifolds_overflow);
    return -1;
  }
  a.manifold_keys[a.num_manifolds] =
      manifold_key(body0.world_array_idx, body1.world_array_idx);
  a.manifolds[a.num_manifolds].reset(body0, body1);
  return static_cast<int>(a.num_manifolds++);
}

RS_HD void dispatcher_release_manifold(World &w, uint32_t body0,
                                       uint32_t body1) {
  ArenaPhysics &a = *w.a;
  int index = dispatcher_lookup(a, body0, body1);
  if (index < 0) {
    return;
  }
  uint32_t last = a.num_manifolds - 1;
  uint32_t kept = 0;
  for (uint32_t i = 0; i < a.num_active; ++i) {
    if (a.active[i] != index) {
      a.active[kept++] = a.active[i];
    }
  }
  a.num_active = kept;
  if (static_cast<uint32_t>(index) != last) {
    a.manifold_keys[index] = a.manifold_keys[last];
    a.manifolds[index].copy_used_from(a.manifolds[last]);
  }
  a.num_manifolds = last;
  if (static_cast<uint32_t>(index) != last) {
    for (uint32_t i = 0; i < a.num_active; ++i) {
      if (a.active[i] == last) {
        a.active[i] = static_cast<uint16_t>(index);
      }
    }
  }
}

RS_HD void dispatcher_clear(ArenaPhysics &a) {
  a.num_manifolds = 0;
  a.num_active = 0;
  a.supplied_manifold_order = false;
}

RS_HD void push_active(World &w, int idx) {
  if (idx < 0) {
    return;
  }
  w.a->active[w.a->num_active++] = static_cast<uint16_t>(idx);
}

RS_HD bool is_mesh_convex_pair(const RigidBody &a, const RigidBody &b) {
  bool a_mesh = a.shape.kind == ShapeKind::TriangleMesh;
  bool b_mesh = b.shape.kind == ShapeKind::TriangleMesh;
  bool a_conv = a.shape.kind == ShapeKind::Sphere ||
                a.shape.kind == ShapeKind::ConvexHull;
  bool b_conv = b.shape.kind == ShapeKind::Sphere ||
                b.shape.kind == ShapeKind::ConvexHull;
  return (a_conv && b_mesh) || (a_mesh && b_conv);
}

template <typename Callback>
RS_HD void process_mesh_collision_into(const World &w, const RigidBody &convex,
                                       const RigidBody &concave,
                                       PersistentManifold &m,
                                       Callback &callback) {
  if (convex.shape.kind == ShapeKind::Sphere) {
    sphere_concave_into(w, convex, convex.shape.sphere, concave, m, callback);
  } else {
    convex_concave_into(w, convex, concave, m, callback);
  }
}

template <typename Callback>
RS_HDI ContactOutcome process_collision_inner(const World &w,
                                              const RigidBody &a,
                                              const RigidBody &b,
                                              Callback &callback,
                                              PersistentManifold &out) {
  if (is_mesh_convex_pair(a, b)) {
    const RigidBody &convex = a.shape.kind == ShapeKind::TriangleMesh ? b : a;
    const RigidBody &concave = a.shape.kind == ShapeKind::TriangleMesh ? a : b;
    PersistentManifold m = PersistentManifold::make(convex, concave);
    process_mesh_collision_into(w, convex, concave, m, callback);
    if (m.num_points != 0) {
      out = m;
      return ContactOutcome::Points;
    }
    return ContactOutcome::ReserveSlot;
  }
  ShapeKind ka = a.shape.kind;
  ShapeKind kb = b.shape.kind;
  switch (ka) {
  case ShapeKind::StaticPlane:
    if (kb == ShapeKind::Sphere || kb == ShapeKind::ConvexHull) {
      BodyWrapper wrap{&b, b.world_trans, nullptr};
      return points_or_slot(
          convex_plane(w, wrap, a, a.shape.plane, callback, out));
    }
    if (kb == ShapeKind::Compound) {
      Affine3A child = b.world_trans * b.shape.compound.child_trans;
      if (!b.shape.compound.child_shape.get_aabb(child).intersects(
              a.shape.get_aabb(a.world_trans))) {
        return ContactOutcome::ReserveSlot;
      }
      return points_or_slot(compound_after_child_gate(w, b, b.shape.compound,
                                                      child, a, callback, out));
    }
    return ContactOutcome::ReserveSlot;
  case ShapeKind::Sphere:
    if (kb == ShapeKind::StaticPlane) {
      BodyWrapper wrap{&a, a.world_trans, nullptr};
      return points_or_slot(
          convex_plane(w, wrap, b, b.shape.plane, callback, out));
    }
    if (kb == ShapeKind::Compound) {
      return sphere_obb(a, a.shape.sphere, b, b.shape.compound, callback, out);
    }
    if (kb == ShapeKind::ConvexHull) {
      BodyWrapper wrap{&a, a.world_trans, nullptr};
      return points_or_slot(convex_convex(w, wrap, b, callback, out));
    }
    return ContactOutcome::ReserveSlot;
  case ShapeKind::TriangleMesh:
    if (kb == ShapeKind::Compound) {
      Affine3A child = b.world_trans * b.shape.compound.child_trans;
      if (!b.shape.compound.child_shape.get_aabb(child).intersects(
              a.shape.get_aabb(a.world_trans))) {
        return ContactOutcome::ReserveSlot;
      }
      return points_or_slot(compound_after_child_gate(w, b, b.shape.compound,
                                                      child, a, callback, out));
    }
    return ContactOutcome::ReserveSlot;
  case ShapeKind::Compound:
    if (kb == ShapeKind::StaticPlane || kb == ShapeKind::TriangleMesh ||
        kb == ShapeKind::ConvexHull) {
      Affine3A child = a.world_trans * a.shape.compound.child_trans;
      if (!a.shape.compound.child_shape.get_aabb(child).intersects(
              b.shape.get_aabb(b.world_trans))) {
        return ContactOutcome::ReserveSlot;
      }
      return points_or_slot(compound_after_child_gate(w, a, a.shape.compound,
                                                      child, b, callback, out));
    }
    if (kb == ShapeKind::Sphere) {
      return sphere_obb(b, b.shape.sphere, a, a.shape.compound, callback, out);
    }
    return ContactOutcome::ReserveSlot;
  case ShapeKind::ConvexHull:
    if (kb == ShapeKind::StaticPlane) {
      BodyWrapper wrap{&a, a.world_trans, nullptr};
      return points_or_slot(
          convex_plane(w, wrap, b, b.shape.plane, callback, out));
    }
    if (kb == ShapeKind::Compound) {
      Affine3A child = b.world_trans * b.shape.compound.child_trans;
      if (!b.shape.compound.child_shape.get_aabb(child).intersects(
              a.shape.get_aabb(a.world_trans))) {
        return ContactOutcome::ReserveSlot;
      }
      return points_or_slot(compound_after_child_gate(w, b, b.shape.compound,
                                                      child, a, callback, out));
    }
    if (kb == ShapeKind::Sphere) {
      BodyWrapper wrap{&a, a.world_trans, nullptr};
      return points_or_slot(convex_convex(w, wrap, b, callback, out));
    }
    return ContactOutcome::ReserveSlot;
  }
  return ContactOutcome::ReserveSlot;
}

RS_HD void empty_manifold_bodies(const World &w, uint32_t a_idx, uint32_t b_idx,
                                 uint32_t &body0, uint32_t &body1) {
  ShapeKind ka = w.body(a_idx).shape.kind;
  ShapeKind kb = w.body(b_idx).shape.kind;
  bool swap = false;
  if (ka == ShapeKind::StaticPlane) {
    swap = true;
  } else if (ka == ShapeKind::Sphere && kb == ShapeKind::Compound) {
    swap = true;
  } else if (ka == ShapeKind::Sphere && kb == ShapeKind::TriangleMesh) {
    swap = false;
  } else if (ka == ShapeKind::TriangleMesh &&
             (kb == ShapeKind::Sphere || kb == ShapeKind::ConvexHull)) {
    swap = true;
  } else if (ka == ShapeKind::TriangleMesh && kb == ShapeKind::Compound) {
    swap = true;
  } else if (ka == ShapeKind::ConvexHull && kb == ShapeKind::Compound) {
    swap = true;
  }
  body0 = swap ? b_idx : a_idx;
  body1 = swap ? a_idx : b_idx;
}

enum class PairPlan : uint8_t {
  Skip,
  Release,
  RetainPlane,
  MeshConvex,
  Gate,
  CompoundPair,
  Inner
};

struct PairSetup {
  PairPlan plan;
  int compound_side;
  Affine3A child_world;
};

inline constexpr uint32_t k_max_gate_jobs = 16;
inline constexpr uint32_t k_max_gate_triangles = 256;

enum class GateTarget : uint8_t { Plane, Mesh, Leader };

struct GateJob {
  uint32_t pair;
  uint32_t memo_owner;
  uint32_t memo_mesh;
  int compound_side;
  bool computed;
  bool has_fresh;
  GateTarget target;
  bool items_complete;
  uint32_t first_item;
  uint32_t num_items;
  const TriangleShape *tris;
  const BvhView *bvh;
  const RigidBody *mesh_obj;
  GateMeshParams params;
  GateTriangleRejects rejects;
  PersistentManifold fresh;
};

struct GateItems {
  uint32_t count;
  uint8_t job[k_max_gate_triangles];
  uint32_t tri_idx[k_max_gate_triangles];
  TriangleTest test[k_max_gate_triangles];
  BoxTriangleContact contact[k_max_gate_triangles];
};

struct GateLeafSink {
  GateItems *items;
  uint8_t job_idx;
  uint32_t count;
  bool complete;

  RS_HD void process_node(uint32_t triangle_idx) {
    if (count >= k_max_gate_triangles) {
      complete = false;
      return;
    }
    items->job[count] = job_idx;
    items->tri_idx[count] = triangle_idx;
    ++count;
  }
};

RS_HD PairSetup plan_pair(const World &w, const BroadphaseProxy &proxy0,
                          const BroadphaseProxy &proxy1) {
  PairSetup setup{PairPlan::Skip, -1, Affine3A::identity()};
  uint32_t rb0_idx = proxy0.client_obj_idx;
  uint32_t rb1_idx = proxy1.client_obj_idx;
  const RigidBody &rb0 = w.body(rb0_idx);
  const RigidBody &rb1 = w.body(rb1_idx);
  if ((!rb0.is_active() && !rb1.is_active()) ||
      !w.has_contact_response(rb0_idx) || !w.has_contact_response(rb1_idx)) {
    return setup;
  }
  bool c0 = rb0.shape.kind == ShapeKind::Compound;
  bool c1 = rb1.shape.kind == ShapeKind::Compound;
  if (c0 && c1) {
    setup.plan = PairPlan::CompoundPair;
    return setup;
  }
  if (c0 && !c1) {
    setup.compound_side = 0;
  } else if (c1 && !c0) {
    setup.compound_side = 1;
  }
  if (setup.compound_side >= 0) {
    const RigidBody &compound_obj = setup.compound_side == 0 ? rb0 : rb1;
    const RigidBody &other_obj = setup.compound_side == 0 ? rb1 : rb0;
    setup.child_world =
        compound_obj.world_trans * compound_obj.shape.compound.child_trans;
    Aabb child_aabb =
        compound_obj.shape.compound.child_shape.get_aabb(setup.child_world);
    const BroadphaseProxy &other_proxy =
        setup.compound_side == 0 ? proxy1 : proxy0;
    Aabb other_aabb = other_obj.is_static_obj()
                          ? other_proxy.aabb
                          : other_obj.shape.get_aabb(other_obj.world_trans);
    if (!child_aabb.intersects(other_aabb)) {
      setup.plan = other_obj.shape.kind == ShapeKind::StaticPlane
                       ? PairPlan::RetainPlane
                       : PairPlan::Release;
      return setup;
    }
  }
  if (is_mesh_convex_pair(rb0, rb1)) {
    setup.plan = PairPlan::MeshConvex;
    return setup;
  }
  if (setup.compound_side >= 0) {
    ShapeKind other_kind = (setup.compound_side == 0 ? rb1 : rb0).shape.kind;
    if (other_kind == ShapeKind::StaticPlane ||
        other_kind == ShapeKind::TriangleMesh ||
        other_kind == ShapeKind::ConvexHull) {
      setup.plan = PairPlan::Gate;
      return setup;
    }
  }
  setup.plan = PairPlan::Inner;
  return setup;
}

template <typename Callback>
RS_HD bool gate_narrowphase(const World &w, const BroadphaseProxy &proxy0,
                            const BroadphaseProxy &proxy1,
                            const PairSetup &setup, Callback &callback,
                            PersistentManifold &fresh) {
  const RigidBody &rb0 = w.body(proxy0.client_obj_idx);
  const RigidBody &rb1 = w.body(proxy1.client_obj_idx);
  const RigidBody &compound_obj = setup.compound_side == 0 ? rb0 : rb1;
  const RigidBody &other_obj = setup.compound_side == 0 ? rb1 : rb0;
  return compound_after_child_gate(w, compound_obj, compound_obj.shape.compound,
                                   setup.child_world, other_obj, callback,
                                   fresh);
}

template <typename Callback>
RS_HD void mesh_convex_pair(World &w, uint32_t rb0_idx, uint32_t rb1_idx,
                            Callback &callback) {
  const RigidBody &rb0 = w.body(rb0_idx);
  const RigidBody &rb1 = w.body(rb1_idx);
  int idx = dispatcher_lookup(*w.a, rb0_idx, rb1_idx);
  const RigidBody &convex =
      rb0.shape.kind == ShapeKind::TriangleMesh ? rb1 : rb0;
  const RigidBody &concave =
      rb0.shape.kind == ShapeKind::TriangleMesh ? rb0 : rb1;
  if (idx < 0) {
    idx = dispatcher_insert_empty(w, convex, concave);
    if (idx < 0) {
      return;
    }
  }
  PersistentManifold &m = w.a->manifolds[idx];
  process_mesh_collision_into(w, convex, concave, m, callback);
  callback.manifold_processed(m, w.body(m.body0_idx), w.body(m.body1_idx));
  push_active(w, idx);
}

template <typename Callback>
RS_HD bool
box_mesh_listed_into(const RigidBody &compound_obj, const RigidBody &other,
                     const GateJob &job, const GateItems &items,
                     PersistentManifold &manifold, Callback &callback) {
  manifold.refresh_contact_points(compound_obj, other);
  GateManifoldBuilder<Callback> builder(&manifold, &compound_obj, &other,
                                        job.tris, &callback);
  for (uint32_t k = job.first_item; k < job.first_item + job.num_items; ++k) {
    if (items.test[k] == TriangleTest::Hit) {
      builder.add(items.tri_idx[k], items.contact[k]);
    }
  }
  return builder.finish();
}

template <typename Callback>
RS_HD void box_mesh_pair(World &w, const PairSetup &setup, uint32_t rb0_idx,
                         uint32_t rb1_idx, int cached_idx,
                         const GateJob *listed, Callback &callback) {
  const RigidBody &compound_obj =
      w.body(setup.compound_side == 0 ? rb0_idx : rb1_idx);
  const RigidBody &other = w.body(setup.compound_side == 0 ? rb1_idx : rb0_idx);
  int idx = cached_idx;
  if (idx < 0) {
    idx = dispatcher_insert_empty(w, compound_obj, other);
    if (idx < 0) {
      return;
    }
  }
  PersistentManifold &m = w.a->manifolds[idx];
  bool added = listed
                   ? box_mesh_listed_into(compound_obj, other, *listed,
                                          callback.gate_items(), m, callback)
                   : box_mesh_into(w, compound_obj, compound_obj.shape.compound,
                                   setup.child_world, other, m, callback);
  if (!added) {
    for (int i = 0; i < m.num_points; ++i) {
      callback.contact_processed(m.points[i], compound_obj, other);
    }
  }
  callback.manifold_processed(m, compound_obj, other);
  push_active(w, idx);
}

template <typename Callback>
RS_HD void finish_pair(World &w, uint32_t rb0_idx, uint32_t rb1_idx,
                       const PersistentManifold *fresh, Callback &callback) {
  int cached_idx = dispatcher_lookup(*w.a, rb0_idx, rb1_idx);
  int active_idx;
  if (cached_idx >= 0) {
    PersistentManifold &m = w.a->manifolds[cached_idx];
    if (m.num_points == 0 && fresh == nullptr) {
      push_active(w, cached_idx);
      return;
    }
    const RigidBody &body0 = w.body(m.body0_idx);
    const RigidBody &body1 = w.body(m.body1_idx);
    bool sphere_plane = body0.shape.kind == ShapeKind::Sphere &&
                        body1.shape.kind == ShapeKind::StaticPlane;
    if (fresh != nullptr && sphere_plane) {
      m.merge_contact_points(*fresh);
    }
    if (m.num_points != 0) {
      m.refresh_contact_points(body0, body1);
    }
    if (fresh == nullptr) {
      for (int i = 0; i < m.num_points; ++i) {
        ManifoldPoint point = m.points[i];
        callback.contact_processed(point, body0, body1);
      }
    } else if (!sphere_plane) {
      m.merge_contact_points(*fresh);
    }
    active_idx = cached_idx;
  } else if (fresh != nullptr) {
    active_idx = dispatcher_insert(w, *fresh);
  } else {
    uint32_t b0, b1;
    empty_manifold_bodies(w, rb0_idx, rb1_idx, b0, b1);
    active_idx = dispatcher_insert_empty(w, w.body(b0), w.body(b1));
  }
  if (active_idx < 0) {
    return;
  }
  const PersistentManifold &m = w.a->manifolds[active_idx];
  callback.manifold_processed(m, w.body(m.body0_idx), w.body(m.body1_idx));
  push_active(w, active_idx);
}

template <typename Callback>
RS_HD void compound_pair(World &w, uint32_t rb0_idx, uint32_t rb1_idx,
                         Callback &callback) {
  const RigidBody &rb0 = w.body(rb0_idx);
  const RigidBody &rb1 = w.body(rb1_idx);
  const CompoundShape &a = rb0.shape.compound;
  const CompoundShape &b = rb1.shape.compound;
  Affine3A child_a = rb0.world_trans * a.child_trans;
  Affine3A child_b = rb1.world_trans * b.child_trans;
  if (!a.child_shape.get_aabb(child_a).intersects(
          b.child_shape.get_aabb(child_b))) {
    dispatcher_release_manifold(w, rb0_idx, rb1_idx);
    return;
  }
  PersistentManifold fresh;
  bool has_fresh = false;
  if (compound_child_bounds_overlap_in_a(rb0, a, rb1, b)) {
    int cached_idx = dispatcher_lookup(*w.a, rb0_idx, rb1_idx);
    if (cached_idx >= 0) {
      PersistentManifold &m = w.a->manifolds[cached_idx];
      if (m.body0_idx == rb0_idx && m.body1_idx == rb1_idx) {
        m.refresh_contact_points(rb0, rb1);
        obb_obb_add_contacts(rb0, a, rb1, b, child_a, child_b, callback, m);
        m.refresh_contact_points(rb0, rb1);
        callback.manifold_processed(m, rb0, rb1);
        push_active(w, cached_idx);
        return;
      }
    }
    has_fresh = obb_obb_after_child_gate(rb0, a, rb1, b, child_a, child_b,
                                         callback, fresh);
  } else if (dispatcher_lookup(*w.a, rb0_idx, rb1_idx) < 0) {
    return;
  }
  finish_pair(w, rb0_idx, rb1_idx, has_fresh ? &fresh : nullptr, callback);
}

RS_HD void gate_job_setup(const World &w, uint32_t pair_idx,
                          const PairSetup &setup, GateJob &job) {
  job.pair = pair_idx;
  BroadphasePair pair = w.a->pairs[pair_idx];
  const BroadphaseProxy &proxy0 = w.proxy(pair.proxy0);
  const BroadphaseProxy &proxy1 = w.proxy(pair.proxy1);
  const RigidBody &rb0 = w.body(proxy0.client_obj_idx);
  const RigidBody &rb1 = w.body(proxy1.client_obj_idx);
  job.compound_side = setup.compound_side;
  job.params.box_trans = setup.child_world;
  const RigidBody &compound_obj = setup.compound_side == 0 ? rb0 : rb1;
  const RigidBody &other = setup.compound_side == 0 ? rb1 : rb0;
  job.target = other.shape.kind == ShapeKind::StaticPlane ? GateTarget::Plane
                                                          : GateTarget::Leader;
  if (other.shape.kind == ShapeKind::TriangleMesh) {
    job.target = GateTarget::Mesh;
    Affine3A box_in_mesh = box_in_mesh_space(setup.child_world, other);
    const MeshView &mesh = w.mesh(other.shape.mesh);
    job.params = gate_mesh_params(compound_obj, compound_obj.shape.compound,
                                  setup.child_world, box_in_mesh, other);
    job.rejects =
        gate_triangle_rejects(job.params, box_in_mesh, compound_obj, mesh);
    job.mesh_obj = &other;
    job.tris = mesh.tris;
    job.bvh = &mesh.bvh;
    job.memo_owner = compound_obj.world_array_idx - w.num_static();
    job.memo_mesh = other.shape.mesh.mesh_idx;
  }
}

RS_HD void gate_collect_job_serial(GateJob &job, uint32_t job_idx,
                                   GateItems &items) {
  GateLeafSink sink{&items, static_cast<uint8_t>(job_idx), items.count, true};
  job.bvh->report_aabb_overlapping_node(sink, job.params.local_convex_aabb);
  job.items_complete = sink.complete;
  job.first_item = items.count;
  job.num_items = sink.count - items.count;
  items.count = sink.count;
}

RS_HD void gate_test_item(const GateJob *jobs, GateItems &items, uint32_t k,
                          Epa2 &epa) {
  const GateJob &job = jobs[items.job[k]];
  uint32_t tri_idx = items.tri_idx[k];
  const TriangleShape &tri = job.tris[tri_idx];
  if (!gate_triangle_overlaps(job.params, tri) ||
      gate_triangle_rejected(job.params, job.rejects, tri, tri_idx)) {
    items.test[k] = TriangleTest::Miss;
    return;
  }
  items.test[k] = gate_triangle_gjk<PenetrationSolve::Deferred>(
      job.params, job.mesh_obj->world_trans, tri, epa, items.contact[k]);
}

RS_HD void gate_finish_deferred_items(const GateJob *jobs, GateItems &items,
                                      Epa2 &epa) {
  for (uint32_t k = 0; k < items.count; ++k) {
    if (items.test[k] != TriangleTest::NeedsEpa) {
      continue;
    }
    const GateJob &job = jobs[items.job[k]];
    items.test[k] = gate_triangle_gjk<PenetrationSolve::Inline>(
        job.params, job.mesh_obj->world_trans, job.tris[items.tri_idx[k]], epa,
        items.contact[k]);
  }
}

template <typename Callback>
RS_HD void dispatch_compute_jobs(const World &w, Callback &callback,
                                 uint32_t num_jobs, uint32_t first,
                                 uint32_t stride) {
  GateJob *jobs = callback.gate_jobs();
  for (uint32_t j = first; j < num_jobs; j += stride) {
    GateJob &job = jobs[j];
    if (job.target != GateTarget::Plane) {
      job.computed = false;
      continue;
    }
    BroadphasePair pair = w.a->pairs[job.pair];
    const BroadphaseProxy &proxy0 = w.proxy(pair.proxy0);
    const BroadphaseProxy &proxy1 = w.proxy(pair.proxy1);
    Callback job_callback = callback.job_tracker(j);
    job.has_fresh = gate_narrowphase(
        w, proxy0, proxy1,
        {PairPlan::Gate, job.compound_side, job.params.box_trans}, job_callback,
        job.fresh);
    job.computed = !callback.job_overflowed(j);
  }
}

enum class PlanSource : uint8_t { Precomputed, Inline };

template <typename Callback>
RS_HDI void dispatch_pair(World &w, Callback &callback, uint32_t i,
                          uint32_t num_jobs, PlanSource source,
                          uint32_t &next_job) {
  const PairPlan *plans = callback.pair_plans();
  const GateJob *jobs = callback.gate_jobs();
  if (source == PlanSource::Precomputed && plans[i] == PairPlan::Skip) {
    return;
  }
  BroadphasePair pair = w.a->pairs[i];
  const BroadphaseProxy &proxy0 = w.proxy(pair.proxy0);
  const BroadphaseProxy &proxy1 = w.proxy(pair.proxy1);
  uint32_t rb0_idx = proxy0.client_obj_idx;
  uint32_t rb1_idx = proxy1.client_obj_idx;
  PairSetup setup = source == PlanSource::Inline
                        ? plan_pair(w, proxy0, proxy1)
                        : PairSetup{plans[i], -1, Affine3A::identity()};
  switch (setup.plan) {
  case PairPlan::Skip:
    break;
  case PairPlan::Release:
    dispatcher_release_manifold(w, rb0_idx, rb1_idx);
    break;
  case PairPlan::RetainPlane:
    finish_pair(w, rb0_idx, rb1_idx, nullptr, callback);
    break;
  case PairPlan::MeshConvex:
    mesh_convex_pair(w, rb0_idx, rb1_idx, callback);
    break;
  case PairPlan::Gate: {
    const GateJob *listed = nullptr;
    if (next_job < num_jobs && jobs[next_job].pair == i) {
      uint32_t j = next_job++;
      if (jobs[j].computed) {
        callback.replay_job(j);
        finish_pair(w, rb0_idx, rb1_idx,
                    jobs[j].has_fresh ? &jobs[j].fresh : nullptr, callback);
        break;
      }
      if (jobs[j].target == GateTarget::Mesh && jobs[j].items_complete) {
        listed = &jobs[j];
      }
    }
    if (listed != nullptr) {
      setup.compound_side = listed->compound_side;
    } else if (source == PlanSource::Precomputed) {
      setup = plan_pair(w, proxy0, proxy1);
    }
    uint32_t compound_idx = setup.compound_side == 0 ? rb0_idx : rb1_idx;
    uint32_t other_idx = setup.compound_side == 0 ? rb1_idx : rb0_idx;
    if (w.body(other_idx).shape.kind == ShapeKind::TriangleMesh) {
      int cached_idx = dispatcher_lookup(*w.a, rb0_idx, rb1_idx);
      if (cached_idx < 0 ||
          w.a->manifolds[cached_idx].body0_idx == compound_idx) {
        box_mesh_pair(w, setup, rb0_idx, rb1_idx, cached_idx, listed, callback);
        break;
      }
    }
    if (listed != nullptr) {
      setup = plan_pair(w, proxy0, proxy1);
    }
    PersistentManifold fresh;
    bool has_fresh =
        gate_narrowphase(w, proxy0, proxy1, setup, callback, fresh);
    finish_pair(w, rb0_idx, rb1_idx, has_fresh ? &fresh : nullptr, callback);
    break;
  }
  case PairPlan::CompoundPair:
    compound_pair(w, rb0_idx, rb1_idx, callback);
    break;
  case PairPlan::Inner: {
    PersistentManifold fresh;
    ContactOutcome outcome = process_collision_inner(
        w, w.body(rb0_idx), w.body(rb1_idx), callback, fresh);
    if (outcome == ContactOutcome::NoSlot &&
        dispatcher_lookup(*w.a, rb0_idx, rb1_idx) < 0) {
      break;
    }
    finish_pair(w, rb0_idx, rb1_idx,
                outcome == ContactOutcome::Points ? &fresh : nullptr, callback);
    break;
  }
  }
}

RS_HD uint32_t ball_pair_static_body(const World &w, uint32_t pair_idx,
                                     uint32_t ball_idx) {
  BroadphasePair pair = w.a->pairs[pair_idx];
  uint32_t rb0_idx = w.proxy(pair.proxy0).client_obj_idx;
  uint32_t rb1_idx = w.proxy(pair.proxy1).client_obj_idx;
  return rb0_idx == ball_idx ? rb1_idx : rb0_idx;
}

RS_HD uint32_t next_ball_pair_by_static_body(const World &w, uint32_t ball_idx,
                                             bool first, uint32_t &previous) {
  uint32_t next = 0;
  uint32_t next_body = UINT32_MAX;
  for (uint32_t i = 0; i < w.a->num_pairs; ++i) {
    uint32_t body = ball_pair_static_body(w, i, ball_idx);
    if ((first || body > previous) && body < next_body) {
      next = i;
      next_body = body;
    }
  }
  previous = next_body;
  return next;
}

RS_HD bool pair_joins_static(const World &w, uint32_t pair_idx,
                             uint32_t handle) {
  BroadphasePair pair = w.a->pairs[pair_idx];
  uint32_t other;
  if (pair.proxy0 == handle) {
    other = pair.proxy1;
  } else if (pair.proxy1 == handle) {
    other = pair.proxy0;
  } else {
    return false;
  }
  return w.body(w.proxy(other).client_obj_idx).is_static_obj();
}

RS_HD bool dispatch_wake_touched_ball(World &w, uint32_t ball_idx) {
  RigidBody &ball = w.dyn_body(ball_idx);
  if (ball.activation != ActivationState::Sleeping) {
    return false;
  }
  const ArenaPhysics &a = *w.a;
  for (uint32_t i = 0; i < a.num_active; ++i) {
    const PersistentManifold &m = a.manifolds[a.active[i]];
    uint32_t other;
    if (m.body0_idx == ball_idx) {
      other = m.body1_idx;
    } else if (m.body1_idx == ball_idx) {
      other = m.body0_idx;
    } else {
      continue;
    }
    if (m.num_points != 0 && w.body(other).user_idx == UserInfoType::Car) {
      ball.force_activate();
      return true;
    }
  }
  return false;
}

template <typename Callback>
RS_HD void dispatch_apply_pairs(World &w, Callback &callback, uint32_t num_jobs,
                                PlanSource source, uint32_t ball_idx) {
  uint32_t num_pairs = w.a->num_pairs;
  bool by_static_body = num_pairs > 1 && w.a->num_dyn_bodies == 1 &&
                        w.a->dyn_bodies[0].user_idx == UserInfoType::Ball;
  uint32_t ball_handle = w.body(ball_idx).broadphase_handle;
  bool ball_woken = false;
  for (;;) {
    uint32_t next_job = 0;
    uint32_t previous = 0;
    for (uint32_t k = 0; k < num_pairs; ++k) {
      uint32_t i = k;
      if (ball_woken) {
        if (!pair_joins_static(w, k, ball_handle)) {
          continue;
        }
      } else if (by_static_body) {
        i = next_ball_pair_by_static_body(w, w.a->dyn_bodies[0].world_array_idx,
                                          k == 0, previous);
      }
      dispatch_pair(w, callback, i, ball_woken ? 0 : num_jobs,
                    ball_woken ? PlanSource::Inline : source, next_job);
    }
    if (ball_woken || !dispatch_wake_touched_ball(w, ball_idx)) {
      break;
    }
    ball_woken = true;
  }
}

RS_HD Aabb collision_body_aabb(const RigidBody &obj) {
  const Vec3A cbt = Vec3A::splat(k_contact_breaking_threshold);
  Aabb aabb = obj.shape.get_aabb(obj.world_trans);
  Aabb aabb2 = obj.shape.get_aabb(obj.interp_world_trans);
  return {aabb.min.min(aabb2.min) - cbt, aabb.max.max(aabb2.max) + cbt};
}

RS_HDI void collision_apply_aabbs(World &w, const Aabb *aabbs) {
  ArenaPhysics &a = *w.a;
  a.pair_order_closed = true;
  QuantizedAabb held[k_max_dyn_bodies];
  for (uint32_t i = 0; i < a.num_dyn_bodies; ++i) {
    uint16_t handle = static_cast<uint16_t>(a.dyn_bodies[i].broadphase_handle);
    held[i] = sweep_held_bounds(a, handle);
    w.dyn_proxy(handle).aabb = aabbs[i];
  }
  PlanePairs planes = sweep_plane_pairs(w);
  uint8_t overlapped_planes[k_max_dyn_bodies];
  bool sorted = false;
  for (uint32_t i = 0; i < a.num_dyn_bodies; ++i) {
    uint16_t handle = static_cast<uint16_t>(a.dyn_bodies[i].broadphase_handle);
    grid_update_dynamic(w, handle, aabbs[i].min);
    QuantizedAabb bounds = sweep_quantize_aabb(aabbs[i]);
    sorted |= sweep_set_bounds(w, handle, held[i], bounds);
    overlapped_planes[i] = overlapped_plane_bits(*w.s, bounds.min, bounds.max);
  }
  if (sorted) {
    planes = sweep_plane_pairs(w);
  }
  sweep_reconcile_plane_pairs(w, planes, overlapped_planes);
}

RS_HD void collision_update_aabbs(World &w) {
  Aabb aabbs[k_max_dyn_bodies];
  for (uint32_t i = 0; i < w.a->num_dyn_bodies; ++i) {
    aabbs[i] = collision_body_aabb(w.a->dyn_bodies[i]);
  }
  collision_apply_aabbs(w, aabbs);
}

}
