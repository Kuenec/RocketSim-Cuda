#pragma once

#include <cstdint>

#include "rsc/bullet/box_triangle_sat.hpp"
#include "rsc/bullet/gjk.hpp"
#include "rsc/bullet/manifold.hpp"
#include "rsc/bullet/world_types.hpp"
#include "rsc/math/vec.hpp"

namespace rsc {

struct BodyWrapper {
  const RigidBody *obj;
  Affine3A world_trans;
  const BoxShape *child_override;

  RS_HD Aabb get_aabb() const {
    if (child_override) {
      return child_override->get_aabb(world_trans);
    }
    return obj->shape.get_aabb(world_trans);
  }
};

RS_HD Vec3A wrapper_supporting_vertex(const World &w, const BodyWrapper &bw,
                                      Vec3A vec) {
  if (bw.child_override) {
    return bw.child_override->convex().support(vec);
  }
  return w.convex_of(bw.obj->shape).support(vec);
}

RS_HD bool support_in_plane_frame(const BodyWrapper &convex,
                                  const Mat3A &plane_basis, Vec3A origin,
                                  Vec3A &in_plane) {
  const Mat3A &basis = convex.world_trans.matrix3;
  Vec3A dir_local = basis.transpose_mul_vec3a(-plane_basis.z_axis);
  Vec3A support;
  if (convex.child_override) {
    support = convex.child_override->convex().support(dir_local);
  } else if (convex.obj->shape.kind == ShapeKind::Sphere) {
    float dir_len_sq = (dir_local.x * dir_local.x + dir_local.y * dir_local.y) +
                       dir_local.z * dir_local.z;
    Vec3A dir_unit = dir_len_sq >= k_f32_epsilon * k_f32_epsilon
                         ? dir_local * (1.0f / sqrt_f32(dir_len_sq))
                         : Vec3A::splat(-1.0f / sqrt_f32(3.0f));
    support = dir_unit * convex.obj->shape.sphere.radius;
  } else {
    return false;
  }
  Mat3A into_plane =
      Mat3A::from_cols(plane_basis.transpose_mul_vec3a(basis.x_axis),
                       plane_basis.transpose_mul_vec3a(basis.y_axis),
                       plane_basis.transpose_mul_vec3a(basis.z_axis));
  Vec3A offset =
      plane_basis.transpose_mul_vec3a(convex.world_trans.translation) +
      plane_basis.transpose_mul_vec3a(-origin);
  in_plane = into_plane * support + offset;
  return true;
}

template <typename Callback>
RS_HD bool convex_plane_after_gate(const World &w, const BodyWrapper &convex,
                                   const RigidBody &plane_obj,
                                   const StaticPlaneShape &plane,
                                   Callback &callback,
                                   PersistentManifold &out) {
  const Affine3A &plane_trans = plane_obj.world_trans;
  float threshold = min_f32(convex.obj->contact_breaking_threshold,
                            plane_obj.contact_breaking_threshold);
  Mat3A frame_basis = plane_contact_basis(plane.contact_frame);
  Vec3A in_plane;
  Vec3A normal;
  Vec3A world_pt;
  float distance;
  if (plane.contact_frame != PlaneContactFrame::None &&
      support_in_plane_frame(convex, frame_basis, plane_trans.translation,
                             in_plane) &&
      in_plane.z < threshold) {
    if (!plane.contains_contact(in_plane, threshold)) {
      return false;
    }
    world_pt = frame_basis * in_plane.with_z(0.0f) + plane_trans.translation;
    normal = frame_basis.z_axis;
    distance = in_plane.z;
  } else {
    Vec3A plane_normal = plane.plane_normal;
    Mat3A plane_in_convex = convex.world_trans.matrix3.transpose();
    Affine3A convex_in_plane{convex.world_trans.matrix3,
                             convex.world_trans.translation -
                                 plane_trans.translation};
    Vec3A vtx =
        wrapper_supporting_vertex(w, convex, plane_in_convex * -plane_normal);
    in_plane = convex_in_plane.transform_point3a(vtx);
    distance = plane_normal.dot(in_plane);
    if (distance >= threshold || !plane.contains_contact(in_plane, threshold)) {
      return false;
    }
    world_pt = (in_plane - distance * plane_normal) + plane_trans.translation;
    normal = plane_normal;
  }
  out = PersistentManifold::make(*convex.obj, plane_obj);
  out.add_contact_point(*convex.obj, plane_obj, normal, world_pt, distance, -1,
                        callback);
  out.refresh_contact_points(*convex.obj, plane_obj);
  return true;
}

template <typename Callback>
RS_HD bool convex_plane(const World &w, const BodyWrapper &convex,
                        const RigidBody &plane_obj,
                        const StaticPlaneShape &plane, Callback &callback,
                        PersistentManifold &out) {
  if (!convex.get_aabb().intersects(plane.aabb_cache)) {
    return false;
  }
  return convex_plane_after_gate(w, convex, plane_obj, plane, callback, out);
}

template <typename Callback> struct ManifoldGjkResult {
  PersistentManifold *manifold;
  const RigidBody *body0;
  const RigidBody *body1;
  Callback *callback;
  int tri_idx;

  RS_HD void add_contact_point(Vec3A normal_on_b, Vec3A point_on_b_world,
                               float depth) {
    manifold->add_contact_point(*body0, *body1, normal_on_b, point_on_b_world,
                                depth, tri_idx, *callback);
  }
};

template <typename Callback>
RS_HDN bool convex_convex(const World &w, const BodyWrapper &a,
                         const RigidBody &b, Callback &callback,
                         PersistentManifold &out) {
  PersistentManifold m = PersistentManifold::make(*a.obj, b);
  float margin_a = a.obj->shape.get_margin();
  float margin_b = b.shape.get_margin();
  float max_dist = margin_a + margin_b + m.contact_breaking_threshold;
  GjkPairDetector detector;
  detector.init(margin_a, margin_b);
  ManifoldGjkResult<Callback> result{&m, a.obj, &b, &callback, -1};
  ConvexShape shape_a = w.convex_of(a.obj->shape);
  ConvexShape shape_b = w.convex_of(b.shape);
  detector.get_closest_points(a.world_trans, b.world_trans, max_dist * max_dist,
                              shape_a, shape_b, callback.epa_workspace(),
                              result);
  if (m.num_points == 0) {
    return false;
  }
  m.refresh_contact_points(*a.obj, b);
  out = m;
  return true;
}

enum class ContactOutcome : uint8_t { Points, ReserveSlot, NoSlot };

RS_HDI ContactOutcome points_or_slot(bool has_points) {
  return has_points ? ContactOutcome::Points : ContactOutcome::ReserveSlot;
}

struct BallCarGjkContact {
  Vec3A normal;
  Vec3A point_on_ball;
  float distance;
};

RS_HDN bool ball_car_gjk_contact(const BoxShape &box_shape,
                                 const Affine3A &box_trans,
                                 const SphereShape &sphere_shape,
                                 const Affine3A &sphere_trans,
                                 float maximum_distance_squared,
                                 BallCarGjkContact &out) {
  constexpr float rel_error2 = 1.0e-6f;
  constexpr int max_iterations = 1000;
  Vec3A position_offset =
      (box_trans.translation + sphere_trans.translation) * 0.5f;
  Affine3A trans_a{box_trans.matrix3, box_trans.translation - position_offset};
  Vec3A q_world = sphere_trans.translation - position_offset;
  float margin_b = sphere_shape.radius;
  float combined_margin = box_shape.margin + margin_b;
  ConvexShape box = box_shape.convex();
  VoronoiSimplexSolver simplex;
  simplex.init();
  Vec3A axis{0.0f, 1.0f, 0.0f};
  float squared_distance = 1.0e30f;
  int iterations = 0;
  for (;;) {
    Vec3A axis_in_a = trans_a.matrix3.transpose_mul_vec3a(-axis);
    Vec3A p_in_a = box.support_without_margin(axis_in_a);
    Vec3A p_world = trans_a.transform_point3a(p_in_a);
    Vec3A wv = p_world - q_world;
    float delta = axis.dot(wv);
    if (delta > 0.0f &&
        delta * delta > squared_distance * maximum_distance_squared) {
      break;
    }
    if (simplex.in_simplex(wv)) {
      break;
    }
    float f0 = squared_distance - delta;
    if (f0 <= squared_distance * rel_error2) {
      break;
    }
    simplex.add_vertex(wv, p_world, q_world);
    Vec3A new_axis = Vec3A::zero();
    if (!simplex.closest(new_axis)) {
      break;
    }
    if (new_axis.length_squared() < rel_error2) {
      axis = new_axis;
      break;
    }
    float previous_squared_distance = squared_distance;
    squared_distance = new_axis.length_squared();
    if (previous_squared_distance - squared_distance <=
        k_f32_epsilon * previous_squared_distance) {
      break;
    }
    axis = new_axis;
    iterations += 1;
    if (iterations > max_iterations || simplex.full_simplex()) {
      return false;
    }
  }
  float len_sqr = axis.length_squared();
  if (len_sqr <= 0.0001f) {
    return false;
  }
  float inv_len = 1.0f / sqrt_f32(len_sqr);
  float s = sqrt_f32(squared_distance);
  if (s <= 0.0f) {
    return false;
  }
  out.normal = axis * inv_len;
  out.point_on_ball =
      simplex.compute_points() + axis * (margin_b / s) + position_offset;
  out.distance = (1.0f / inv_len) - combined_margin;
  if ((box_trans.translation - sphere_trans.translation).dot(out.normal) <
      0.0f) {
    out.normal = -out.normal;
  }
  return true;
}

RS_HD void sphere_penetration(Vec3A box_extents, Vec3A sphere_from_local,
                              float &min_dist, Vec3A &normal) {
  min_dist = box_extents.x - sphere_from_local.x;
  normal = Vec3A{1.0f, 0.0f, 0.0f};
  auto test_face = [&](float face_dist, int axis, float sign) {
    if (face_dist < min_dist) {
      min_dist = face_dist;
      normal = Vec3A::zero();
      normal[axis] = sign;
    }
  };
  test_face(box_extents.x + sphere_from_local.x, 0, -1.0f);
  test_face(box_extents.y - sphere_from_local.y, 1, 1.0f);
  test_face(box_extents.y + sphere_from_local.y, 1, -1.0f);
  test_face(box_extents.z - sphere_from_local.z, 2, 1.0f);
  test_face(box_extents.z + sphere_from_local.z, 2, -1.0f);
}

template <typename Callback>
RS_HDN ContactOutcome sphere_obb(const RigidBody &sphere_obj,
                                 const SphereShape &sphere,
                                 const RigidBody &obb_obj,
                                 const CompoundShape &obb, Callback &callback,
                                 PersistentManifold &out) {
  const Affine3A &sphere_trans = sphere_obj.world_trans;
  Aabb aabb1 = sphere.get_aabb(sphere_trans.translation);
  const Affine3A &org_trans = obb_obj.world_trans;
  Aabb aabb2 = obb.get_aabb(org_trans);
  if (!aabb1.intersects(aabb2)) {
    return ContactOutcome::NoSlot;
  }
  Affine3A child_world = org_trans * obb.child_trans;
  Vec3A box_extents = obb.child_shape.half_extents;
  Vec3A sphere_from_local = child_world.inv_x_form(sphere_trans.translation);
  Vec3A closest = sphere_from_local.clamp(-box_extents, box_extents);
  Vec3A delta = sphere_from_local - closest;
  float dist_sq = delta.length_squared();
  float radius = sphere.radius;
  float box_margin = obb.child_shape.margin;
  PersistentManifold m = PersistentManifold::make(obb_obj, sphere_obj);
  float intersection_dist = radius + box_margin;
  float contact_dist = intersection_dist + m.contact_breaking_threshold;
  if (dist_sq > contact_dist * contact_dist) {
    return delta.abs().max_element() <=
                   intersection_dist + k_sphere_radius_margin
               ? ContactOutcome::ReserveSlot
               : ContactOutcome::NoSlot;
  }
  BallCarGjkContact contact;
  if (!ball_car_gjk_contact(obb.child_shape, child_world, sphere, sphere_trans,
                            contact_dist * contact_dist, contact)) {
    float dist;
    if (dist_sq > k_f32_epsilon) {
      dist = sqrt_f32(dist_sq);
      delta /= dist;
    } else {
      sphere_penetration(box_extents, sphere_from_local, dist, delta);
      dist *= -1.0f;
    }
    Vec3A normal_on_box = child_world.matrix3 * delta;
    contact.distance = dist - intersection_dist;
    contact.normal = -normal_on_box;
    contact.point_on_ball = sphere_trans.translation - normal_on_box * radius;
  }
  m.add_contact_point(obb_obj, sphere_obj, contact.normal,
                      contact.point_on_ball, contact.distance, -1, callback);
  m.refresh_contact_points(obb_obj, sphere_obj);
  if (m.num_points == 0) {
    return ContactOutcome::ReserveSlot;
  }
  out = m;
  return ContactOutcome::Points;
}

}
