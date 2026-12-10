#pragma once

#include <cstdint>

#include "rsc/bullet/gjk.hpp"
#include "rsc/bullet/shapes.hpp"
#include "rsc/math/shared.hpp"
#include "rsc/math/vec.hpp"

namespace rsc {

inline constexpr float k_wheel_ray_hit_radius = 0.001f;
inline constexpr uint32_t k_wheel_ray_max_iterations = 64;

RS_HDI bool wheel_ray_casts_directly(ShapeKind kind) {
  return kind == ShapeKind::Compound || kind == ShapeKind::Sphere;
}

RS_HDI Aabb padded_wheel_ray_bounds(Vec3A center, Vec3A half) {
  Vec3A padding = Vec3A::splat(k_wheel_ray_hit_radius);
  return {center - half - padding, center + half + padding};
}

RS_HDI bool wheel_rays_miss(const Aabb &rays, const Aabb &bounds) {
  return (rays.max.cmplt(bounds.min) | rays.min.cmpgt(bounds.max)).any();
}

struct WheelRayCar {
  static constexpr float k_rel_error2 = 1.0e-6f;
  static constexpr uint32_t k_max_gjk_iterations = 1000;

  Vec3A pos;
  Vec3A center;
  Mat3A basis;
  Vec3A inner;
  float margin;
  Vec3A extent;
  Vec3A local_min;
  Vec3A local_max;

  RS_HD static WheelRayCar make(const CompoundShape &compound,
                                const Affine3A &pose) {
    Vec3A inner = compound.child_shape.half_extents;
    float margin = compound.child_shape.margin;
    Vec3A offset = compound.child_trans.translation;
    Vec3A half_with_margin = inner + margin;
    return {pose.translation,
            pose.translation + pose.matrix3 * offset,
            pose.matrix3,
            inner,
            margin,
            pose.matrix3.abs() * half_with_margin,
            offset - half_with_margin,
            offset + half_with_margin};
  }

  RS_HD Aabb padded_bounds() const {
    return padded_wheel_ray_bounds(center, extent);
  }

  RS_HD bool closest(Vec3A point_a, Vec3A box_origin, bool &has_result,
                     float &out_distance, Vec3A &out_normal) const {
    Vec3A offset = (point_a + box_origin) * 0.5f;
    Vec3A local_a = point_a - offset;
    Vec3A local_b = box_origin - offset;
    float total_margin = 0.0f + margin;
    Vec3A axis{0.0f, 1.0f, 0.0f};
    float squared_distance = 1.0e18f;
    VoronoiSimplexSolver simplex;
    simplex.init();
    bool check_simplex = false;
    uint32_t iterations = 0;
    Vec3A p_world = Vec3A::zero() + local_a;
    for (;;) {
      Vec3A sep_b = basis.transpose_mul_vec3a(axis);
      Vec3A q_local = Vec3A::select(sep_b.cmpge(Vec3A::zero()), inner, -inner);
      Vec3A q_world = basis * q_local + local_b;
      Vec3A w = p_world - q_world;
      float delta = axis.dot(w);
      if (delta > 0.0f && delta * delta > squared_distance * 1.0e18f) {
        check_simplex = true;
        break;
      }
      if (simplex.in_simplex(w)) {
        check_simplex = true;
        break;
      }
      float f0 = squared_distance - delta;
      float f1 = squared_distance * k_rel_error2;
      if (f0 <= f1) {
        check_simplex = true;
        break;
      }
      simplex.add_vertex(w, p_world, q_world);
      Vec3A new_axis;
      if (!simplex.closest(new_axis)) {
        check_simplex = true;
        break;
      }
      float new_axis_len_sq = new_axis.length_squared();
      if (new_axis_len_sq < k_rel_error2) {
        axis = new_axis;
        check_simplex = true;
        break;
      }
      float previous_squared_distance = squared_distance;
      squared_distance = new_axis_len_sq;
      if (previous_squared_distance - squared_distance <=
          k_f32_epsilon * previous_squared_distance) {
        check_simplex = true;
        break;
      }
      axis = new_axis;
      ++iterations;
      if (iterations > k_max_gjk_iterations || simplex.full_simplex()) {
        break;
      }
    }
    if (!check_simplex) {
      return has_result;
    }
    float len_sq = axis.length_squared();
    if (!(len_sq > k_f32_epsilon * k_f32_epsilon)) {
      return has_result;
    }
    float rlen = 1.0f / sqrt_f32(len_sq);
    Vec3A normal = axis * rlen;
    float distance = (1.0f / rlen) - total_margin;
    if (!(distance < 0.0f || distance * distance < 1.0e18f)) {
      return has_result;
    }
    Vec3A a_min = local_a - Vec3A::zero();
    Vec3A a_max = local_a + Vec3A::zero();
    Vec3A b_min = local_b - extent;
    Vec3A b_max = local_b + extent;
    Vec3A pos_a = (a_max + a_min) * 0.5f;
    Vec3A pos_b = (b_min + b_max) * 0.5f;
    if ((pos_a - pos_b).dot(normal) < 0.0f) {
      normal = -normal;
    }
    if (distance < out_distance) {
      has_result = true;
      out_normal = normal;
      out_distance = distance;
    }
    return has_result;
  }

  RS_HD bool segment_reaches_box(Vec3A from, Vec3A to) const {
    Vec3A lf = basis.transpose_mul_vec3a(from - pos);
    Vec3A lt = basis.transpose_mul_vec3a(to - pos);
    BVec3 below = lf.cmplt(local_min) & lt.cmplt(local_min);
    BVec3 above = lf.cmpgt(local_max) & lt.cmpgt(local_max);
    if ((below | above).any()) {
      return false;
    }
    Vec3A delta = lt - lf;
    float dir_len = sqrt_f32(delta.length_squared());
    if (!(dir_len > 0.0f)) {
      return false;
    }
    Vec3A dir = delta * (1.0f / dir_len);
    float lambda_max = dir.dot(delta);
    Vec3A inv = Vec3A::select(dir.cmpeq(Vec3A::zero()), Vec3A::splat(1.0e30f),
                              dir.recip());
    BVec3 negative = inv.cmplt(Vec3A::zero());
    Vec3A entry = (Vec3A::select(negative, local_max, local_min) - lf) * inv;
    Vec3A exit = (Vec3A::select(negative, local_min, local_max) - lf) * inv;
    float tmin = entry.x;
    float tmax = exit.x;
    const float t0s[2] = {entry.y, entry.z};
    const float t1s[2] = {exit.y, exit.z};
    for (int k = 0; k < 2; ++k) {
      if (tmin > t1s[k] || t0s[k] > tmax) {
        return false;
      }
      if (t0s[k] > tmin) {
        tmin = t0s[k];
      }
      if (t1s[k] < tmax) {
        tmax = t1s[k];
      }
    }
    return tmin < lambda_max && tmax > 0.0f;
  }

  RS_HD bool cast(Vec3A from, Vec3A to, ConvexCastResult &out) const {
    if (!segment_reaches_box(from, to)) {
      return false;
    }
    Vec3A r = to - from;
    bool has_result = false;
    float dist = 1.0e18f;
    Vec3A n = Vec3A::zero();
    if (!closest(from, center, has_result, dist, n)) {
      return false;
    }
    float lambda = 0.0f;
    uint32_t iterations = 0;
    for (;;) {
      if (dist <= k_wheel_ray_hit_radius) {
        if (0.0f <= r.dot(n)) {
          return false;
        }
        break;
      }
      ++iterations;
      if (iterations > k_wheel_ray_max_iterations) {
        return false;
      }
      float next_lambda = lambda - dist / r.dot(n);
      if (next_lambda > 1.0f || next_lambda < 0.0f || next_lambda <= lambda) {
        return false;
      }
      float s = 1.0f - next_lambda;
      Vec3A point_a = next_lambda * to + s * from;
      Vec3A box_origin = next_lambda * center + s * center;
      if (!closest(point_a, box_origin, has_result, dist, n)) {
        return false;
      }
      lambda = next_lambda;
      if (!(0.0f <= dist)) {
        break;
      }
    }
    float n_len_sq = n.length_squared();
    if (!(n_len_sq > 1.0e-4f) || !(lambda < 1.0f)) {
      return false;
    }
    out = {n * (1.0f / sqrt_f32(n_len_sq)), lambda};
    return true;
  }
};

RS_HD bool wheel_ray_sphere_closest(Vec3A point, Vec3A center, float radius,
                                    float &dist, Vec3A &normal) {
  Vec3A offset = (point + center) * 0.5f;
  Vec3A w = (point - offset) - (center - offset);
  float len_sq = w.length_squared();
  if (!(len_sq > k_f32_epsilon * k_f32_epsilon)) {
    return false;
  }
  float rlen = 1.0f / sqrt_f32(len_sq);
  dist = (1.0f / rlen) - radius;
  normal = w * rlen;
  return true;
}

RS_HD bool wheel_ray_vs_sphere(Vec3A from, Vec3A to, Vec3A center, float radius,
                               ConvexCastResult &out) {
  Vec3A delta = to - from;
  float dist;
  Vec3A normal;
  if (!wheel_ray_sphere_closest(from, center, radius, dist, normal)) {
    return false;
  }
  float lambda = 0.0f;
  float last_lambda = 0.0f;
  uint32_t iteration = 0;
  while (dist > k_wheel_ray_hit_radius) {
    ++iteration;
    if (iteration > k_wheel_ray_max_iterations) {
      return false;
    }
    lambda -= dist / delta.dot(normal);
    if (lambda > 1.0f || lambda < 0.0f || lambda <= last_lambda) {
      return false;
    }
    last_lambda = lambda;
    Vec3A point = from * (1.0f - lambda) + to * lambda;
    Vec3A moved_center = center * lambda + center * (1.0f - lambda);
    float next_dist;
    Vec3A next_normal;
    if (!wheel_ray_sphere_closest(point, moved_center, radius, next_dist,
                                  next_normal)) {
      return false;
    }
    if (next_dist < 0.0f) {
      out = {next_normal, last_lambda};
      return true;
    }
    dist = next_dist;
    normal = next_normal;
  }
  if (normal.dot(delta) >= 0.0f) {
    return false;
  }
  out = {normal, lambda};
  return true;
}

RS_HD bool wheel_ray_vs_ball(Vec3A from, Vec3A to, Vec3A center, float radius,
                             ConvexCastResult &out) {
  Vec3A ball_delta = center - from;
  Vec3A ray_delta = to - from;
  float max_len = sqrt_f32(ray_delta.length_squared());
  float reject_radius = radius + max_len + 1.0e-4f;
  if (ball_delta.length_squared() > reject_radius * reject_radius) {
    return false;
  }
  ConvexCastResult hit;
  if (!wheel_ray_vs_sphere(from, to, center, radius, hit)) {
    return false;
  }
  float normal_len_sq = hit.normal.length_squared();
  if (normal_len_sq <= 0.0001f) {
    return false;
  }
  if (hit.fraction >= 1.0f) {
    return false;
  }
  out = {hit.normal * (1.0f / sqrt_f32(normal_len_sq)), hit.fraction};
  return true;
}

}
