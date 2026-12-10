#pragma once

#include "rsc/bullet/gjk.hpp"
#include "rsc/bullet/shapes.hpp"
#include "rsc/math/vec.hpp"

namespace rsc {

struct CarToiBox {
  BoxShape shape;

  RS_HD static CarToiBox make(Vec3A half_extents_with_margin) {
    return {BoxShape::make(half_extents_with_margin)};
  }

  RS_HD float angular_motion_disc() const {
    float ex = shape.half_extents.x + shape.margin;
    float ey = shape.half_extents.y + shape.margin;
    float ez = shape.half_extents.z + shape.margin;
    float dx = ex + ex;
    float dy = ey + ey;
    float dz = ez + ez;
    return sqrt_f32((dx * dx + dy * dy) + dz * dz) * 0.5f;
  }
};

struct CarToiContact {
  float distance;
  Vec3A normal;
};

namespace car_toi {

inline constexpr float k_maximum_distance_squared = 1.0e18f;

}

struct CarToiGjkContact {
  bool found;
  CarToiContact contact;

  RS_HD void add_contact_point(Vec3A normal_on_b, Vec3A, float depth) {
    found = true;
    contact = {depth, normal_on_b};
  }
};

RS_HD Vec3A car_toi_bounds_center(const CarToiBox &box, const Affine3A &trans) {
  return CompoundShape::make(box.shape, Affine3A::identity())
      .get_aabb(trans)
      .center();
}

RS_HD bool box_sweep_closest_points(const CarToiBox &shape_a,
                                    const Affine3A &trans_a,
                                    const CarToiBox &shape_b,
                                    const Affine3A &trans_b,
                                    CarToiContact &contact) {
  GjkPairDetector detector;
  detector.init(shape_a.shape.margin, shape_b.shape.margin);
  CarToiGjkContact result{false, {}};
  Epa2 epa;
  detector.get_closest_points(
      trans_a, trans_b, car_toi::k_maximum_distance_squared,
      shape_a.shape.convex(), shape_b.shape.convex(), epa, result);
  if (!result.found) {
    return false;
  }
  Vec3A position_offset = (trans_a.translation + trans_b.translation) * 0.5f;
  Affine3A local_a = trans_a;
  Affine3A local_b = trans_b;
  local_a.translation -= position_offset;
  local_b.translation -= position_offset;
  Vec3A between = car_toi_bounds_center(shape_a, local_a) -
                  car_toi_bounds_center(shape_b, local_b);
  contact = result.contact;
  if ((between.x * contact.normal.x + between.y * contact.normal.y) +
          between.z * contact.normal.z <
      0.0f) {
    contact.normal = -contact.normal;
  }
  return true;
}

}
