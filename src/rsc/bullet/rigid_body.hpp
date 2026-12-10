#pragma once

#include <cstdint>

#include "rsc/bullet/game_rotation.hpp"
#include "rsc/bullet/shapes.hpp"
#include "rsc/math/libm.hpp"
#include "rsc/math/vec.hpp"

namespace rsc {

inline constexpr float k_contact_breaking_threshold = 0.02f;

enum class ActivationState : uint8_t {
  Active,
  Sleeping,
  DisableSimulation,
  WantsDeactivation
};

enum CollisionFlag : uint8_t {
  k_flag_static_object = 1,
  k_flag_custom_material_callback = 1 << 1,
  k_flag_can_sleep = 1 << 2,
  k_flag_no_contact_response = 1 << 3,
  k_flag_no_world_gravity = 1 << 4,
  k_flag_no_angular_motion = 1 << 5,
  k_flag_identity_transform = 1 << 6,
  k_flag_lock_rotation = 1 << 7,
};

enum class UserInfoType : uint8_t { None, Car, Ball, DropshotTile };

RS_HD void integrate_trans_no_rot(Vec3A &cur, Vec3A lin_vel, float time_step) {
  cur += lin_vel * time_step;
}

RS_HD Quat quat_from_axis_angle_simd(Vec3A axis, float angle) {
  float half = angle * 0.5f;
  float s = sinf_glibc(half);
  float c = cosf_glibc(half);
  Vec3A v = axis * s;
  return {v.x, v.y, v.z, c};
}

RS_HD void integrate_trans(Affine3A &cur_trans, Quat &cur_rot,
                           Quat basis_rotation, Vec3A lin_vel, Vec3A ang_vel,
                           float time_step) {
  integrate_trans_no_rot(cur_trans.translation, lin_vel, time_step);
  game_integrate_orientation(cur_trans.matrix3, cur_rot, basis_rotation,
                             ang_vel, time_step);
}

struct RigidBodyConstructionInfo {
  float mass;
  Affine3A start_world_trans;
  Shape collision_shape;
  Vec3A local_inertia;
  float linear_damping;
  float friction;
  float restitution;
  float linear_sleeping_threshold;
  float angular_sleeping_threshold;

  RS_HD static RigidBodyConstructionInfo make(float mass, const Shape &shape) {
    RigidBodyConstructionInfo info;
    info.mass = mass;
    info.start_world_trans = Affine3A::identity();
    info.collision_shape = shape;
    info.local_inertia = Vec3A::zero();
    info.linear_damping = 0.0f;
    info.friction = 0.5f;
    info.restitution = 0.0f;
    info.linear_sleeping_threshold = 0.0f;
    info.angular_sleeping_threshold = 1.0f;
    return info;
  }
};

struct RigidBody {
  Affine3A world_trans;
  Quat world_quat;
  Quat basis_rotation_memo;
  bool basis_rotation_known;
  Shape shape;
  ActivationState activation;
  uint32_t broadphase_handle;
  Affine3A interp_world_trans;
  float contact_processing_threshold;
  float contact_breaking_threshold;
  uint8_t collision_flags;
  int32_t companion_id;
  uint32_t world_array_idx;
  float deactivation_time;
  float friction;
  float restitution;
  uint32_t user_pointer;
  UserInfoType user_idx;
  Mat3A inv_inertia_tensor_world;
  Vec3A lin_vel;
  Vec3A ang_vel;
  float mass;
  float inv_mass;
  Vec3A inv_inertia_local;
  Vec3A accum_lin_vel;
  Vec3A accum_ang_vel;
  float linear_damping;
  float cached_linear_damping;
  float linear_sleeping_threshold;
  float angular_sleeping_threshold;
  Vec3A inv_mass_splat;

  RS_HD static Mat3A get_inertia_tensor(const Mat3A &world_mat,
                                        Vec3A inv_inertia_local) {
    Mat3A scaled = world_mat.transpose();
    scaled.x_axis *= inv_inertia_local;
    scaled.y_axis *= inv_inertia_local;
    scaled.z_axis *= inv_inertia_local;
    return world_mat * scaled;
  }

  RS_HD static Vec3A inv_inertia_from_local(Vec3A local_inertia) {
    return Vec3A::select(local_inertia.cmpeq(Vec3A::zero()), Vec3A::zero(),
                         1.0f / local_inertia);
  }

  RS_HD static RigidBody make(const RigidBodyConstructionInfo &info,
                              float damping_factor) {
    RigidBody rb;
    float inverse_mass;
    uint8_t flags;
    if (info.mass == 0.0f) {
      inverse_mass = 0.0f;
      flags = k_flag_static_object;
    } else {
      inverse_mass = 1.0f / info.mass;
      flags = 0;
    }
    if (info.start_world_trans.matrix3 == Mat3A::identity()) {
      if (info.mass == 0.0f) {
        flags |= k_flag_no_angular_motion;
      }
      if (info.start_world_trans.translation == Vec3A::zero()) {
        flags |= k_flag_identity_transform;
      }
    }
    rb.world_trans = info.start_world_trans;
    rb.world_quat =
        bullet_quat_from_basis_columns(info.start_world_trans.matrix3.x_axis,
                                       info.start_world_trans.matrix3.y_axis,
                                       info.start_world_trans.matrix3.z_axis);
    rb.basis_rotation_memo = Quat::identity();
    rb.basis_rotation_known = false;
    rb.shape = info.collision_shape;
    rb.activation = ActivationState::Active;
    rb.broadphase_handle = 0;
    rb.interp_world_trans = info.start_world_trans;
    rb.contact_processing_threshold = k_f32_max;
    rb.contact_breaking_threshold =
        info.collision_shape.get_contact_breaking_threshold(
            k_contact_breaking_threshold);
    rb.collision_flags = flags;
    rb.companion_id = -1;
    rb.world_array_idx = 0;
    rb.deactivation_time = 0.0f;
    rb.friction = info.friction;
    rb.restitution = info.restitution;
    rb.user_pointer = 0;
    rb.user_idx = UserInfoType::None;
    rb.inv_inertia_local = inv_inertia_from_local(info.local_inertia);
    rb.inv_inertia_tensor_world = get_inertia_tensor(
        info.start_world_trans.matrix3, rb.inv_inertia_local);
    rb.lin_vel = Vec3A::zero();
    rb.ang_vel = Vec3A::zero();
    rb.mass = info.mass;
    rb.inv_mass = inverse_mass;
    rb.accum_lin_vel = Vec3A::zero();
    rb.accum_ang_vel = Vec3A::zero();
    rb.linear_damping = clamp_f32(info.linear_damping, 0.0f, 1.0f);
    rb.cached_linear_damping = damping_factor;
    rb.linear_sleeping_threshold = info.linear_sleeping_threshold;
    rb.angular_sleeping_threshold = info.angular_sleeping_threshold;
    rb.inv_mass_splat = Vec3A::splat(inverse_mass);
    return rb;
  }

  RS_HD bool is_static_obj() const {
    return (collision_flags & k_flag_static_object) != 0;
  }

  RS_HD bool is_active() const {
    return !(activation == ActivationState::Sleeping ||
             activation == ActivationState::DisableSimulation);
  }

  RS_HD void set_activation_state(ActivationState s) {
    if (activation != ActivationState::DisableSimulation) {
      activation = s;
    }
  }

  RS_HD void force_activate() {
    activation = ActivationState::Active;
    deactivation_time = 0.0f;
  }

  RS_HD void update_transform_flags() {
    collision_flags =
        static_cast<uint8_t>(collision_flags & ~k_flag_identity_transform);
    if (world_trans.translation == Vec3A::zero() &&
        ((collision_flags & k_flag_no_angular_motion) != 0 ||
         world_trans.matrix3 == Mat3A::identity())) {
      collision_flags |= k_flag_identity_transform;
    }
  }

  RS_HD void set_world_trans(Affine3A t) {
    Quat q;
    if (collision_flags & k_flag_no_angular_motion) {
      t.matrix3 = Mat3A::identity();
      q = Quat::identity();
    } else {
      q = bullet_quat_from_basis_columns(t.matrix3.x_axis, t.matrix3.y_axis,
                                         t.matrix3.z_axis);
    }
    world_quat = q;
    world_trans = t;
    basis_rotation_known = false;
    update_transform_flags();
  }

  RS_HD void set_world_trans_and_rot(Affine3A t, Quat q) {
    if (collision_flags & k_flag_no_angular_motion) {
      t.matrix3 = Mat3A::identity();
      q = Quat::identity();
    }
    world_trans = t;
    world_quat = q;
    basis_rotation_known = false;
    update_transform_flags();
  }

  RS_HD Quat basis_rotation() {
    if (!basis_rotation_known) {
      remember_basis_rotation(game_basis_rotation(world_trans.matrix3));
    }
    return basis_rotation_memo;
  }

  RS_HD void remember_basis_rotation(Quat rotation) {
    basis_rotation_memo = rotation;
    basis_rotation_known = true;
  }

  RS_HD void set_world_pos(Vec3A pos) {
    world_trans.translation = pos;
    update_transform_flags();
  }

  RS_HD void clear_accum_vels() {
    accum_lin_vel = Vec3A::zero();
    accum_ang_vel = Vec3A::zero();
  }

  RS_HD bool applies_split_turn() const {
    if (user_idx != UserInfoType::Ball) {
      return true;
    }
    if (collision_flags & k_flag_no_angular_motion) {
      return false;
    }
    if (!(collision_flags & k_flag_lock_rotation)) {
      return true;
    }
    return inv_inertia_local.x != inv_inertia_local.y ||
           inv_inertia_local.y != inv_inertia_local.z;
  }

  RS_HD void update_inertia_tensor() {
    inv_inertia_tensor_world =
        get_inertia_tensor(world_trans.matrix3, inv_inertia_local);
  }

  RS_HD void apply_impulse_parts(Vec3A lin_impulse, Vec3A ang_impulse,
                                 bool accum) {
    if (accum) {
      accum_lin_vel += lin_impulse;
      accum_ang_vel += ang_impulse;
    } else {
      lin_vel += lin_impulse;
      ang_vel += ang_impulse;
    }
  }

  RS_HD void add_linear_impulse(Vec3A v, bool massed, bool accum) {
    float scaler = massed ? inv_mass : 1.0f;
    apply_impulse_parts(v * scaler, Vec3A::zero(), accum);
  }

  RS_HD void linear_rel_pos_impulse_parts(Vec3A v, Vec3A rel_pos, bool massed,
                                          Vec3A &lin, Vec3A &ang) const {
    float scaler = massed ? inv_mass : 1.0f;
    lin = v * scaler;
    ang = inv_inertia_tensor_world * rel_pos.cross(v);
    if (!massed) {
      ang *= mass;
    }
  }

  RS_HD void add_linear_rel_pos_impulse(Vec3A v, Vec3A rel_pos, bool massed,
                                        bool accum) {
    Vec3A lin, ang;
    linear_rel_pos_impulse_parts(v, rel_pos, massed, lin, ang);
    apply_impulse_parts(lin, ang, accum);
  }

  RS_HD void add_angular_impulse(Vec3A av, bool massed, bool accum) {
    float scaler = massed ? inv_mass : 1.0f;
    apply_impulse_parts(Vec3A::zero(), av * scaler, accum);
  }

  RS_HD void apply_damping() {
    if (linear_damping != 0.0f) {
      lin_vel *= cached_linear_damping;
    }
  }

  RS_HD Affine3A predict_integration_trans_and_rot(float time_step,
                                                   Quat &quat) {
    Affine3A trans = world_trans;
    quat = world_quat;
    if (collision_flags & (k_flag_no_angular_motion | k_flag_lock_rotation)) {
      integrate_trans_no_rot(trans.translation, lin_vel, time_step);
    } else {
      integrate_trans(trans, quat, basis_rotation(), lin_vel, ang_vel,
                      time_step);
    }
    return trans;
  }

  RS_HD Affine3A predict_integration_trans(float time_step) {
    Quat quat;
    return predict_integration_trans_and_rot(time_step, quat);
  }

  RS_HD void set_center_of_mass_trans_and_rot(const Affine3A &xform,
                                              Quat quat) {
    set_world_trans_and_rot(xform, quat);
    interp_world_trans = world_trans;
    update_inertia_tensor();
  }

  RS_HD Vec3A get_vel_in_local_point(Vec3A rel_pos) const {
    return lin_vel + ang_vel.cross(rel_pos);
  }

  RS_HD void update_activation_state(float time_step) {
    if ((collision_flags & k_flag_can_sleep) == 0) {
      set_activation_state(ActivationState::Active);
      return;
    }
    if (activation == ActivationState::Sleeping) {
      return;
    }
    float lin_thresh_sq = linear_sleeping_threshold * linear_sleeping_threshold;
    float ang_thresh_sq =
        angular_sleeping_threshold * angular_sleeping_threshold;
    bool within = lin_vel.length_squared() < lin_thresh_sq &&
                  ang_vel.length_squared() < ang_thresh_sq;
    if (within) {
      deactivation_time += time_step;
      if (deactivation_time > 2.0f && activation == ActivationState::Active) {
        set_activation_state(ActivationState::WantsDeactivation);
      }
    } else {
      deactivation_time = 0.0f;
      set_activation_state(ActivationState::Active);
    }
  }

  RS_HD void sleep() {
    set_activation_state(ActivationState::Sleeping);
    lin_vel = Vec3A::zero();
    ang_vel = Vec3A::zero();
  }

  RS_HD float get_mass() const {
    return inv_mass == 0.0f ? 0.0f : 1.0f / inv_mass;
  }

  RS_HD float compute_impulse_denominator(Vec3A pos, Vec3A normal) const {
    Vec3A r0 = pos - world_trans.translation;
    Vec3A c0 = r0.cross(normal);
    Vec3A vec = (inv_inertia_tensor_world * c0).cross(r0);
    return inv_mass + normal.dot(vec);
  }

  RS_HD Vec3A get_up_vector() const { return world_trans.matrix3.z_axis; }

  RS_HD void limit_vels(float max_lin_speed, float max_ang_speed) {
    if (lin_vel.length_squared() > max_lin_speed * max_lin_speed) {
      lin_vel = lin_vel.normalize_or_zero() * max_lin_speed;
    }
    if (ang_vel.length_squared() > max_ang_speed * max_ang_speed) {
      ang_vel = ang_vel.normalize_or_zero() * max_ang_speed;
    }
  }

  RS_HD bool has_contact_response() const {
    return (collision_flags & k_flag_no_contact_response) == 0;
  }
};

struct RigidBodyUpdateInfo {
  Shape shape;
  float mass;
  Vec3A local_inertia;
  float friction;
  float restitution;
  float linear_damping;
  float damping_factor;
  bool invalidate_contacts;
};

RS_HD void rigid_body_update_physical_properties(RigidBody &rb,
                                                 const RigidBodyUpdateInfo &p) {
  rb.shape = p.shape;
  rb.mass = p.mass;
  rb.inv_mass = p.mass == 0.0f ? 0.0f : 1.0f / p.mass;
  rb.inv_mass_splat = Vec3A::splat(rb.inv_mass);
  rb.inv_inertia_local = RigidBody::inv_inertia_from_local(p.local_inertia);
  rb.update_inertia_tensor();
  rb.contact_breaking_threshold =
      rb.shape.get_contact_breaking_threshold(k_contact_breaking_threshold);
  rb.friction = p.friction;
  rb.restitution = p.restitution;
  rb.linear_damping = clamp_f32(p.linear_damping, 0.0f, 1.0f);
  rb.cached_linear_damping = p.damping_factor;
  rb.clear_accum_vels();
  rb.force_activate();
}

}
