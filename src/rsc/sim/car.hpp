#pragma once

#include <cstdint>

#include "rsc/bullet/vehicle.hpp"
#include "rsc/bullet/world_types.hpp"
#include "rsc/math/rng.hpp"
#include "rsc/sim/consts.hpp"
#include "rsc/sim/quantize.hpp"

namespace rsc {

struct CarControls {
  float throttle, steer, pitch, yaw, roll;
  bool jump, boost, handbrake;

  RS_HDI Vec3A pyr() const { return {pitch, yaw, roll}; }
};

struct WheelPairConfig {
  float wheel_radius;
  float suspension_rest_length;
  Vec3A connection_point_offset;
};

enum class CarBodyPreset : uint8_t {
  Octane,
  Dominus,
  Plank,
  Breakout,
  Hybrid,
  Merc,
  Psyclops
};

struct CarBodyConfig {
  Vec3A hitbox_size;
  Vec3A hitbox_pos_offset;
  WheelPairConfig front_wheels;
  WheelPairConfig back_wheels;
  bool three_wheels;
  bool has_preset;
  CarBodyPreset preset;
  bool has_respawn_height;
  float dodge_deadzone;
  LinearPieceCurve<6> steer_angle_curve;
  LinearPieceCurve<2> powerslide_steer_angle_curve;
  float respawn_height_uu;

  RS_HD float wheel_ray_min_hit_dist_sq() const {
    float d = (hitbox_size.z * 0.5f - 2.25f) * consts::uu_to_bt;
    return d * d;
  }
};

RS_HD CarBodyConfig car_body_preset_config(int preset) {
  static constexpr float hitbox_offsets[consts::car::num_body_presets][3] = {
      {13.87566f, 0.0f, 20.754988f}, {9.0f, 0.0f, 15.75f},
      {9.008572f, 0.0f, 12.0942f},   {12.5f, 0.0f, 11.75f},
      {13.87566f, 0.0f, 20.754988f}, {11.37566f, 0.0f, 21.504988f},
      {13.87566f, 0.0f, 15.00499f}};
  static constexpr float front_rads[consts::car::num_body_presets] = {
      12.5f, 12.0f, 12.5f, 13.5f, 12.5f, 15.0f, 12.5f};
  static constexpr float back_rads[consts::car::num_body_presets] = {
      15.0f, 13.5f, 17.0f, 15.0f, 15.0f, 15.0f, 15.0f};
  static constexpr float front_rest[consts::car::num_body_presets] = {
      38.755f, 33.95f, 31.9242f, 29.7f, 38.755f, 39.505f, 33.00499f};
  static constexpr float back_rest[consts::car::num_body_presets] = {
      37.055f, 33.85f, 27.9242f, 29.66f, 37.055f, 39.105f, 31.304989f};
  static constexpr float front_offsets[consts::car::num_body_presets][3] = {
      {51.25f, 25.90f, 20.755f},      {50.30f, 31.10f, 15.75f},
      {49.97f, 27.799904f, 12.0942f}, {51.50f, 26.67f, 11.75f},
      {51.25f, 25.90f, 20.755f},      {51.25f, 25.90f, 21.505f},
      {51.25f, 5.0f, 15.00499f}};
  static constexpr float back_offsets[consts::car::num_body_presets][3] = {
      {-33.75f, 29.50f, 20.755f},      {-34.75f, 33.00f, 15.75f},
      {-35.43f, 20.280005f, 12.0942f}, {-35.75f, 35.00f, 11.75f},
      {-34.00f, 29.50f, 20.755f},      {-33.75f, 29.50f, 21.505f},
      {-34.25f, 29.5f, 15.00499f}};
  CarBodyConfig c;
  Vec3A unpadded = consts::car::hitbox_unpadded_size_uu(preset);
  c.hitbox_size = {unpadded.x + consts::car::hitbox_padding_uu,
                   unpadded.y + consts::car::hitbox_padding_uu,
                   unpadded.z + consts::car::hitbox_padding_uu};
  c.hitbox_pos_offset = {hitbox_offsets[preset][0], hitbox_offsets[preset][1],
                         hitbox_offsets[preset][2]};
  c.front_wheels = {front_rads[preset],
                    front_rest[preset],
                    {front_offsets[preset][0], front_offsets[preset][1],
                     front_offsets[preset][2]}};
  c.back_wheels = {back_rads[preset],
                   back_rest[preset],
                   {back_offsets[preset][0], back_offsets[preset][1],
                    back_offsets[preset][2]}};
  c.three_wheels = preset == 6;
  c.has_preset = true;
  c.preset = static_cast<CarBodyPreset>(preset);
  c.has_respawn_height = false;
  c.respawn_height_uu = 0.0f;
  c.dodge_deadzone = 0.5f;
  if (preset == 2) {
    c.steer_angle_curve = consts::curves::plank_steer_angle_from_speed();
    c.powerslide_steer_angle_curve =
        consts::curves::plank_powerslide_steer_angle_from_speed();
  } else if (preset == 6) {
    c.steer_angle_curve = consts::curves::steer_angle_from_speed_threewheel();
    c.powerslide_steer_angle_curve =
        consts::curves::powerslide_steer_angle_from_speed();
  } else {
    c.steer_angle_curve = consts::curves::steer_angle_from_speed();
    c.powerslide_steer_angle_curve =
        consts::curves::powerslide_steer_angle_from_speed();
  }
  return c;
}

enum class StockSteer : uint8_t { Custom, Standard, Plank, ThreeWheel };

RS_HD StockSteer car_stock_steer(const CarBodyConfig &config) {
  using namespace consts::curves;
  const LinearPieceCurve<6> &steer = config.steer_angle_curve;
  const LinearPieceCurve<2> &powerslide = config.powerslide_steer_angle_curve;
  if (steer == steer_angle_from_speed() &&
      powerslide == powerslide_steer_angle_from_speed()) {
    return StockSteer::Standard;
  }
  if (steer == plank_steer_angle_from_speed() &&
      powerslide == plank_powerslide_steer_angle_from_speed()) {
    return StockSteer::Plank;
  }
  if (config.three_wheels && steer == steer_angle_from_speed_threewheel() &&
      powerslide == powerslide_steer_angle_from_speed()) {
    return StockSteer::ThreeWheel;
  }
  return StockSteer::Custom;
}

RS_HD bool wheel_pair_same_geometry(const WheelPairConfig &a,
                                    const WheelPairConfig &b) {
  return a.wheel_radius == b.wheel_radius &&
         a.suspension_rest_length == b.suspension_rest_length &&
         a.connection_point_offset == b.connection_point_offset;
}

RS_HD int car_body_preset_index(const CarBodyConfig &config) {
  int found = -1;
  for (int preset = 0; preset < consts::car::num_body_presets; ++preset) {
    CarBodyConfig candidate = car_body_preset_config(preset);
    if (config.hitbox_size == candidate.hitbox_size &&
        config.hitbox_pos_offset == candidate.hitbox_pos_offset &&
        wheel_pair_same_geometry(config.front_wheels, candidate.front_wheels) &&
        wheel_pair_same_geometry(config.back_wheels, candidate.back_wheels) &&
        config.three_wheels == candidate.three_wheels) {
      if (found >= 0) {
        return -1;
      }
      found = preset;
    }
  }
  return found;
}

struct CarWheelSetup {
  WheelPairConfig pairs[2];
};

RS_HD CarWheelSetup car_body_wheel_setup(const CarBodyConfig &config) {
  bool stock = car_body_preset_index(config) >= 0;
  float hitbox_z = config.hitbox_pos_offset.z;
  CarWheelSetup setup{{config.front_wheels, config.back_wheels}};
  for (int i = 0; i < 2; ++i) {
    WheelPairConfig &pair = setup.pairs[i];
    pair.suspension_rest_length -= vehicle_consts::max_suspension_travel;
    if (stock) {
      float axle_z = hitbox_z - pair.suspension_rest_length;
      axle_z =
          floor_f32(axle_z * vehicle_consts::axle_rest_height_scale + 0.5f) /
          vehicle_consts::axle_rest_height_scale;
      pair.connection_point_offset.z = hitbox_z;
      pair.suspension_rest_length = hitbox_z - axle_z;
    }
  }
  return setup;
}

struct RaycastHitInfo {
  Vec3A hit_point;
  Vec3A hit_normal;
  float hit_fraction;
  UserInfoType user_info;
};

struct PhysState {
  Vec3A pos;
  Mat3A rot_mat;
  Vec3A vel;
  Vec3A ang_vel;
};

struct CarCache {
  bool is_on_ground;
  bool wheel_has_contact[4];
  RaycastHitInfo wheels_with_contact[4];
  bool has_world_contact_normal;
  Vec3A world_contact_normal;
  bool has_last_world_contact_normal;
  Vec3A last_world_contact_normal;
  CarControls prev_controls;
  uint8_t world_wheels_prev;
  uint64_t demo_tick;
  int32_t demoer_idx;
  float boost_amount;
  float jump_elapsed;
  float jump_inactive;
  bool jump_blocked;
  bool jump_cached_ground;
  bool has_previous_extra_hit;
  uint64_t previous_extra_hit;
};

struct CarState {
  PhysState phys;
  CarControls controls;
  bool has_jumped;
  bool has_double_jumped;
  bool has_flipped;
  Vec3A flip_rel_torque;
  uint32_t jump_ticks;
  float flip_time;
  bool is_flipping;
  bool is_jumping;
  bool jump_hold_broken;
  float air_time;
  float air_time_since_jump;
  float boost;
  float handbrake_val;
  bool is_supersonic;
  float supersonic_grace_timer;
  float time_since_boosted;
  float boosting_time;
  bool is_boosting;
  bool is_auto_flipping;
  float auto_flip_timer;
  float auto_flip_torque_scale;
  float bump_cooldown_timer;
  int32_t bump_cooldown_victim;
  bool has_last_extra_hit_tick;
  uint64_t last_extra_hit_tick;
  bool is_demoed;
  float demo_respawn_timer;
  CarCache cache;

  RS_HD int num_wheels_in_contact() const {
    int n = 0;
    for (int i = 0; i < 4; ++i) {
      n += cache.wheel_has_contact[i] ? 1 : 0;
    }
    return n;
  }

  RS_HD float car_boost_amount() const {
    float amount = cache.boost_amount;
    if (amount * 100.0f == boost) {
      return amount;
    }
    return boost / 100.0f;
  }

  RS_HD void set_car_boost_amount(float amount) {
    cache.boost_amount = amount;
    boost = amount * 100.0f;
  }

  RS_HDI Vec3A forward_dir() const { return phys.rot_mat.x_axis; }
  RS_HDI Vec3A right_dir() const { return phys.rot_mat.y_axis; }
  RS_HDI Vec3A up_dir() const { return phys.rot_mat.z_axis; }
};

RS_HD CarControls car_controls_default() {
  return {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false, false, false};
}

RS_HD CarState car_state_default() {
  CarState s;
  s.phys = {{0.0f, 0.0f, consts::car::spawn::rest_z},
            Mat3A::identity(),
            Vec3A::zero(),
            Vec3A::zero()};
  s.controls = car_controls_default();
  s.has_jumped = false;
  s.has_double_jumped = false;
  s.has_flipped = false;
  s.flip_rel_torque = Vec3A::zero();
  s.jump_ticks = 0;
  s.flip_time = 0.0f;
  s.is_flipping = false;
  s.is_jumping = false;
  s.jump_hold_broken = false;
  s.air_time = 0.0f;
  s.air_time_since_jump = 0.0f;
  s.boost = consts::car::boost::spawn_amount;
  s.handbrake_val = 0.0f;
  s.is_supersonic = false;
  s.supersonic_grace_timer = 0.0f;
  s.time_since_boosted = 0.0f;
  s.boosting_time = 0.0f;
  s.is_boosting = false;
  s.is_auto_flipping = false;
  s.auto_flip_timer = 0.0f;
  s.auto_flip_torque_scale = 0.0f;
  s.bump_cooldown_timer = 0.0f;
  s.bump_cooldown_victim = -1;
  s.has_last_extra_hit_tick = false;
  s.last_extra_hit_tick = 0;
  s.is_demoed = false;
  s.demo_respawn_timer = 0.0f;
  s.cache.is_on_ground = true;
  for (int i = 0; i < 4; ++i) {
    s.cache.wheel_has_contact[i] = false;
    s.cache.wheels_with_contact[i] = {Vec3A::zero(), Vec3A::zero(), 0.0f,
                                      UserInfoType::None};
  }
  s.cache.has_world_contact_normal = false;
  s.cache.world_contact_normal = Vec3A::zero();
  s.cache.has_last_world_contact_normal = false;
  s.cache.last_world_contact_normal = Vec3A::zero();
  s.cache.prev_controls = car_controls_default();
  s.cache.world_wheels_prev = 0;
  s.cache.demo_tick = UINT64_MAX;
  s.cache.demoer_idx = -1;
  s.cache.boost_amount = consts::car::boost::spawn_amount / 100.0f;
  s.cache.jump_elapsed = 0.0f;
  s.cache.jump_inactive = 0.0f;
  s.cache.jump_blocked = false;
  s.cache.jump_cached_ground = true;
  s.cache.has_previous_extra_hit = false;
  s.cache.previous_extra_hit = 0;
  return s;
}

RS_HD CarState car_state_from_core(CarState core) {
  CarState s = core;
  s.boost = clamp_f32(s.boost, 0.0f, consts::car::boost::max);
  if (s.is_jumping) {
    s.has_jumped = true;
  }
  if (s.is_flipping) {
    s.has_flipped = true;
  }
  constexpr float start = consts::car::supersonic::start_speed;
  s.air_time = 0.0f;
  s.handbrake_val = 0.0f;
  s.is_supersonic = s.phys.vel.length_squared() >= start * start;
  s.supersonic_grace_timer = 0.0f;
  s.time_since_boosted = 0.0f;
  s.boosting_time = 0.0f;
  s.is_boosting = false;
  s.cache.is_on_ground = false;
  for (int i = 0; i < 4; ++i) {
    s.cache.wheel_has_contact[i] = false;
    s.cache.wheels_with_contact[i] = {Vec3A::zero(), Vec3A::zero(), 0.0f,
                                      UserInfoType::None};
  }
  s.cache.has_world_contact_normal = false;
  s.cache.world_contact_normal = Vec3A::zero();
  s.cache.has_last_world_contact_normal = false;
  s.cache.last_world_contact_normal = Vec3A::zero();
  s.cache.prev_controls = s.controls;
  s.cache.world_wheels_prev = 0;
  s.cache.demo_tick = UINT64_MAX;
  s.cache.demoer_idx = -1;
  s.cache.boost_amount = s.boost / 100.0f;
  float jump_time = static_cast<float>(s.jump_ticks) * consts::tick_time;
  s.cache.jump_elapsed = s.has_jumped ? jump_time : 0.0f;
  s.cache.jump_inactive = !s.is_jumping && s.has_jumped ? jump_time : 0.0f;
  s.cache.jump_blocked = s.has_jumped || s.has_double_jumped || s.has_flipped;
  s.cache.jump_cached_ground = false;
  s.cache.has_previous_extra_hit = false;
  s.cache.previous_extra_hit = 0;
  return s;
}

RS_HD CarState car_core_grounded(PhysState phys, float boost) {
  CarState s = car_state_default();
  s.phys = phys;
  s.boost = clamp_f32(boost, 0.0f, consts::car::boost::max);
  return s;
}

struct MutatorConfig {
  Vec3A gravity;
  float car_mass;
  float ball_mass;
  float ball_max_speed;
  float ball_drag;
  float jump_accel;
  float jump_immediate_force;
  float boost_accel_ground;
  float boost_accel_air;
  float boost_used_per_second;
  float respawn_delay;
  float bump_cooldown_time;
  float car_max_boost_amount;
  float car_spawn_boost_amount;
  float boost_pad_amount_small;
  float boost_pad_amount_big;
  float boost_pad_cooldown_big;
  float boost_pad_cooldown_small;
  float ball_hit_extra_force_scale;
  float bump_force_scale;
  float ball_radius;
  bool unlimited_flips;
  bool unlimited_double_jumps;
  bool recharge_boost_enabled;
  float recharge_boost_per_second;
  float recharge_boost_delay;
  DemoMode demo_mode;
  bool enable_team_demos;
  float goal_base_threshold_y;
  bool boost_pads_enabled;
};

struct CarInfo {
  uint32_t idx;
  Team team;
  CarBodyConfig config;
};

struct WorldWheelNormals {
  bool has_normal[k_num_wheels];
  Vec3A normal[k_num_wheels];
};

struct Car {
  CarInfo info;
  VehicleRL vehicle;
  uint32_t rigid_body_idx;
  Vec3A vel_impulse_cache;
  CarState state;
  Vec3A seeded_world_wheel_sum;
  bool sticky_gate_prev;
  bool refresh_sticky_on_step;
  bool flip_clock_started;
  bool has_seeded_world_wheels;
  uint8_t seeded_world_wheel_count;
};

RS_HD void car_suspension_strengths(float inv_mass, float front_x_bt,
                                    float rear_x_bt, float *out) {
  float mass = 1.0f / inv_mass;
  float front_dist = front_x_bt;
  float rear_dist = -rear_x_bt;
  if (front_dist < 0.0f || rear_dist < 0.0f) {
    float half = mass * 0.5f;
    float quarter = half * 0.5f;
    out[0] = out[1] = out[2] = out[3] = quarter;
    return;
  }
  float total = rear_dist + front_dist;
  float front_frac = front_dist / total;
  float front_axle = front_frac * mass;
  float rear_axle = mass - front_axle;
  float front_wheel = rear_axle * 0.5f;
  float rear_wheel = front_axle * 0.5f;
  out[0] = out[1] = front_wheel;
  out[2] = out[3] = rear_wheel;
}

RS_HD void car_sync_state_to_body(Car &car, RigidBody &rb) {
  Vec3A pos_bt = consts::uu_to_bt_round_trip_vec(car.state.phys.pos);
  Vec3A vel_bt = consts::uu_to_bt_round_trip_vec(car.state.phys.vel);
  car.state.phys.pos = pos_bt * consts::bt_to_uu;
  car.state.phys.vel = vel_bt * consts::bt_to_uu;
  rb.set_world_trans({car.state.phys.rot_mat, pos_bt});
  rb.interp_world_trans = rb.world_trans;
  rb.lin_vel = vel_bt;
  rb.ang_vel = car.state.phys.ang_vel;
  rb.clear_accum_vels();
  rb.update_inertia_tensor();
  car.vel_impulse_cache = Vec3A::zero();
}

RS_HD void car_set_state(Car &car, RigidBody &rb, const CarState &state) {
  car.state = state;
  car.has_seeded_world_wheels = false;
  CarCache &cache = car.state.cache;
  cache.jump_inactive =
      state.has_jumped && !state.is_jumping
          ? static_cast<float>(state.jump_ticks) * consts::tick_time
          : 0.0f;
  cache.jump_blocked = state.has_jumped;
  cache.jump_cached_ground = cache.is_on_ground;
  car.flip_clock_started =
      state.flip_time > 0.0f || state.is_flipping || state.has_flipped;
  car_sync_state_to_body(car, rb);
}

RS_HD void car_reset_transient_contacts(Car &car) {
  car.vehicle.reset_transient_contacts();
  car.has_seeded_world_wheels = false;
  car.refresh_sticky_on_step = false;
  car.sticky_gate_prev = false;
  car.state.cache.world_wheels_prev = 0;
  car.state.cache.is_on_ground = false;
  for (int i = 0; i < 4; ++i) {
    car.state.cache.wheel_has_contact[i] = false;
    car.state.cache.wheels_with_contact[i] = {Vec3A::zero(), Vec3A::zero(),
                                              0.0f, UserInfoType::None};
  }
  car.state.cache.has_world_contact_normal = false;
  car.state.cache.world_contact_normal = Vec3A::zero();
}

RS_HD void car_demolish(Car &car, float respawn_delay) {
  car.state.is_demoed = true;
  car.state.demo_respawn_timer = respawn_delay + consts::tick_time;
  car.has_seeded_world_wheels = false;
}

RS_HD void car_seed_world_wheel_normals(Car &car,
                                        const WorldWheelNormals &normals) {
  Vec3A sum = Vec3A::zero();
  uint8_t count = 0;
  for (int i = 0; i < k_num_wheels; ++i) {
    if (normals.has_normal[i]) {
      sum += normals.normal[i];
      count += 1;
    }
  }
  car.has_seeded_world_wheels = true;
  car.seeded_world_wheel_sum = sum;
  car.seeded_world_wheel_count = count;
  car.refresh_sticky_on_step = false;
}

RS_HD float car_demo_respawn_height_uu(const CarBodyConfig &config) {
  if (config.has_respawn_height) {
    return config.respawn_height_uu;
  }
  int preset = car_body_preset_index(config);
  if (preset >= 0) {
    return consts::car::spawn::body_respawn_height_uu(preset);
  }
  return consts::car::spawn::respawn_z;
}

RS_HD void car_respawn(Car &car, RigidBody &rb, const StaticWorldData &world,
                       Rng &rng, GameMode mode, float boost_amount) {
  const CarSpawnPos *locs;
  int n = consts::car::spawn::respawn_locations(mode, locs);
  uint64_t idx = rng.usize_below(static_cast<uint64_t>(n));
  CarSpawnPos sp = locs[idx];
  bool demoed = car.state.is_demoed;
  bool orange = car.info.team == Team::Orange;
  float respawn_z = demoed ? car_demo_respawn_height_uu(car.info.config)
                           : consts::car::spawn::respawn_z;
  PhysState phys{{sp.x, sp.y * -team_y_dir(car.info.team), respawn_z},
                 demoed ? spawn_basis(world, sp.yaw_ang, orange)
                        : mat3a_from_euler_zyx(
                              sp.yaw_ang + (orange ? k_pi : 0.0f), 0.0f, 0.0f),
                 Vec3A::zero(),
                 Vec3A::zero()};
  CarState ns = car_state_from_core(car_core_grounded(phys, boost_amount));
  ns.cache.is_on_ground = !demoed;
  car_set_state(car, rb, ns);
  car.refresh_sticky_on_step = true;
  car.vehicle.reset_transient_contacts();
  car.sticky_gate_prev = false;
  car.state.cache.world_wheels_prev = 0;
  car.state.cache.demo_tick = UINT64_MAX;
  car.state.cache.demoer_idx = -1;
}

struct WheelGroundContact {
  bool touching;
  bool touching_world;
};

RS_HD WheelGroundContact car_wheel_ground_contact(const WheelInfo &wheel) {
  return {wheel.has_raycast,
          wheel.has_raycast && wheel.raycast_info.is_in_contact_with_world};
}

struct CarGroundContacts {
  int num_in_contact = 0;
  uint8_t world_count = 0;

  RS_HD void add(WheelGroundContact contact) {
    num_in_contact += contact.touching ? 1 : 0;
    world_count += contact.touching_world ? 1 : 0;
  }

  RS_HD void store(Car &car) const {
    car.state.cache.is_on_ground = num_in_contact >= 3;
    car.sticky_gate_prev = world_count != 0;
    car.state.cache.world_wheels_prev = world_count;
  }
};

RS_HD WheelGroundContact car_update_wheel_contact_state(Car &car,
                                                        const World &w, int i) {
  const WheelInfo &wheel = car.vehicle.wheels[i];
  if (!wheel.has_raycast) {
    car.state.cache.wheel_has_contact[i] = false;
    car.state.cache.wheels_with_contact[i] = {Vec3A::zero(), Vec3A::zero(),
                                              0.0f, UserInfoType::None};
    return car_wheel_ground_contact(wheel);
  }
  const RaycastInfo &info = wheel.raycast_info;
  float trace_len = (wheel.hard_point - info.contact_point).length();
  car.state.cache.wheel_has_contact[i] = true;
  car.state.cache.wheels_with_contact[i] = {
      info.contact_point * consts::bt_to_uu, info.contact_normal,
      trace_len / wheel.real_ray_length, w.body(info.ground_body_idx).user_idx};
  return car_wheel_ground_contact(wheel);
}

RS_HD void car_update_ground_state(Car &car) {
  CarGroundContacts contacts;
  for (int i = 0; i < 4; ++i) {
    contacts.add(car_wheel_ground_contact(car.vehicle.wheels[i]));
  }
  contacts.store(car);
}

RS_HD void car_update_contact_state(Car &car, const World &w) {
  CarGroundContacts contacts;
  for (int i = 0; i < 4; ++i) {
    contacts.add(car_update_wheel_contact_state(car, w, i));
  }
  contacts.store(car);
}

RS_HD void car_refresh_sticky_gate(Car &car, const World &w,
                                   const Mat3A *car_inertia_bases) {
  car.sticky_gate_prev = car.vehicle.refresh_wheel_contacts(
      w, w.body(car.rigid_body_idx), consts::tick_time, car_inertia_bases);
  car.state.cache.world_wheels_prev =
      static_cast<uint8_t>(car.vehicle.num_world_contacts());
  car.refresh_sticky_on_step = false;
  car.has_seeded_world_wheels = false;
}

RS_HD void car_refresh_contacts(Car &car, const World &w,
                                const Mat3A *car_inertia_bases) {
  if (car.state.is_demoed) {
    car_reset_transient_contacts(car);
    return;
  }
  car.vehicle.refresh_wheel_contacts(w, w.body(car.rigid_body_idx),
                                     consts::tick_time, car_inertia_bases);
  car_update_contact_state(car, w);
  car.state.cache.has_world_contact_normal = false;
  car.state.cache.world_contact_normal = Vec3A::zero();
  car.has_seeded_world_wheels = false;
}

RS_HD void car_refresh_contact_state(Car &car, const World &w) {
  CarCache &cache = car.state.cache;
  VehicleHit hits[k_num_wheels];
  if (car.state.is_demoed) {
    for (int i = 0; i < k_num_wheels; ++i) {
      hits[i].valid = false;
    }
  } else {
    car.vehicle.cast_wheel_rays(w, hits);
  }
  const Affine3A &trans = w.body(car.rigid_body_idx).world_trans;
  for (int i = 0; i < k_num_wheels; ++i) {
    const WheelInfo &wheel = car.vehicle.wheels[i];
    cache.wheel_has_contact[i] = hits[i].valid;
    if (!hits[i].valid) {
      cache.wheels_with_contact[i] = {Vec3A::zero(), Vec3A::zero(), 0.0f,
                                      UserInfoType::None};
      continue;
    }
    Vec3A source;
    Vec3A target;
    wheel.ray_endpoints(trans, source, target);
    cache.wheels_with_contact[i] = {
        hits[i].point * consts::bt_to_uu, hits[i].normal,
        (source - hits[i].point).length() / wheel.real_ray_length,
        w.body(hits[i].body_idx).user_idx};
  }
  cache.is_on_ground = car.state.num_wheels_in_contact() >= 3;
}

RS_HD void car_update_wheel_controls(Car &car, float forward_speed_uu,
                                     float quant_throttle) {
  using namespace consts;
  CarState &s = car.state;
  float handbrake_delta =
      (s.controls.handbrake ? car::drive::powerslide_rise_rate
                            : -car::drive::powerslide_fall_rate) *
      tick_time;
  s.handbrake_val = clamp_f32(s.handbrake_val + handbrake_delta, 0.0f, 1.0f);
  float real_brake = 0.0f;
  float raw_throttle = s.controls.throttle;
  float proc_throttle;
  float proc_steer;
  if (is_nan_f32(raw_throttle) || is_nan_f32(s.controls.steer)) {
    Vec3A q = quantize_axis_inputs({raw_throttle, s.controls.steer, 0.0f});
    proc_throttle = q.x;
    proc_steer = q.y;
  } else {
    proc_throttle = quant_throttle;
    proc_steer = quantize_axis_input(s.controls.steer);
  }
  float real_throttle = proc_throttle;
  float abs_speed = abs_f32(forward_speed_uu);
  float engine_throttle = real_throttle;
  if (!s.controls.handbrake) {
    if (abs_f32(real_throttle) > car::drive::throttle_deadzone) {
      if (abs_speed > car::drive::stopping_forward_vel &&
          signum_f32(real_throttle) != signum_f32(forward_speed_uu)) {
        real_brake = 1.0f;
        if (abs_speed > car::drive::braking_no_throttle_speed_thresh) {
          engine_throttle = 0.0f;
        }
      }
    } else {
      engine_throttle = 0.0f;
      real_brake = abs_speed < car::drive::stopping_forward_vel
                       ? 1.0f
                       : car::drive::coasting_brake_factor;
    }
  }
  float drive_speed_scale =
      engine_throttle != 0.0f
          ? curves::drive_speed_torque_factor().get_output(forward_speed_uu)
          : 1.0f;
  float drive_engine_force =
      ((drive_speed_scale * (engine_throttle * car::drive::engine_force_uu)) *
       0.25f) *
      uu_to_bt;
  float drive_brake_force =
      ((real_brake * car::drive::brake_force_uu) * 0.25f) * uu_to_bt;
  for (int i = 0; i < k_num_wheels; ++i) {
    car.vehicle.wheels[i].engine_force = drive_engine_force;
    car.vehicle.wheels[i].brake = drive_brake_force;
  }
  float handbrake = s.handbrake_val;
  float steer_angle = 0.0f;
  if (proc_steer != 0.0f) {
    StockSteer stock = car_stock_steer(car.info.config);
    if (stock == StockSteer::Custom) {
      float angle = car.info.config.steer_angle_curve.get_output(abs_speed);
      if (handbrake != 0.0f) {
        float ps =
            car.info.config.powerslide_steer_angle_curve.get_output(abs_speed);
        angle += (ps - angle) * handbrake;
      }
      steer_angle = angle * proc_steer;
    } else {
      const LinearPieceCurve<6> &steer_deg =
          stock == StockSteer::Standard ? curves::steer_angle_from_speed_deg()
          : stock == StockSteer::Plank
              ? curves::plank_steer_angle_from_speed_deg()
              : curves::steer_angle_from_speed_threewheel_deg();
      const LinearPieceCurve<2> &powerslide_deg =
          stock == StockSteer::Plank
              ? curves::plank_powerslide_steer_angle_from_speed_deg()
              : curves::powerslide_steer_angle_from_speed_deg();
      float angle = steer_deg.get_output(abs_speed);
      if (handbrake != 0.0f) {
        angle += (powerslide_deg.get_output(abs_speed) - angle) * handbrake;
      }
      steer_angle = (angle * proc_steer) * k_rads_per_deg;
    }
  }
  car.vehicle.wheels[0].steer_angle = steer_angle;
  car.vehicle.wheels[1].steer_angle = steer_angle;
}

RS_HD bool car_prior_sticky_up(Car &car, const RigidBody &rb,
                               bool refresh_sticky, Vec3A &upwards_dir) {
  if (car.has_seeded_world_wheels) {
    car.has_seeded_world_wheels = false;
    uint8_t count = car.seeded_world_wheel_count;
    car.state.cache.world_wheels_prev = count;
    car.sticky_gate_prev = count != 0;
    if (count == 0) {
      return false;
    }
    if (!car.seeded_world_wheel_sum.try_normalize(upwards_dir)) {
      upwards_dir = rb.get_up_vector();
    }
    return true;
  }
  if (refresh_sticky) {
    return false;
  }
  if (car.sticky_gate_prev) {
    upwards_dir = car.vehicle.get_upwards_dir_from_wheel_contacts(rb);
    return true;
  }
  const CarCache &cache = car.state.cache;
  if (!cache.is_on_ground) {
    return false;
  }
  bool has_world = false;
  Vec3A sum = Vec3A::zero();
  for (int i = 0; i < 4; ++i) {
    if (cache.wheel_has_contact[i]) {
      has_world = has_world ||
                  cache.wheels_with_contact[i].user_info == UserInfoType::None;
      sum += cache.wheels_with_contact[i].hit_normal;
    }
  }
  if (!has_world) {
    return false;
  }
  if (!sum.try_normalize(upwards_dir)) {
    upwards_dir = rb.get_up_vector();
  }
  return true;
}

RS_HD Vec3A car_sticky_force(const Car &car, Vec3A upwards_dir,
                             float forward_speed_uu, float throttle,
                             const MutatorConfig &mut) {
  using namespace consts;
  bool full_stick = throttle != 0.0f || abs_f32(forward_speed_uu) >
                                            car::drive::stopping_forward_vel;
  float sticky_base = car.info.config.three_wheels ? 0.0f : 0.5f;
  float sticky_full = car.info.config.three_wheels ? 1.5f : sticky_base + 1.0f;
  float sticky_target = full_stick ? sticky_full : sticky_base;
  float sticky_force_scale =
      abs_f32(upwards_dir.z) * (sticky_base - sticky_target) + sticky_target;
  float gravity_z = mut.gravity.z;
  float sticky_accel = -abs_f32(gravity_z) * sticky_force_scale;
  return ((upwards_dir * sticky_accel) * uu_to_bt) * mut.car_mass;
}

RS_HD Mat3A world_inertia_columns(const Mat3A &inverse_inertia) {
  Vec3A a = inverse_inertia.x_axis;
  Vec3A b = inverse_inertia.y_axis;
  Vec3A c = inverse_inertia.z_axis;
  Vec3A a_yzx{a.y, a.z, a.x};
  Vec3A a_zxy{a.z, a.x, a.y};
  Vec3A b_yzx{b.y, b.z, b.x};
  Vec3A b_zxy{b.z, b.x, b.y};
  Vec3A c_yzx{c.y, c.z, c.x};
  Vec3A c_zxy{c.z, c.x, c.y};
  Vec3A x0 = b_yzx * c_zxy - b_zxy * c_yzx;
  Vec3A x1 = c_yzx * a_zxy - c_zxy * a_yzx;
  Vec3A x2 = a_yzx * b_zxy - a_zxy * b_yzx;
  Vec3A p = a * x0;
  float det = (p.x + p.y) + p.z;
  float scale = det != 0.0f ? 1.0f / det : 0.0f;
  return Mat3A::from_cols(x0 * scale, x1 * scale, x2 * scale);
}

RS_HD Vec3A car_torque_delta(const Mat3A &tick_start_basis,
                             Vec3A inv_inertia_local, Vec3A torque) {
  Mat3A rows =
      RigidBody::get_inertia_tensor(tick_start_basis, inv_inertia_local);
  return rows.transpose_mul_vec3a(world_inertia_columns(rows) * torque);
}

struct AirForceAndTorques {
  Vec3A force;
  Vec3A lead;
  Vec3A control;
  Vec3A damping;
  Vec3A flip;
};

RS_HD void car_apply_world_torques(RigidBody &body, Vec3A auto_roll,
                                   const AirForceAndTorques &air) {
  if (auto_roll == Vec3A::zero() && air.lead == Vec3A::zero() &&
      air.control == Vec3A::zero() && air.damping == Vec3A::zero() &&
      air.flip == Vec3A::zero()) {
    return;
  }
  const Mat3A inverse_inertia = body.inv_inertia_tensor_world;
  const Mat3A inertia = world_inertia_columns(inverse_inertia);
  Vec3A sum = Vec3A::zero();
  bool started = false;
  auto add = [&](Vec3A torque) {
    if (torque == Vec3A::zero()) {
      return;
    }
    Vec3A converted = inertia * torque;
    sum = started ? sum + converted : converted;
    started = true;
  };
  add(auto_roll);
  add(air.lead);
  add(air.control);
  add(air.damping);
  add(air.flip);
  Vec3A angular_delta = (inverse_inertia * sum) * consts::tick_time;
  body.add_angular_impulse(angular_delta, false, true);
}

RS_HD void car_air_control_torques(const QuatAxes &axes, Vec3A ang_vel,
                                   Vec3A inputs, float pitch_scale,
                                   AirForceAndTorques &air) {
  using namespace consts::car::air_control;
  float pitch_input = inputs.x * pitch_scale;
  float pitch_torque = (torque_x * -pitch_input) * rotator_to_rad;
  float yaw_torque = (torque_y * inputs.y) * rotator_to_rad;
  float roll_torque = (-torque_z * inputs.z) * rotator_to_rad;
  Vec3A control =
      (((axes.right * pitch_torque + Vec3A::zero()) + axes.up * yaw_torque) +
       axes.forward * roll_torque) *
      torque_unit_scale;
  float pitch_damp =
      (1.0f - abs_f32(pitch_input)) * (axes.right.dot(ang_vel) * damping_rad_x);
  float yaw_damp =
      (1.0f - abs_f32(inputs.y)) * (axes.up.dot(ang_vel) * damping_rad_y);
  float roll_damp = axes.forward.dot(ang_vel) * damping_rad_z;
  Vec3A damping =
      (((Vec3A::zero() - axes.right * pitch_damp) - axes.up * yaw_damp) -
       axes.forward * roll_damp) *
      torque_unit_scale;
  auto gated = [](Vec3A torque) {
    bool reaches_body = abs_f32(torque.x) >= torque_gate ||
                        abs_f32(torque.y) >= torque_gate ||
                        abs_f32(torque.z) >= torque_gate;
    return reaches_body ? torque : Vec3A::zero();
  };
  air.control = gated(control);
  air.damping = gated(damping);
}

RS_HD float three_wheel_position_seed(Vec3A pos_bt) {
  using namespace consts::car::three_wheel;
  Vec3A p = pos_bt * consts::bt_to_uu;
  auto round = [](float v) {
    return floor_f32(v * seed_scale + 0.5f) * seed_inv_scale;
  };
  return max_f32(max_f32(abs_f32(round(p.x)), abs_f32(round(p.y))),
                 abs_f32(round(p.z)));
}

RS_HD bool three_wheel_seeded_torque(const RigidBody &rb,
                                     SeededTorqueWaves waves, Vec3A &torque) {
  float seed = three_wheel_position_seed(rb.world_trans.translation);
  QuatAxes axes = quat_axes(rb.world_quat);
  float pitch_torque =
      game_sinf(seed * waves.pitch.frequency) * waves.pitch.amplitude;
  float yaw_torque =
      game_sinf(seed * waves.yaw.frequency) * waves.yaw.amplitude;
  float roll_torque =
      game_sinf(seed * waves.roll.frequency) * waves.roll.amplitude;
  torque = (axes.up * yaw_torque + axes.right * pitch_torque) +
           axes.forward * roll_torque;
  constexpr float min_torque = consts::car::three_wheel::min_torque;
  return abs_f32(torque.x) >= min_torque || abs_f32(torque.y) >= min_torque ||
         abs_f32(torque.z) >= min_torque;
}

RS_HD void three_wheel_apply_jump_torque(RigidBody &rb,
                                         const Mat3A &tick_start_basis) {
  Vec3A torque;
  if (!three_wheel_seeded_torque(rb, consts::car::three_wheel::jump_torque(),
                                 torque)) {
    return;
  }
  rb.ang_vel +=
      car_torque_delta(tick_start_basis, rb.inv_inertia_local, torque);
}

RS_HD Vec3A three_wheel_air_torque(const RigidBody &rb) {
  Vec3A torque;
  if (!three_wheel_seeded_torque(
          rb, consts::car::three_wheel::boost_air_torque(), torque)) {
    return Vec3A::zero();
  }
  return torque;
}

RS_HD AirForceAndTorques car_air_force_and_torques(
    const Car &car, const RigidBody &rb, const MutatorConfig &mut,
    int num_in_contact, float quant_throttle, bool prev_is_flipping,
    float prev_flip_time) {
  using namespace consts;
  const CarState &s = car.state;
  AirForceAndTorques air{Vec3A::zero(), Vec3A::zero(), Vec3A::zero(),
                         Vec3A::zero(), Vec3A::zero()};
  QuatAxes axes = quat_axes(rb.world_quat);
  bool allow_dodge = num_in_contact < 3;
  bool allow_air = num_in_contact == 0;
  bool air_blocked =
      car.info.config.three_wheels && s.cache.has_world_contact_normal;
  Vec3A lead_torque = car.info.config.three_wheels && allow_air &&
                              s.is_boosting && !s.cache.has_world_contact_normal
                          ? three_wheel_air_torque(rb)
                          : Vec3A::zero();
  if (s.is_flipping && allow_dodge && s.flip_rel_torque != Vec3A::zero()) {
    Vec3A rel = s.flip_rel_torque;
    float pitch_scale = 1.0f;
    if (rel.y != 0.0f && s.controls.pitch != 0.0f &&
        signum_f32(rel.y) == signum_f32(s.controls.pitch) &&
        prev_flip_time >= car::flip::pitch_cancel_gate_min_time) {
      pitch_scale =
          1.0f -
          min_f32_c(abs_f32(quantize_axis_input(-s.controls.pitch)), 1.0f);
    }
    Vec3A dodge_torque = round_ties_even_vec3a(
        {rel.x * car::flip::torque_x, rel.y * car::flip::torque_y, 0.0f});
    dodge_torque.y *= pitch_scale;
    air.flip = {
        (dodge_torque.y * axes.right.x + dodge_torque.x * axes.forward.x) +
            dodge_torque.z * axes.up.x,
        (dodge_torque.y * axes.right.y + dodge_torque.x * axes.forward.y) +
            dodge_torque.z * axes.up.y,
        (dodge_torque.y * axes.right.z + dodge_torque.x * axes.forward.z) +
            dodge_torque.z * axes.up.z};
  }
  if (allow_air && !air_blocked) {
    Vec3A inputs = quantize_axis_inputs(s.controls.pyr());
    bool pitch_locked = prev_is_flipping || s.is_flipping ||
                        ((s.has_flipped || car.flip_clock_started) &&
                         prev_flip_time < car::flip::pitchlock_extra_time);
    float pitch_torque_scale = pitch_locked ? 0.0f : 1.0f;
    air.lead = lead_torque;
    car_air_control_torques(axes, s.phys.ang_vel, inputs, pitch_torque_scale,
                            air);
    float throttle_scale = s.is_boosting ? 1.0f : quant_throttle;
    if (throttle_scale != 0.0f) {
      float mass = mut.car_mass;
      air.force = ((axes.forward * (car::drive::throttle_air_accel * mass)) *
                   throttle_scale) *
                  uu_to_bt;
    }
  }
  return air;
}

RS_HD Vec3A car_update_jump(Car &car, RigidBody &rb, const MutatorConfig &mut,
                            bool jump_pressed, const Mat3A &tick_start_basis) {
  using namespace consts;
  CarState &s = car.state;
  if (!s.has_jumped && !s.cache.jump_blocked && s.cache.is_on_ground &&
      jump_pressed) {
    s.is_jumping = true;
    s.has_jumped = true;
    s.jump_ticks = 0;
    s.jump_hold_broken = false;
    s.cache.jump_elapsed = 0.0f;
    s.cache.jump_inactive = 0.0f;
    s.cache.jump_blocked = true;
  }
  s.jump_ticks += 1;
  if (s.is_jumping) {
    if (!s.controls.jump) {
      s.jump_hold_broken = true;
    }
    s.is_jumping = s.jump_ticks <= car::jump::min_ticks ||
                   (!s.jump_hold_broken && s.controls.jump &&
                    s.jump_ticks <= car::jump::max_ticks);
    if (!s.is_jumping) {
      s.jump_ticks = 1;
    }
  }
  if (!s.is_jumping) {
    return Vec3A::zero();
  }
  Vec3A up_dir = quat_axes(rb.world_quat).up;
  float mass = mut.car_mass;
  if (s.jump_ticks == 1) {
    if (car.info.config.three_wheels) {
      three_wheel_apply_jump_torque(rb, tick_start_basis);
    }
    Vec3A jump_impulse =
        (up_dir * (mut.jump_immediate_force * mass)) * uu_to_bt;
    rb.add_linear_impulse(jump_impulse * (1.0f / mass), false, false);
    rb.limit_vels(car::max_speed * uu_to_bt, car::max_ang_speed);
  }
  return (up_dir * (mut.jump_accel * mass)) * uu_to_bt;
}

RS_HD bool
car_update_double_jump_or_flip(Car &car, RigidBody &rb, const World &w,
                               const MutatorConfig &mut, bool jump_pressed,
                               float forward_speed_uu, bool was_is_jumping,
                               const Mat3A &tick_start_basis) {
  using namespace consts;
  CarState &s = car.state;
  if (s.cache.is_on_ground) {
    s.has_double_jumped = false;
    s.has_flipped = false;
    s.air_time = 0.0f;
    s.air_time_since_jump = 0.0f;
    s.flip_time += tick_time;
    return false;
  }
  s.air_time += tick_time;
  if (s.has_jumped && !was_is_jumping && !s.is_jumping) {
    s.air_time_since_jump += tick_time;
  } else {
    s.air_time_since_jump = 0.0f;
  }
  if (jump_pressed && s.air_time_since_jump < car::jump::doublejump_max_delay) {
    Vec3A dodge_input =
        quantize_axis_inputs(s.controls.pyr() * Vec3A{-1.0f, 1.0f, 1.0f});
    float input_magnitude = abs_f32(dodge_input.x) + abs_f32(dodge_input.y) +
                            abs_f32(dodge_input.z);
    bool is_flip_input = input_magnitude >= car.info.config.dodge_deadzone;
    bool can_use =
        (!s.is_auto_flipping && !s.has_double_jumped && !s.has_flipped) ||
        (is_flip_input ? mut.unlimited_flips : mut.unlimited_double_jumps);
    if (can_use) {
      s.has_jumped = true;
      s.cache.jump_blocked = true;
      if (is_flip_input) {
        s.flip_time = 0.0f;
        car.flip_clock_started = true;
        s.has_flipped = true;
        s.is_flipping = true;
        Vec3A dodge_dir = dodge_input;
        dodge_dir.y += dodge_dir.z;
        if (abs_f32(dodge_dir.x) < 0.1f && abs_f32(dodge_dir.y) < 0.1f) {
          dodge_dir = Vec3A::zero();
        } else {
          dodge_dir = dodge_dir.with_z(0.0f).normalize_or_zero();
        }
        Vec3A deadzone_dir =
            Vec3A::select(dodge_dir.abs().cmplt(Vec3A::splat(0.1f)),
                          Vec3A::zero(), dodge_dir);
        s.flip_rel_torque = {-dodge_dir.y, dodge_dir.x, 0.0f};
        if (deadzone_dir.length_squared() > k_f32_epsilon * k_f32_epsilon) {
          bool backwards =
              abs_f32(forward_speed_uu) < 100.0f
                  ? is_sign_negative_f32(deadzone_dir.x)
                  : signum_f32(deadzone_dir.x) != signum_f32(forward_speed_uu);
          float max_speed_scale_x =
              backwards ? car::flip::backward_impulse_max_speed_scale
                        : car::flip::forward_impulse_max_speed_scale;
          float ratio = abs_f32(forward_speed_uu) / car::max_speed;
          float mass = mut.car_mass;
          float inv_mass = 1.0f / mass;
          float dodge_imp = car::flip::initial_vel_scale * mass;
          float dodge_imp_x =
              backwards ? round_ties_even(dodge_imp *
                                          car::flip::backward_impulse_scale_x)
                        : dodge_imp;
          Vec3A initial{deadzone_dir.x * dodge_imp_x,
                        deadzone_dir.y * dodge_imp, 0.0f};
          initial.x *= ((max_speed_scale_x - 1.0f) * ratio) + 1.0f;
          initial.y *=
              ((car::flip::side_impulse_max_speed_scale - 1.0f) * ratio) + 1.0f;
          Vec3A forward_2d =
              dodge_direction(*w.s, quat_axes(rb.world_quat).forward);
          Vec3A right_2d{-forward_2d.y, forward_2d.x, 0.0f};
          Vec3A final_delta = initial.x * forward_2d + initial.y * right_2d;
          Vec3A impulse_bt = final_delta * uu_to_bt;
          rb.add_linear_impulse(impulse_bt * inv_mass, false, false);
          rb.limit_vels(car::max_speed * uu_to_bt, car::max_ang_speed);
        }
      } else {
        if (car.info.config.three_wheels) {
          three_wheel_apply_jump_torque(rb, tick_start_basis);
        }
        float mass = mut.car_mass;
        Vec3A jump_impulse =
            (quat_axes(rb.world_quat).up * (mut.jump_immediate_force * mass)) *
            uu_to_bt;
        rb.add_linear_impulse(jump_impulse * (1.0f / mass), false, false);
        rb.limit_vels(car::max_speed * uu_to_bt, car::max_ang_speed);
        s.has_double_jumped = true;
      }
    }
  }
  if (s.is_flipping) {
    float pre = s.flip_time;
    bool still = s.has_flipped && pre < car::flip::torque_time;
    s.is_flipping = still;
    s.flip_time = still ? pre + tick_time : tick_time;
    return !still;
  }
  s.flip_time += tick_time;
  return false;
}

struct ForceAndTorque {
  Vec3A force;
  Vec3A torque;
};

RS_HD ForceAndTorque car_auto_roll_force_and_torque(
    const Car &car, const RigidBody &rb, int num_in_contact, bool has_cached_up,
    Vec3A cached_up, float car_mass) {
  using namespace consts;
  const CarState &s = car.state;
  if (!car.sticky_gate_prev && !s.cache.has_world_contact_normal) {
    return {Vec3A::zero(), Vec3A::zero()};
  }
  Vec3A ground_up;
  if (car.sticky_gate_prev && num_in_contact > 0) {
    ground_up = has_cached_up
                    ? cached_up
                    : car.vehicle.get_upwards_dir_from_wheel_contacts(rb);
  } else {
    ground_up = s.cache.world_contact_normal;
  }
  Vec3A ground_down = -ground_up;
  QuatAxes axes = quat_axes(rb.world_quat);
  Vec3A fwd = axes.forward;
  Vec3A right = axes.right;
  Vec3A cross_right = ground_up.cross(fwd);
  Vec3A cross_forward = ground_down.cross(cross_right);
  float right_dot = clamp_f32(right.dot(cross_right), 0.0f, 1.0f);
  float forward_dot = clamp_f32(fwd.dot(cross_forward), 0.0f, 1.0f);
  Vec3A forward_axis = right.dot(ground_up) >= 0.0f ? -fwd : fwd;
  Vec3A right_axis = fwd.dot(ground_up) < 0.0f ? -right : right;
  float right_factor = (1.0f - right_dot) * car::autoroll::torque;
  float forward_factor = (1.0f - forward_dot) * car::autoroll::torque;
  Vec3A torque = right_axis * forward_factor + forward_axis * right_factor;
  return {((ground_down * car::autoroll::force) * uu_to_bt) * car_mass, torque};
}

RS_HD void car_update_boost(Car &car, const RigidBody &rb,
                            const MutatorConfig &mut, Vec3A &linear_force) {
  using namespace consts;
  CarState &s = car.state;
  auto apply_accel = [&]() {
    float mass = mut.car_mass;
    Vec3A boost_dir = quat_rotate(rb.world_quat, {1.0f, 0.0f, 0.0f});
    linear_force += (boost_dir * (mut.boost_accel_ground * mass)) * uu_to_bt;
  };
  float cost = (mut.boost_used_per_second / 100.0f) * tick_time;
  float recharge_per_tick =
      (mut.recharge_boost_per_second / 100.0f) * tick_time;
  auto recharge = [&]() {
    if (mut.recharge_boost_enabled &&
        s.time_since_boosted >= mut.recharge_boost_delay) {
      s.set_car_boost_amount(s.car_boost_amount() + recharge_per_tick);
    }
  };
  if (s.is_boosting) {
    s.set_car_boost_amount(max_f32_c(s.car_boost_amount() - cost, 0.0f));
    bool depleted = s.boost == 0.0f;
    bool latch_expired =
        !s.controls.boost && s.boosting_time >= car::boost::min_time;
    if (depleted || latch_expired) {
      s.is_boosting = false;
      s.boosting_time = 0.0f;
      s.time_since_boosted += tick_time;
      recharge();
    } else {
      s.is_boosting = true;
      s.boosting_time += tick_time;
      s.time_since_boosted = 0.0f;
      apply_accel();
    }
  } else if (s.controls.boost && s.boost > 0.0f) {
    s.is_boosting = true;
    s.boosting_time += tick_time;
    s.time_since_boosted = 0.0f;
    apply_accel();
  } else {
    s.is_boosting = false;
    s.boosting_time = 0.0f;
    s.time_since_boosted += tick_time;
    recharge();
  }
  if (s.boost < 0.0f || s.boost > mut.car_max_boost_amount) {
    s.set_car_boost_amount(clamp_f32(s.boost, 0.0f, mut.car_max_boost_amount) /
                           100.0f);
    if (s.boost > mut.car_max_boost_amount) {
      s.boost = mut.car_max_boost_amount;
    }
  }
}

RS_HD bool car_auto_flip_gate(const Car &car, const RigidBody &rb,
                              const World &w) {
  using namespace consts;
  const CarState &s = car.state;
  if (!s.cache.has_world_contact_normal) {
    return false;
  }
  Vec3A wcn = s.cache.world_contact_normal;
  if (wcn.z <= car::autoflip::norm_z_thresh) {
    return false;
  }
  Vec3A tick_start_up = auto_flip_up(*w.s, rb.world_quat);
  return wcn.dot(tick_start_up) < car::autoflip::up_dot_thresh;
}

struct AutoFlipPress {
  bool starts;
  bool takes_press;
};

RS_HD AutoFlipPress
car_resolve_auto_flip_press(const Car &car, const RigidBody &rb, const World &w,
                            bool jump_pressed, bool is_flipping_at_tick_start) {
  if (!jump_pressed || is_flipping_at_tick_start) {
    return {false, false};
  }
  bool starts = !car.state.is_auto_flipping && car_auto_flip_gate(car, rb, w);
  return {starts, car.state.is_auto_flipping || starts};
}

RS_HD void car_update_auto_flip(Car &car, RigidBody &rb,
                                const MutatorConfig &mut, bool starts,
                                const Mat3A &tick_start_basis) {
  using namespace consts;
  CarState &s = car.state;
  if (starts) {
    const Mat3A &rot = s.phys.rot_mat;
    float roll = -game_atan2f(rot.y_axis.z, rot.z_axis.z);
    float abs_roll = abs_f32(roll);
    float flip_time = car.info.config.three_wheels
                          ? car::autoflip::three_wheel_time
                          : car::autoflip::time;
    s.auto_flip_timer = static_cast<float>(
        static_cast<double>(flip_time) *
        (static_cast<double>(abs_roll) / 3.14159265358979323846));
    s.auto_flip_torque_scale = roll > 0.0f ? 1.0f : -1.0f;
    s.is_auto_flipping = true;
    float mass = mut.car_mass;
    Vec3A impulse =
        ((quat_axes(rb.world_quat).up * -car::autoflip::impulse) * uu_to_bt) *
        mass;
    rb.add_linear_impulse(impulse * (1.0f / mass), false, false);
  }
  if (s.is_auto_flipping) {
    if (s.auto_flip_timer <= 0.0f) {
      s.is_auto_flipping = false;
      s.auto_flip_timer = 0.0f;
    } else {
      Vec3A forward = quat_axes(rb.world_quat).forward;
      float scale = s.auto_flip_torque_scale;
      Vec3A torque{(forward.x * car::autoflip::ang_vel_delta) * scale,
                   (forward.y * car::autoflip::ang_vel_delta) * scale,
                   (forward.z * car::autoflip::ang_vel_delta) * scale};
      rb.ang_vel +=
          car_torque_delta(tick_start_basis, rb.inv_inertia_local, torque);
      s.auto_flip_timer -= tick_time;
    }
  }
}

struct CarTickStart {
  Vec3A pos;
  Vec3A vel;
};

RS_HD Vec3A car_quantized_drive_velocity(Vec3A tick_start_vel, Vec3A vel_bt) {
  using namespace consts;
  if (vel_bt == tick_start_vel * uu_to_bt) {
    return tick_start_vel;
  }
  return quantize_velocity_uu(vel_bt * bt_to_uu);
}

RS_HD bool car_flip_zdamp_active(const CarState &s) {
  using namespace consts;
  return !s.is_demoed && !s.cache.is_on_ground && s.is_flipping &&
         s.flip_time >= car::flip::z_damp_start &&
         s.flip_time <= car::flip::torque_time;
}

RS_HD void car_apply_flip_zdamp_prepass(Car &car, World &w, float car_mass,
                                        Vec3A tick_start_vel) {
  using namespace consts;
  const CarState &s = car.state;
  if (!car_flip_zdamp_active(s)) {
    return;
  }
  RigidBody &rb = w.dyn_body(car.rigid_body_idx);
  if (rb.lin_vel.z < 0.0f || s.flip_time < car::flip::z_damp_end) {
    Vec3A vel_uu = car_quantized_drive_velocity(tick_start_vel, rb.lin_vel);
    float dv_uu = (-vel_uu.z) * car::flip::z_damp_120;
    if (abs_f32(dv_uu) >= car::flip::z_damp_min_speed) {
      float inv_mass = 1.0f / car_mass;
      float impulse = (dv_uu * uu_to_bt) * (1.0f / inv_mass);
      rb.lin_vel.z += impulse * inv_mass;
    }
  }
  reproject_car_velocities(rb);
}

RS_HD void car_copy_tick_start_motion(Car &car, const RigidBody &rb) {
  car.state.phys.rot_mat = rb.world_trans.matrix3;
  car.state.phys.vel = rb.lin_vel * consts::bt_to_uu;
  car.state.phys.ang_vel = rb.ang_vel;
}

RS_HD void car_prepare_respawned_tick_start(Car &car, RigidBody &rb,
                                            Mat3A &tick_start_basis,
                                            CarTickStart &tick_start) {
  tick_start.pos = rb.world_trans.translation * consts::bt_to_uu;
  tick_start_basis = rb.world_trans.matrix3;
  tick_start.vel = quantize_body_motion(rb);
  quantize_body_own_rotation(rb);
  car_copy_tick_start_motion(car, rb);
}

RS_HD bool car_activate_for_tick(Car &car, RigidBody &rb,
                                 const StaticWorldData &world, Rng &rng,
                                 GameMode mode, const MutatorConfig &mut,
                                 Mat3A &tick_start_basis,
                                 CarTickStart &tick_start) {
  using namespace consts;
  CarState &s = car.state;
  if (s.is_demoed) {
    s.demo_respawn_timer = max_f32_c(s.demo_respawn_timer - tick_time, 0.0f);
    if (s.demo_respawn_timer == 0.0f) {
      CarControls controls = s.controls;
      car_respawn(car, rb, world, rng, mode, mut.car_spawn_boost_amount);
      s.controls = controls;
      car_prepare_respawned_tick_start(car, rb, tick_start_basis, tick_start);
    } else {
      rb.set_activation_state(ActivationState::DisableSimulation);
      rb.collision_flags |= k_flag_no_contact_response;
      return false;
    }
  }
  rb.force_activate();
  rb.collision_flags =
      static_cast<uint8_t>(rb.collision_flags & ~k_flag_no_contact_response);
  return true;
}

struct FlipPhase {
  bool is_flipping_at_start;
  bool prev_is_flipping;
  float prev_flip_time;
  bool ended;
};

RS_HD FlipPhase car_update_jump_and_flip(
    Car &car, RigidBody &rb, const World &w, const MutatorConfig &mut,
    bool jump_press, bool auto_flip_starts, float forward_speed_uu,
    const Mat3A &tick_start_basis, Vec3A &jump_force) {
  CarState &s = car.state;
  bool tick_start_is_flipping = s.is_flipping;
  if (s.cache.is_on_ground) {
    if (s.is_flipping) {
      s.flip_time = 0.0f;
    }
    s.is_flipping = false;
  }
  bool was_is_jumping = s.is_jumping;
  jump_force = car_update_jump(car, rb, mut, jump_press, tick_start_basis);
  car_update_auto_flip(car, rb, mut, auto_flip_starts, tick_start_basis);
  bool prev_is_flipping = s.is_flipping;
  float prev_flip_time = s.flip_time;
  bool flip_ended = car_update_double_jump_or_flip(
      car, rb, w, mut, jump_press, forward_speed_uu, was_is_jumping,
      tick_start_basis);
  return {tick_start_is_flipping, prev_is_flipping, prev_flip_time, flip_ended};
}

RS_HD Vec3A car_apply_pre_tick_forces(Car &car, RigidBody &rb,
                                      const MutatorConfig &mut,
                                      float quant_throttle, int num_in_contact,
                                      FlipPhase flip, bool has_cached_up,
                                      Vec3A cached_up, Vec3A prior_sticky) {
  CarState &s = car.state;
  int world_wheels = s.cache.world_wheels_prev;
  ForceAndTorque auto_roll{Vec3A::zero(), Vec3A::zero()};
  if (quant_throttle != 0.0f && !car.info.config.three_wheels &&
      !s.is_flipping && !flip.is_flipping_at_start && !flip.ended &&
      world_wheels < 4 &&
      (world_wheels > 0 || s.cache.has_world_contact_normal)) {
    auto_roll = car_auto_roll_force_and_torque(
        car, rb, world_wheels, has_cached_up, cached_up, mut.car_mass);
  }
  Vec3A linear_force = auto_roll.force;
  if (has_cached_up) {
    linear_force += prior_sticky;
  }
  if (!s.cache.is_on_ground) {
    AirForceAndTorques air =
        car_air_force_and_torques(car, rb, mut, num_in_contact, quant_throttle,
                                  flip.prev_is_flipping, flip.prev_flip_time);
    if (air.force != Vec3A::zero()) {
      linear_force += air.force;
    }
    car_apply_world_torques(rb, auto_roll.torque, air);
  } else {
    car_apply_world_torques(rb, auto_roll.torque,
                            {Vec3A::zero(), Vec3A::zero(), Vec3A::zero(),
                             Vec3A::zero(), Vec3A::zero()});
  }
  s.cache.has_world_contact_normal = false;
  s.cache.world_contact_normal = Vec3A::zero();
  car_update_boost(car, rb, mut, linear_force);
  return linear_force;
}

RS_HD void car_apply_tick_force(RigidBody &rb, const MutatorConfig &mut,
                                Vec3A linear_force, Vec3A jump_force) {
  using namespace consts;
  Vec3A gravity_force = (mut.gravity * uu_to_bt) * mut.car_mass;
  Vec3A total_force = (linear_force + jump_force) + gravity_force;
  if (total_force != Vec3A::zero()) {
    rb.add_linear_impulse((total_force * rb.inv_mass) * tick_time, false, true);
  }
}

RS_HD void car_release_jump_block(CarState &s) {
  bool grounded = s.cache.is_on_ground;
  if (grounded && !s.cache.jump_cached_ground) {
    s.cache.jump_blocked = false;
  }
  s.cache.jump_cached_ground = grounded;
  if (s.cache.jump_blocked && grounded && !s.is_jumping &&
      s.cache.jump_inactive >= consts::car::jump::jump_block_time) {
    s.cache.jump_blocked = false;
  }
}

RS_HD void car_update_jump_rearm(CarState &s) {
  using namespace consts;
  if (s.has_jumped && !s.is_jumping && s.cache.is_on_ground &&
      s.cache.jump_elapsed >= car::jump::ground_rearm_time) {
    for (int i = 0; i < 4; ++i) {
      if (s.cache.wheel_has_contact[i] &&
          s.cache.wheels_with_contact[i].hit_normal.z >
              car::jump::flat_ground_normal_z) {
        s.has_jumped = false;
        break;
      }
    }
  }
  s.cache.jump_elapsed =
      s.is_jumping || s.has_jumped ? s.cache.jump_elapsed + tick_time : 0.0f;
}

RS_HD void car_limit_auto_flip_spin(const Car &car, RigidBody &rb) {
  if (car.state.is_auto_flipping) {
    rb.ang_vel = limit_length(rb.ang_vel, consts::car::max_ang_speed);
  }
}

struct CarPreTick {
  Vec3A jump_force;
  Vec3A lin_vel_before_jump;
  FlipPhase flip;
  float forward_speed_uu;
};

RS_HDI bool car_pre_tick_begin(Car &car, World &w, Rng &rng, GameMode mode,
                               const MutatorConfig &mut,
                               Mat3A &tick_start_basis,
                               CarTickStart &tick_start, CarPreTick &pre) {
  using namespace consts;
  RigidBody &rb = w.dyn_body(car.rigid_body_idx);
  CarState &s = car.state;
  bool reproject =
      !s.is_demoed && !s.is_auto_flipping && !car_flip_zdamp_active(s);
  if (!car_activate_for_tick(car, rb, *w.s, rng, mode, mut, tick_start_basis,
                             tick_start)) {
    return false;
  }
  car_release_jump_block(s);
  bool jump_pressed = s.controls.jump && !s.cache.prev_controls.jump;
  AutoFlipPress auto_flip =
      car_resolve_auto_flip_press(car, rb, w, jump_pressed, s.is_flipping);
  bool jump_press = jump_pressed && !auto_flip.takes_press;
  bool defer_reproject = reproject && jump_press && !s.cache.is_on_ground;
  if (reproject && !defer_reproject) {
    reproject_car_velocities(rb);
  }
  Vec3A forward = quat_rotate(rb.world_quat, {1.0f, 0.0f, 0.0f});
  pre.lin_vel_before_jump = rb.lin_vel;
  pre.forward_speed_uu = forward.dot(
      car_quantized_drive_velocity(tick_start.vel, pre.lin_vel_before_jump));
  pre.flip = car_update_jump_and_flip(car, rb, w, mut, jump_press,
                                      auto_flip.starts, pre.forward_speed_uu,
                                      tick_start_basis, pre.jump_force);
  if (defer_reproject && rb.lin_vel == pre.lin_vel_before_jump) {
    reproject_car_velocities(rb);
    pre.lin_vel_before_jump = rb.lin_vel;
    pre.forward_speed_uu = forward.dot(
        car_quantized_drive_velocity(tick_start.vel, pre.lin_vel_before_jump));
  }
  s.cache.jump_inactive =
      s.is_jumping ? 0.0f : s.cache.jump_inactive + tick_time;
  return true;
}

RS_HDI void car_pre_tick_finish(Car &car, World &w, const MutatorConfig &mut,
                                const CarPreTick &pre, Vec3A tick_start_vel,
                                const Mat3A *car_inertia_bases,
                                const VehicleHit *precomputed_hits,
                                float *deferred_throttle) {
  using namespace consts;
  RigidBody &rb = w.dyn_body(car.rigid_body_idx);
  CarState &s = car.state;
  float quant_throttle = quantize_axis_input(s.controls.throttle);
  int num_in_contact = s.num_wheels_in_contact();
  Vec3A wheel_vel_uu =
      rb.lin_vel == pre.lin_vel_before_jump
          ? car_quantized_drive_velocity(tick_start_vel,
                                         pre.lin_vel_before_jump)
          : quantize_velocity_uu(
                limit_length(rb.lin_vel * bt_to_uu, car::max_speed));
  Vec3A wheel_forward =
      quat_rotate(tick_start_quat(rb.world_trans.matrix3), {1.0f, 0.0f, 0.0f});
  float wheel_forward_speed_uu = wheel_forward.dot(wheel_vel_uu);
  car_update_wheel_controls(car, wheel_forward_speed_uu, quant_throttle);
  bool refresh_sticky = car.refresh_sticky_on_step;
  car.refresh_sticky_on_step = false;
  Vec3A prior_up = Vec3A::zero();
  bool has_prior_up = car_prior_sticky_up(car, rb, refresh_sticky, prior_up);
  Vec3A prior_sticky =
      has_prior_up ? car_sticky_force(car, prior_up, wheel_forward_speed_uu,
                                      quant_throttle, mut)
                   : Vec3A::zero();
  Vec3A linear_force =
      car_apply_pre_tick_forces(car, rb, mut, quant_throttle, num_in_contact,
                                pre.flip, has_prior_up, prior_up, prior_sticky);
  if (deferred_throttle) {
    car_apply_tick_force(rb, mut, linear_force, pre.jump_force);
    *deferred_throttle = quant_throttle;
    return;
  }
  car.vehicle.update(w, tick_time, s.handbrake_val, quant_throttle,
                     car.info.config.three_wheels, precomputed_hits,
                     car_inertia_bases);
  if (refresh_sticky && car.vehicle.num_world_contacts() != 0) {
    Vec3A upwards_dir = car.vehicle.get_upwards_dir_from_wheel_contacts(rb);
    linear_force = car_sticky_force(car, upwards_dir, pre.forward_speed_uu,
                                    quant_throttle, mut) +
                   linear_force;
  }
  car_apply_tick_force(rb, mut, linear_force, pre.jump_force);
  car_limit_auto_flip_spin(car, rb);
  car_update_contact_state(car, w);
  car_update_jump_rearm(s);
}

RS_HDI void car_post_tick_update(Car &car, const RigidBody &rb,
                                 float speed_sq) {
  using namespace consts;
  constexpr float start_sq =
      car::supersonic::start_speed * car::supersonic::start_speed;
  constexpr float maintain_sq =
      car::supersonic::maintain_min_speed * car::supersonic::maintain_min_speed;
  CarState &s = car.state;
  s.phys.rot_mat = rb.world_trans.matrix3;
  if (s.is_supersonic) {
    if (speed_sq >= start_sq) {
      s.supersonic_grace_timer = 0.0f;
    } else if (speed_sq < maintain_sq) {
      s.is_supersonic = false;
      s.supersonic_grace_timer = 0.0f;
    } else {
      s.supersonic_grace_timer += tick_time;
      if (s.supersonic_grace_timer >= car::supersonic::maintain_max_time) {
        s.is_supersonic = false;
        s.supersonic_grace_timer = 0.0f;
      }
    }
  } else if (speed_sq >= start_sq) {
    s.is_supersonic = true;
    s.supersonic_grace_timer = 0.0f;
  } else {
    s.supersonic_grace_timer = 0.0f;
  }
  if (s.has_jumped && !s.is_jumping && s.cache.is_on_ground &&
      s.air_time > 0.0f) {
    int num_contacts = 0;
    bool all_extending = true;
    for (int i = 0; i < k_num_wheels; ++i) {
      const WheelInfo &wheel = car.vehicle.wheels[i];
      if (!wheel.has_raycast) {
        continue;
      }
      ++num_contacts;
      if (!(wheel.raycast_info.suspension_relative_vel > 1.0f)) {
        all_extending = false;
        break;
      }
    }
    bool leaving = num_contacts != 0 && all_extending;
    if (!leaving) {
      s.has_jumped = false;
    }
  } else if (s.has_jumped && !s.is_jumping && s.cache.is_on_ground &&
             s.jump_ticks > car::jump::settled_rearm_ticks) {
    s.has_jumped = false;
  }
  s.bump_cooldown_timer = max_f32_c(s.bump_cooldown_timer - tick_time, 0.0f);
  s.cache.prev_controls = s.controls;
}

RS_HD void car_finish_physics_tick(Car &car, RigidBody &rb) {
  using namespace consts;
  if (car.state.is_demoed && !rb.is_active()) {
    return;
  }
  if (car.vel_impulse_cache != Vec3A::zero()) {
    rb.lin_vel += car.vel_impulse_cache;
    car.vel_impulse_cache = Vec3A::zero();
  }
  Vec3A vel_uu = rb.lin_vel * bt_to_uu;
  if (!car.state.is_demoed) {
    car_post_tick_update(car, rb, vel_uu.length_squared());
  }
  car.state.phys.pos = rb.world_trans.translation * bt_to_uu;
  car.state.phys.vel = vel_uu;
  car.state.phys.ang_vel = rb.ang_vel;
}

}
