#pragma once

#include <cstdint>

#include "rsc/math/hd.hpp"
#include "rsc/math/shared.hpp"
#include "rsc/math/vec.hpp"

namespace rsc {

enum class GameMode : uint8_t {
  Soccar,
  Hoops,
  Heatseeker,
  Snowday,
  Dropshot,
  TheVoid
};

enum class Team : uint8_t { Blue, Orange };

RS_HDI float team_y_dir(Team t) {
  return static_cast<float>(static_cast<int8_t>(t) * 2 - 1);
}

enum class DemoMode : uint8_t { Normal, OnContact, Disabled };

struct PhysicsCoefs {
  float friction;
  float restitution;
};

struct CarSpawnPos {
  float x, y, yaw_ang;
};

struct SeededTorqueWave {
  float frequency;
  float amplitude;
};

struct SeededTorqueWaves {
  SeededTorqueWave pitch;
  SeededTorqueWave yaw;
  SeededTorqueWave roll;
};

namespace consts {

inline constexpr float bt_to_uu = 50.0f;
inline constexpr float uu_to_bt = 1.0f / 50.0f;
inline constexpr float tick_rate = 120.0f;
inline constexpr float tick_time = 1.0f / tick_rate;
inline constexpr float gravity_z = -650.0f;

RS_HD float uu_to_bt_round_trip(float value) {
  float bt = value * uu_to_bt;
  if (bt * bt_to_uu == value) {
    return bt;
  }
  float up = next_up_f32(bt);
  if (up * bt_to_uu == value) {
    return up;
  }
  float down = next_down_f32(bt);
  if (down * bt_to_uu == value) {
    return down;
  }
  return bt;
}

RS_HD Vec3A uu_to_bt_round_trip_vec(Vec3A value) {
  return {uu_to_bt_round_trip(value.x), uu_to_bt_round_trip(value.y),
          uu_to_bt_round_trip(value.z)};
}

namespace arena {
inline constexpr PhysicsCoefs base_coefs{0.6f, 0.3f};
inline constexpr float soccar_side_wall_origin_z_uu = 992.0f;
inline constexpr float soccar_goal_floor_y_uu = 5584.0f;
inline constexpr float soccar_goal_floor_half_x_bt = 17.69472f;
inline constexpr float soccar_goal_floor_half_y_bt = 8.84736f;
RS_HD Aabb get_aabb(GameMode mode) {
  float max_x = 4096.0f, max_y = 5120.0f, max_z = 2048.0f;
  if (mode == GameMode::Hoops) {
    max_x = 8900.0f / 3.0f;
    max_y = 3581.0f;
    max_z = 1820.0f;
  } else if (mode == GameMode::Dropshot) {
    max_x = 5075.0f;
    max_y = 4592.0f;
    max_z = 2024.0f;
  }
  float floor = mode == GameMode::Dropshot ? 1.5f : 0.0f;
  return {{-max_x, -max_y, floor}, {max_x, max_y, max_z}};
}
}

namespace car {
inline constexpr float mass_bt = 180.0f;
inline constexpr float hitbox_padding_uu = 2.5f;
inline constexpr int num_body_presets = 7;
RS_HD Vec3A hitbox_unpadded_size_uu(int preset) {
  static constexpr float sizes[num_body_presets][3] = {
      {118.00738f, 84.19941f, 36.159073f},  {127.92678f, 83.27995f, 31.3f},
      {128.81978f, 84.670364f, 29.394402f}, {131.49236f, 80.521f, 30.3f},
      {127.01919f, 82.18787f, 34.159073f},  {120.72023f, 76.71031f, 41.659073f},
      {118.00738f, 84.19941f, 36.159073f}};
  return {sizes[preset][0], sizes[preset][1], sizes[preset][2]};
}
inline constexpr PhysicsCoefs base_coefs{0.3f, 0.1f};
inline constexpr PhysicsCoefs hit_ball_coefs{2.0f, 0.0f};
inline constexpr PhysicsCoefs hit_world_coefs{0.3f, 0.3f};
inline constexpr PhysicsCoefs hit_car_coefs{0.09f, 0.1f};
inline constexpr float max_speed = 2300.0f;
inline constexpr float max_ang_speed = 5.5f;
namespace boost {
inline constexpr float max = 100.0f;
inline constexpr float used_per_second = 33.3f;
inline constexpr float min_time = 0.1f;
inline constexpr float accel_ground = 2975.0f / 3.0f;
inline constexpr float accel_air = accel_ground;
inline constexpr float spawn_amount = 33.3f;
inline constexpr float recharge_per_second = 10.0f;
inline constexpr float recharge_delay = 0.25f;
}
namespace supersonic {
inline constexpr float start_speed = 2200.0f;
inline constexpr float maintain_min_speed = start_speed - 100.0f;
inline constexpr float maintain_max_time = 1.0f;
}
namespace demo {
inline constexpr float yaw_limit_deg = 45.572994f;
inline constexpr float pitch_limit_deg = 36.869896f;
}
namespace drive {
inline constexpr float engine_force_uu = 288000.0f;
inline constexpr float brake_force_uu = 10500.0f;
inline constexpr float stopping_forward_vel = 25.0f;
inline constexpr float coasting_brake_factor = 0.15f;
inline constexpr float braking_no_throttle_speed_thresh = 0.01f;
inline constexpr float throttle_deadzone = 0.01f;
inline constexpr float throttle_air_accel = 200.0f / 3.0f;
inline constexpr float powerslide_rise_rate = 5.0f;
inline constexpr float powerslide_fall_rate = 2.0f;
}
namespace jump {
inline constexpr float accel = 4375.0f / 3.0f;
inline constexpr float immediate_force = 875.0f / 3.0f;
inline constexpr uint32_t min_ticks = 3;
inline constexpr uint32_t max_ticks = 24;
inline constexpr uint32_t settled_rearm_ticks = 15;
inline constexpr float min_hold_time = 0.0249f;
inline constexpr float ground_reset_pad = 1.0f / 40.0f;
inline constexpr float ground_rearm_time = min_hold_time + ground_reset_pad;
inline constexpr float flat_ground_normal_z = 0.707f;
inline constexpr float jump_block_time = 0.125f;
inline constexpr float doublejump_max_delay = 1.25f;
}
namespace flip {
inline constexpr float z_damp_120 = 0.35f;
inline constexpr float z_damp_min_speed = 1.0e-4f;
inline constexpr float z_damp_start = 0.15f;
inline constexpr float z_damp_end = 0.21f;
inline constexpr float torque_time = 0.65f;
inline constexpr float torque_min_time = 0.41f;
inline constexpr float pitch_cancel_gate_min_time = 0.041f;
inline constexpr float pitchlock_time = 1.0f;
inline constexpr float pitchlock_extra_time = 0.3f;
inline constexpr float initial_vel_scale = 500.0f;
inline constexpr float torque_x = 260.0f;
inline constexpr float torque_y = 224.0f;
inline constexpr float forward_impulse_max_speed_scale = 1.0f;
inline constexpr float side_impulse_max_speed_scale = 1.9f;
inline constexpr float backward_impulse_max_speed_scale = 2.5f;
inline constexpr float backward_impulse_scale_x = 16.0f / 15.0f;
}
namespace air_control {
inline constexpr float torque_x = 130.0f;
inline constexpr float torque_y = 95.0f;
inline constexpr float torque_z = 400.0f;
inline constexpr float damping_x = 30.0f;
inline constexpr float damping_y = 20.0f;
inline constexpr float damping_z = 50.0f;
inline constexpr float rotator_to_rad =
    2.0f * k_pi / static_cast<float>(1 << 16);
inline constexpr float torque_unit_scale = 1000.0f;
inline constexpr float torque_gate = 1.0e-4f;
inline constexpr float damping_rad_x = damping_x * rotator_to_rad;
inline constexpr float damping_rad_y = damping_y * rotator_to_rad;
inline constexpr float damping_rad_z = damping_z * rotator_to_rad;
}
namespace three_wheel {
inline constexpr float seed_scale = 100.0f;
inline constexpr float seed_inv_scale = 1.0f / seed_scale;
inline constexpr float min_torque = 1.0e-4f;
RS_HDI SeededTorqueWaves jump_torque() {
  return {{1.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 1.0f}};
}
RS_HDI SeededTorqueWaves boost_air_torque() {
  return {{1.0e-4f, 1.0f}, {2.0e-4f, 1.0f}, {3.0e-4f, 2.0f}};
}
}
namespace autoflip {
inline constexpr float impulse = 200.0f;
inline constexpr float ang_vel_delta = 1000.0f;
inline constexpr float time = 0.4f;
inline constexpr float three_wheel_time = 0.2f;
inline constexpr float norm_z_thresh = 0.707f;
inline constexpr float roll_thresh = 2.8f;
inline constexpr float up_dot_thresh = -0.966f;
}
namespace autoroll {
inline constexpr float force = 100.0f;
inline constexpr float torque = 80.0f;
}
namespace bump {
inline constexpr float cooldown_time = 0.25f;
inline constexpr float yaw_limit_deg = 70.0f;
inline constexpr float pitch_limit_deg = 36.869896f;
}
namespace spawn {
inline constexpr float rest_z = 17.0f;
inline constexpr float respawn_z = 36.0f;
inline constexpr float respawn_time = 3.0f;
RS_HD float body_respawn_height_uu(int preset) {
  static constexpr float heights[num_body_presets] = {
      36.02f, 36.01f, 38.84f, 36.0f, 37.53f, 35.05f, 36.0f};
  return heights[preset];
}

RS_HD int kickoff_locations(GameMode mode, const CarSpawnPos *&out) {
  static constexpr CarSpawnPos soccar[5] = {
      {-2048.0f, -2560.0f, k_frac_pi_4 * 1.0f},
      {2048.0f, -2560.0f, k_frac_pi_4 * 3.0f},
      {-256.0f, -3840.0f, k_frac_pi_4 * 2.0f},
      {256.0f, -3840.0f, k_frac_pi_4 * 2.0f},
      {0.0f, -4608.0f, k_frac_pi_4 * 2.0f}};
  static constexpr CarSpawnPos hoops[5] = {
      {-1536.0f, -3072.0f, k_frac_pi_4 * 2.0f},
      {1536.0f, -3072.0f, k_frac_pi_4 * 2.0f},
      {-256.0f, -2816.0f, k_frac_pi_4 * 2.0f},
      {256.0f, -2816.0f, k_frac_pi_4 * 2.0f},
      {0.0f, -3200.0f, k_frac_pi_4 * 2.0f}};
  static constexpr CarSpawnPos dropshot[5] = {
      {-1867.0f, -2380.0f, k_frac_pi_4 * 1.0f},
      {1867.0f, -2380.0f, k_frac_pi_4 * 3.0f},
      {-256.0f, -3576.0f, k_frac_pi_4 * 2.0f},
      {256.0f, -3576.0f, k_frac_pi_4 * 2.0f},
      {0.0f, -4088.0f, k_frac_pi_4 * 2.0f}};
  static constexpr CarSpawnPos heatseeker[4] = {
      {-1000.0f, -4620.0f, k_frac_pi_2},
      {1000.0f, -4620.0f, k_frac_pi_2},
      {-2000.0f, -4620.0f, k_frac_pi_2},
      {2000.0f, -4620.0f, k_frac_pi_2}};
  switch (mode) {
  case GameMode::Hoops:
    out = hoops;
    return 5;
  case GameMode::Dropshot:
    out = dropshot;
    return 5;
  case GameMode::Heatseeker:
    out = heatseeker;
    return 4;
  default:
    out = soccar;
    return 5;
  }
}

RS_HD int respawn_locations(GameMode mode, const CarSpawnPos *&out) {
  static constexpr CarSpawnPos soccar[4] = {{-2304.0f, -4608.0f, k_frac_pi_2},
                                            {-2688.0f, -4608.0f, k_frac_pi_2},
                                            {2304.0f, -4608.0f, k_frac_pi_2},
                                            {2688.0f, -4608.0f, k_frac_pi_2}};
  static constexpr CarSpawnPos hoops[4] = {{-1920.0f, -3072.0f, k_frac_pi_2},
                                           {-1152.0f, -3072.0f, k_frac_pi_2},
                                           {1920.0f, -3072.0f, k_frac_pi_2},
                                           {1152.0f, -3072.0f, k_frac_pi_2}};
  static constexpr CarSpawnPos dropshot[4] = {{-2176.0f, -3410.0f, k_frac_pi_2},
                                              {-1152.0f, -3100.0f, k_frac_pi_2},
                                              {2176.0f, -3410.0f, k_frac_pi_2},
                                              {1152.0f, -3100.0f, k_frac_pi_2}};
  switch (mode) {
  case GameMode::Hoops:
    out = hoops;
    return 4;
  case GameMode::Dropshot:
    out = dropshot;
    return 4;
  default:
    out = soccar;
    return 4;
  }
}
}
}

namespace ball {
inline constexpr float mass_bt = 30.000002f;
inline constexpr float rest_z = 93.15f;
inline constexpr float max_ang_speed = 6.0f;
inline constexpr float drag = 0.03f;
inline constexpr PhysicsCoefs coefs{0.35f, 0.6f};
inline constexpr float hoops_launch_z_vel = 1000.0f;
inline constexpr float hoops_launch_delay = 0.265f;
inline constexpr float max_speed = 6000.0f;
namespace car_hit_impulse {
inline constexpr float forward_scale = 0.65f;
inline constexpr float max_delta_vel_uu = 4600.0f;
inline constexpr float z_scale_normal = 0.35f;
inline constexpr float z_scale_hoops_ground = z_scale_normal * 1.55f;
inline constexpr float z_scale_hoops_normal_z_thresh = 0.1f;
}
}

namespace snowday {
inline constexpr float puck_radius = 114.25f;
inline constexpr float puck_height = 62.5f;
inline constexpr int puck_circle_point_amount = 20;
inline constexpr float puck_mass_bt = 50.0f;
inline constexpr float puck_ground_stick_force = 70.0f;
inline constexpr PhysicsCoefs puck_coefs{0.1f, 0.3f};
}

namespace ball {
RS_HDI float get_radius(GameMode mode) {
  switch (mode) {
  case GameMode::Hoops:
    return 96.3831f;
  case GameMode::Dropshot:
    return 100.2565f;
  case GameMode::Snowday:
    return snowday::puck_radius;
  default:
    return 91.24999f;
  }
}
}

namespace goal {
inline constexpr float soccar_goal_score_base_threshold_y = 5124.25f;
inline constexpr float hoops_goal_score_threshold_z = 270.0f;
}

namespace heatseeker {
inline constexpr float initial_target_speed = 2900.0f;
inline constexpr float target_speed_increment = 85.0f;
inline constexpr float min_speedup_interval = 1.0f;
inline constexpr float target_y = 5120.0f;
inline constexpr float target_z = 320.0f;
inline constexpr float horizontal_blend = 1.45f;
inline constexpr float vertical_blend = 0.78f;
inline constexpr float speed_blend = 0.3f;
inline constexpr float max_turn_pitch =
    7000.0f * k_pi / static_cast<float>(1 << 15);
inline constexpr float max_speed = 4600.0f;
inline constexpr float wall_bounce_change_y_thresh = 300.0f;
inline constexpr float wall_bounce_change_y_normal = 0.5f;
inline constexpr float wall_bounce_force_scale = 1.0f / 3.0f;
inline constexpr float wall_bounce_up_frac = 0.3f;
RS_HDI Vec3A ball_start_pos() { return {-1000.0f, -2220.0f, 92.75f}; }
RS_HDI Vec3A ball_start_vel() { return {0.0f, -65.0f, 650.0f}; }
}

namespace dropshot {
inline constexpr float ball_launch_z_vel = 985.0f;
inline constexpr float ball_launch_delay = 0.26f;
inline constexpr float min_downward_speed_to_damage = 250.0f;
inline constexpr float min_charge_hit_speed = 500.0f;
inline constexpr float min_absorbed_force_for_charge = 2500.0f;
inline constexpr float min_absorbed_force_for_supercharge = 11000.0f;
inline constexpr float min_damage_interval = 0.1f;
inline constexpr float tile_hex_x = 7.6643f;
inline constexpr float tile_hex_y = 8.85f;
inline constexpr float tile_hex_half_y = 4.425f;
inline constexpr float tile_width_x = tile_hex_x * 2.0f * bt_to_uu;
inline constexpr float row_offset_y = (tile_hex_y + tile_hex_half_y) * bt_to_uu;
inline constexpr float tile_offset_y = 2.54736f * bt_to_uu;
inline constexpr int num_tiles_per_team = 70;
inline constexpr int tiles_in_first_row = 13;
inline constexpr int tiles_in_last_row = 7;
inline constexpr int num_tile_rows = tiles_in_first_row - tiles_in_last_row + 1;
}

namespace boost_pads {
inline constexpr float cyl_height = 95.0f;
inline constexpr float cyl_rad_big = 208.0f;
inline constexpr float cyl_rad_small = 176.0f;
inline constexpr float box_height = 64.0f;
inline constexpr float box_rad_big = 160.0f;
inline constexpr float box_rad_small = 96.0f;
inline constexpr float sweep_half_height = 96.0f;
inline constexpr float sweep_half_height_bt = sweep_half_height * uu_to_bt;
inline constexpr float sweep_center_offset_big = 1.0f;
inline constexpr float sweep_center_offset_small = 5.92f;
inline constexpr float max_sweep_travel = 240.0f;
inline constexpr float max_sweep_travel_bt = max_sweep_travel * uu_to_bt;
inline constexpr float max_sweep_travel_sq_bt =
    max_sweep_travel_bt * max_sweep_travel_bt;
inline constexpr float cooldown_big = 10.0f;
inline constexpr float cooldown_small = 4.0f;
inline constexpr float boost_amount_big = 100.0f;
inline constexpr float boost_amount_small = 12.0f;
}

namespace quantize {
inline constexpr float pos_scale = 100.0f;
inline constexpr float vel_scale = 100.0f;
inline constexpr float ang_vel_scale = 10000.0f;
}

namespace curves {
struct SteeringCurves {
  LinearPieceCurve<6> steer;
  LinearPieceCurve<2> powerslide;
};

struct SteeringProfile {
  SteeringCurves radians;
  SteeringCurves degrees;
  bool three_wheels_only;
};

enum class SteeringProfileId : uint8_t {
  Default,
  Dominus,
  Plank,
  Breakout,
  Hybrid,
  Psyclops,
  LegacyPsyclops
};

inline constexpr int k_num_steering_profiles = 7;

template <int N>
RS_HD constexpr LinearPieceCurve<N> radian_curve(const float (&degrees)[N][2]) {
  float radians[N][2] = {};
  for (int i = 0; i < N; ++i) {
    radians[i][0] = degrees[i][0];
    radians[i][1] = degrees[i][1] * k_rads_per_deg;
  }
  return LinearPieceCurve<N>::make(radians);
}

RS_HD constexpr SteeringProfile
four_wheel_steering(const float (&steer)[6], const float (&powerslide)[2]) {
  float steer_points[6][2] = {{0.0f, steer[0]},    {500.0f, steer[1]},
                              {1000.0f, steer[2]}, {1500.0f, steer[3]},
                              {1750.0f, steer[4]}, {3000.0f, steer[5]}};
  float powerslide_points[2][2] = {{0.0f, powerslide[0]},
                                   {2500.0f, powerslide[1]}};
  return {{radian_curve(steer_points), radian_curve(powerslide_points)},
          {LinearPieceCurve<6>::make(steer_points),
           LinearPieceCurve<2>::make(powerslide_points)},
          false};
}

RS_HD constexpr SteeringProfile
with_stored_radians(SteeringProfile profile, const float (&steer)[6][2],
                    const float (&powerslide)[2][2]) {
  profile.radians = {LinearPieceCurve<6>::make(steer),
                     LinearPieceCurve<2>::make(powerslide)};
  return profile;
}

RS_HD const SteeringProfile &steering_profile(SteeringProfileId id) {
  static constexpr float threewheel_steer_radians[6][2] = {
      {0.0f, 0.342473f},    {2300.0f, 0.034837f}, {2300.0f, 0.034837f},
      {2300.0f, 0.034837f}, {2300.0f, 0.034837f}, {2300.0f, 0.034837f}};
  static constexpr float threewheel_steer_degrees[6][2] = {
      {0.0f, 19.62227f},     {2300.0f, 1.9959354f}, {2300.0f, 1.9959354f},
      {2300.0f, 1.9959354f}, {2300.0f, 1.9959354f}, {2300.0f, 1.9959354f}};
  static constexpr float psyclops_powerslide_degrees[2][2] = {
      {0.0f, 24.427292f}, {2500.0f, 7.443766f}};
  static constexpr SteeringProfile default_steering = with_stored_radians(
      four_wheel_steering(
          {30.57051f, 18.294262f, 10.42957f, 6.055888f, 4.874049f, 1.9791787f},
          {22.478458f, 7.2243114f}),
      {{0.0f, 0.53356f},
       {500.0f, 0.31930f},
       {1000.0f, 0.18203f},
       {1500.0f, 0.10570f},
       {1750.0f, 0.08507f},
       {3000.0f, 0.03454f}},
      {{0.0f, 0.39235f}, {2500.0f, 0.12610f}});
  static constexpr SteeringProfile profiles[k_num_steering_profiles] = {
      default_steering,
      four_wheel_steering(
          {29.92381f, 18.018766f, 10.329229f, 6.019903f, 4.850355f, 1.9751166f},
          {22.0869f, 7.1739283f}),
      with_stored_radians(
          four_wheel_steering({30.34271f, 18.198126f, 10.39484f, 6.0434985f,
                               4.8659034f, 1.9777875f},
                              {22.341326f, 7.2069387f}),
          {{0.0f, 0.529582f},
           {500.0f, 0.317619f},
           {1000.0f, 0.181425f},
           {1500.0f, 0.105480f},
           {1750.0f, 0.084926f},
           {3000.0f, 0.034519f}},
          {{0.0f, 0.389930f}, {2500.0f, 0.125785f}}),
      four_wheel_steering(
          {30.559761f, 18.289745f, 10.427944f, 6.05531f, 4.873669f, 1.9791138f},
          {22.472004f, 7.2235003f}),
      four_wheel_steering({30.580456f, 18.298435f, 10.431071f, 6.056422f,
                           4.874399f, 1.9792384f},
                          {22.484425f, 7.225061f}),
      {{LinearPieceCurve<6>::make(threewheel_steer_radians),
        radian_curve(psyclops_powerslide_degrees)},
       {LinearPieceCurve<6>::make(threewheel_steer_degrees),
        LinearPieceCurve<2>::make(psyclops_powerslide_degrees)},
       true},
      {{LinearPieceCurve<6>::make(threewheel_steer_radians),
        default_steering.radians.powerslide},
       {LinearPieceCurve<6>::make(threewheel_steer_degrees),
        default_steering.degrees.powerslide},
       true}};
  return profiles[static_cast<int>(id)];
}

RS_HD SteeringProfileId preset_steering_profile(int preset) {
  static constexpr SteeringProfileId profiles[] = {
      SteeringProfileId::Default, SteeringProfileId::Dominus,
      SteeringProfileId::Plank,   SteeringProfileId::Breakout,
      SteeringProfileId::Hybrid,  SteeringProfileId::Default,
      SteeringProfileId::Psyclops};
  return profiles[preset];
}

RS_HD const LinearPieceCurve<5> &drive_speed_torque_factor() {
  static constexpr float pts[5][2] = {{-1410.0f, 0.0f},
                                      {-1400.0f, 0.1f},
                                      {0.0f, 1.0f},
                                      {1400.0f, 0.1f},
                                      {1410.0f, 0.0f}};
  static constexpr LinearPieceCurve<5> c = LinearPieceCurve<5>::make(pts);
  return c;
}
RS_HD const LinearPieceCurve<5> &ball_car_extra_impulse_factor() {
  static constexpr float pts[5][2] = {{0.0f, 0.65f},
                                      {500.0f, 0.65f},
                                      {1400.0f, 0.60f},
                                      {2300.0f, 0.55f},
                                      {4600.0f, 0.30f}};
  static constexpr LinearPieceCurve<5> c = LinearPieceCurve<5>::make(pts);
  return c;
}
RS_HD const LinearPieceCurve<3> &bump_impulse_ground() {
  static constexpr float pts[3][2] = {
      {0.0f, 150.0f}, {1400.0f, 200000.0f}, {2200.0f, 275000.0f}};
  static constexpr LinearPieceCurve<3> c = LinearPieceCurve<3>::make(pts);
  return c;
}
RS_HD const LinearPieceCurve<3> &bump_impulse_air() {
  static constexpr float pts[3][2] = {
      {0.0f, 150.0f}, {1400.0f, 250000.0f}, {2200.0f, 350000.0f}};
  static constexpr LinearPieceCurve<3> c = LinearPieceCurve<3>::make(pts);
  return c;
}
RS_HD const LinearPieceCurve<3> &bump_impulse_up() {
  static constexpr float pts[3][2] = {
      {0.0f, 50.0f}, {1400.0f, 50000.0f}, {2200.0f, 75000.0f}};
  static constexpr LinearPieceCurve<3> c = LinearPieceCurve<3>::make(pts);
  return c;
}
}

}

}
