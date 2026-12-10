#pragma once

#include <cstdint>

#include "rsc/sim/arena.hpp"

namespace rsc {

RS_HD void arena_set_ball_state(const ArenaStatic &st, Arena &a,
                                const BallState &state) {
  World w = arena_world(st, a);
  ball_set_state(a.ball, w.dyn_body(a.ball.rigid_body_idx), state);
}

RS_HD void arena_sleep_ball(const ArenaStatic &st, Arena &a) {
  World w = arena_world(st, a);
  RigidBody &rb = w.dyn_body(a.ball.rigid_body_idx);
  a.ball.state.phys.vel = Vec3A::zero();
  a.ball.state.phys.ang_vel = Vec3A::zero();
  rb.lin_vel = Vec3A::zero();
  rb.ang_vel = Vec3A::zero();
  rb.clear_accum_vels();
  rb.activation = ActivationState::Sleeping;
  a.ball.state.activation_state = ActivationState::Sleeping;
  a.ball.state.deactivation_time = rb.deactivation_time;
}

RS_HD void arena_wake_ball(const ArenaStatic &st, Arena &a) {
  World w = arena_world(st, a);
  a.ball.state.activation_state = ActivationState::Active;
  a.ball.state.deactivation_time = 0.0f;
  w.dyn_body(a.ball.rigid_body_idx).force_activate();
}

RS_HD void arena_set_car_state_full(const ArenaStatic &st, Arena &a,
                                    uint32_t car_idx, const CarState &state) {
  World w = arena_world(st, a);
  Car &car = a.cars[car_idx];
  car_set_state(car, w.dyn_body(car.rigid_body_idx), state);
}

RS_HD void arena_set_car_state(const ArenaStatic &st, Arena &a,
                               uint32_t car_idx, const CarState &core) {
  arena_set_car_state_full(st, a, car_idx, car_state_from_core(core));
  car_reset_transient_contacts(a.cars[car_idx]);
}

RS_HD void arena_car_inertia_bases(const Arena &a, const World &w,
                                   Mat3A *bases) {
  for (uint32_t c = 0; c < a.num_cars; ++c) {
    bases[c] = w.body(a.cars[c].rigid_body_idx).world_trans.matrix3;
  }
}

RS_HD void arena_refresh_car_sticky_gate(const ArenaStatic &st, Arena &a,
                                         uint32_t car_idx) {
  World w = arena_world(st, a);
  Mat3A bases[k_max_cars];
  arena_car_inertia_bases(a, w, bases);
  car_refresh_sticky_gate(a.cars[car_idx], w, bases);
}

RS_HD void arena_refresh_collision_bounds(const ArenaStatic &st, Arena &a) {
  World w = arena_world(st, a);
  collision_update_aabbs(w);
}

RS_HD void arena_restore_broadphase_bounds(const ArenaStatic &st, Arena &a,
                                           const Aabb *bounds) {
  World w = arena_world(st, a);
  collision_apply_aabbs(w, bounds);
}

RS_HD void arena_refresh_car_contacts(const ArenaStatic &st, Arena &a,
                                      uint32_t car_idx) {
  World w = arena_world(st, a);
  collision_update_aabbs(w);
  Mat3A bases[k_max_cars];
  arena_car_inertia_bases(a, w, bases);
  car_refresh_contacts(a.cars[car_idx], w, bases);
}

RS_HD void arena_refresh_car_contact_state(const ArenaStatic &st, Arena &a,
                                           uint32_t car_idx) {
  World w = arena_world(st, a);
  collision_update_aabbs(w);
  car_refresh_contact_state(a.cars[car_idx], w);
}

RS_HD void arena_respawn_car(const ArenaStatic &st, Arena &a,
                             uint32_t car_idx) {
  World w = arena_world(st, a);
  Car &car = a.cars[car_idx];
  car_respawn(car, w.dyn_body(car.rigid_body_idx), *w.s, a.rng, st.mode,
              a.mutators.car_spawn_boost_amount);
}

RS_HD void arena_demolish_car(Arena &a, uint32_t car_idx) {
  car_demolish(a.cars[car_idx], a.mutators.respawn_delay);
}

RS_HD void
arena_seed_car_world_wheel_normals(Arena &a, uint32_t car_idx,
                                   const WorldWheelNormals &normals) {
  car_seed_world_wheel_normals(a.cars[car_idx], normals);
}

struct ProxyOrderOp {
  uint8_t car_order[k_max_cars];
  uint8_t ball_position;
};

RS_HD void arena_restore_dynamic_proxy_order(const ArenaStatic &st, Arena &a,
                                             const ProxyOrderOp &op) {
  World w = arena_world(st, a);
  uint16_t keys[k_max_dyn_bodies];
  uint32_t num_keys = 0;
  for (uint32_t i = 0; i < a.phys.num_dyn_bodies; ++i) {
    uint16_t handle =
        static_cast<uint16_t>(a.phys.dyn_bodies[i].broadphase_handle);
    uint32_t k = num_keys++;
    while (k > 0 && keys[k - 1] > handle) {
      keys[k] = keys[k - 1];
      --k;
    }
    keys[k] = handle;
  }
  uint32_t next_car = 0;
  for (uint32_t k = 0; k < num_keys; ++k) {
    uint32_t body = k == op.ball_position
                        ? a.ball.rigid_body_idx
                        : a.cars[op.car_order[next_car++]].rigid_body_idx;
    w.dyn_proxy(w.body(body).broadphase_handle).pair_order = keys[k];
  }
  pair_cache_reorient(w);
}

RS_HD void arena_restore_car_order(uint8_t *order, uint32_t num_cars,
                                   const uint8_t *car_order) {
  for (uint32_t k = 0; k < num_cars; ++k) {
    order[k] = car_order[k];
  }
}

RS_HD void arena_seed_car_previous_extra_hit(Arena &a, uint32_t car_idx) {
  CarState &state = a.cars[car_idx].state;
  state.has_last_extra_hit_tick = true;
  state.last_extra_hit_tick = a.tick_count;
  state.cache.has_previous_extra_hit = true;
  state.cache.previous_extra_hit = a.tick_count;
}

RS_HD void arena_set_tile_states(Arena &a, const TileStates &tiles) {
  a.tiles = tiles;
  a.has_tiles = true;
  a.ball_only = false;
  arena_update_tile_flags(a);
}

RS_HD void arena_reset_pads(const ArenaStatic &st, Arena &a) {
  a.touched_pads = 0;
  for (uint32_t i = 0; i < st.pads.num_pads; ++i) {
    a.pads[i].has_gave_tick = false;
    a.pads[i].gave_tick = 0;
    a.pads[i].num_touching = 0;
  }
  for (PadCarSweep &sweep : a.pad_sweeps) {
    sweep = {};
  }
  for (int8_t &pad : a.won_pad_by_car) {
    pad = -1;
  }
}

RS_HD void arena_set_state(const ArenaStatic &st, Arena &a,
                           const BallState &ball, const CarState *cores,
                           const bool *on_ground) {
  World w = arena_world(st, a);
  for (uint32_t c = 0; c < a.num_cars; ++c) {
    CarState state = car_state_from_core(cores[c]);
    state.cache.is_on_ground = on_ground[c];
    Car &car = a.cars[c];
    car_set_state(car, w.dyn_body(car.rigid_body_idx), state);
    car.vehicle.reset_transient_contacts();
    car.sticky_gate_prev = false;
  }
  arena_set_ball_state(st, a, ball);
  if (st.has_pads) {
    arena_reset_pads(st, a);
  }
}

RS_HD void arena_reset_to_random_kickoff(const ArenaStatic &st, Arena &a,
                                         bool has_seed, uint64_t seed) {
  using namespace consts;
  const CarSpawnPos *kickoff_locs;
  int num_kickoff = car::spawn::kickoff_locations(st.mode, kickoff_locs);
  const CarSpawnPos *respawn_locs;
  int num_respawn = car::spawn::respawn_locations(st.mode, respawn_locs);
  uint64_t perm[5] = {0, 1, 2, 3, 4};
  Rng seeded{seed};
  Rng &rng = has_seed ? seeded : a.rng;
  rng.shuffle(perm, static_cast<uint64_t>(num_kickoff));
  uint32_t num_blue = 0;
  uint32_t num_orange = 0;
  for (uint32_t c = 0; c < a.num_cars; ++c) {
    if (a.cars[c].info.team == Team::Blue) {
      ++num_blue;
    } else {
      ++num_orange;
    }
  }
  uint32_t at_respawn[4] = {0, 0, 0, 0};
  uint32_t amount = num_blue > num_orange ? num_blue : num_orange;
  World w = arena_world(st, a);
  for (uint32_t i = 0; i < amount; ++i) {
    CarSpawnPos sp;
    if (i < static_cast<uint32_t>(num_kickoff)) {
      sp = kickoff_locs[perm[i]];
    } else {
      uint32_t ri = (i - static_cast<uint32_t>(num_kickoff)) %
                    static_cast<uint32_t>(num_respawn);
      sp = respawn_locs[ri];
      sp.y += 250.0f * static_cast<float>(at_respawn[ri]);
      at_respawn[ri] += 1;
    }
    CarState spawn = car_state_from_core(
        car_core_grounded({{sp.x, sp.y, car::spawn::rest_z},
                           Mat3A::identity(),
                           Vec3A::zero(),
                           Vec3A::zero()},
                          a.mutators.car_spawn_boost_amount));
    spawn.cache.is_on_ground = true;
    for (int t = 0; t < 2; ++t) {
      Team team = t == 0 ? Team::Blue : Team::Orange;
      bool is_blue = t == 0;
      uint32_t team_count = 0;
      int32_t car_idx = -1;
      for (uint32_t c = 0; c < a.num_cars; ++c) {
        if (a.cars[c].info.team == team) {
          ++team_count;
          if (team_count == i + 1) {
            car_idx = static_cast<int32_t>(a.cars[c].info.idx);
            break;
          }
        }
      }
      if (car_idx < 0) {
        continue;
      }
      float yaw;
      if (is_blue) {
        yaw = sp.yaw_ang;
      } else {
        spawn.phys.pos *= Vec3A{-1.0f, -1.0f, 1.0f};
        yaw = sp.yaw_ang + k_pi;
      }
      spawn.phys.rot_mat = mat3a_from_euler_zyx(yaw, 0.0f, 0.0f);
      Car &car = a.cars[car_idx];
      car_set_state(car, w.dyn_body(car.rigid_body_idx), spawn);
      car.vehicle.reset_transient_contacts();
      car.sticky_gate_prev = false;
    }
  }
  BallState ball_state = ball_state_default();
  if (st.mode == GameMode::Heatseeker) {
    bool next_rand = rng.gen_bool();
    float y_sign = static_cast<float>((next_rand ? 1 : 0) * 2 - 1);
    Vec3A scale{-y_sign, y_sign, 1.0f};
    ball_state.phys.pos = heatseeker::ball_start_pos() * scale;
    ball_state.phys.vel = heatseeker::ball_start_vel() * scale;
  } else if (st.mode == GameMode::Snowday) {
    ball_state.phys.vel.z = k_f32_epsilon;
  } else if (st.mode == GameMode::Dropshot) {
    TileStates fresh{};
    arena_set_tile_states(a, fresh);
  }
  arena_set_ball_state(st, a, ball_state);
  if (st.has_pads) {
    arena_reset_pads(st, a);
  }
}

RS_HD void world_update_body_properties(World &w, uint32_t body_idx,
                                        const RigidBodyUpdateInfo &props) {
  rigid_body_update_physical_properties(w.dyn_body(body_idx), props);
  if (props.invalidate_contacts) {
    dispatcher_clear(*w.a);
  }
  collision_update_aabbs(w);
}

RS_HD void make_ball_collision_shape(GameMode mode,
                                     const MutatorConfig &mutators,
                                     ArenaPhysics &phys, Shape &shape,
                                     Vec3A &inertia) {
  using namespace consts;
  if (mode == GameMode::Snowday) {
    float ang_step =
        k_tau / static_cast<float>(snowday::puck_circle_point_amount);
    float cur_ang = 0.0f;
    const Vec3A neg_z{1.0f, 1.0f, -1.0f};
    uint32_t n = 0;
    for (int i = 0; i < snowday::puck_circle_point_amount; ++i) {
      Vec3A point = Vec3A{cosf_glibc(cur_ang) * mutators.ball_radius,
                          sinf_glibc(cur_ang) * mutators.ball_radius,
                          snowday::puck_height / 2.0f} *
                    uu_to_bt;
      cur_ang += ang_step;
      phys.puck_hull_points[n++] = point;
      phys.puck_hull_points[n++] = point * neg_z;
    }
    phys.puck_hull_count = n;
    HullView view{phys.puck_hull_points, n};
    ConvexHullShape hull = ConvexHullShape::make(HullSource::Arena, 0, view);
    inertia = ConvexHullShape::calculate_local_inertia(view, hull.margin,
                                                       mutators.ball_mass);
    shape = Shape::make_hull(hull);
    return;
  }
  SphereShape sphere{mutators.ball_radius * uu_to_bt};
  inertia = sphere.calculate_local_inertia(mutators.ball_mass);
  shape = Shape::make_sphere(sphere.radius);
}

RS_HD Vec3A stock_box_half_extent_bt(int preset) {
  Vec3A unpadded = consts::car::hitbox_unpadded_size_uu(preset);
  float half_padding_bt =
      (consts::car::hitbox_padding_uu * 0.5f) / consts::bt_to_uu;
  Vec3A setup_half =
      (unpadded * consts::uu_to_bt) * 0.5f + Vec3A::splat(half_padding_bt);
  return (setup_half * consts::bt_to_uu) * consts::uu_to_bt;
}

RS_HD Shape make_car_shape(const CarBodyConfig &config, float car_mass,
                           Vec3A &inertia) {
  int preset = car_body_preset_index(config);
  BoxShape child = BoxShape::make(preset >= 0 ? stock_box_half_extent_bt(preset)
                                              : config.hitbox_size *
                                                    consts::uu_to_bt * 0.5f);
  inertia = child.calculate_local_inertia(car_mass);
  Affine3A offset{Mat3A::identity(),
                  config.hitbox_pos_offset * consts::uu_to_bt};
  return Shape::make_compound(CompoundShape::make(child, offset));
}

RS_HD void apply_suspension_strengths(Car &car, float inv_mass) {
  const CarBodyConfig &config = car.info.config;
  float strengths[4];
  car_suspension_strengths(
      inv_mass,
      config.front_wheels.connection_point_offset.x * consts::uu_to_bt,
      config.back_wheels.connection_point_offset.x * consts::uu_to_bt,
      strengths);
  for (int i = 0; i < k_num_wheels; ++i) {
    car.vehicle.wheels[i].suspension_force_scale = strengths[i];
  }
}

struct MutatorOp {
  MutatorConfig mutators;
  float ball_damping_factor;
  float car_damping_factor;
};

struct PadOp {
  float cooldown;
  uint32_t num_touching;
  uint8_t touching[k_max_cars];
};

struct KickoffOp {
  bool has_seed;
  uint64_t seed;
};

struct BodyStateOp {
  Mat3A inv_inertia_tensor_world;
  Mat3A interp_world_basis;
  float linear_sleeping_threshold;
  float angular_sleeping_threshold;
};

RS_HD void arena_set_body_state(Arena &a, uint32_t dyn_body,
                                const BodyStateOp &op) {
  RigidBody &rb = a.phys.dyn_bodies[dyn_body];
  rb.inv_inertia_tensor_world = op.inv_inertia_tensor_world;
  rb.interp_world_trans.matrix3 = op.interp_world_basis;
  rb.linear_sleeping_threshold = op.linear_sleeping_threshold;
  rb.angular_sleeping_threshold = op.angular_sleeping_threshold;
}

RS_HD ManifoldPoint manifold_point_reversed(const ManifoldPoint &p) {
  ManifoldPoint r = p;
  r.local_point_a = p.local_point_b;
  r.local_point_b = p.local_point_a;
  r.pos_world_on_a = p.pos_world_on_b;
  r.pos_world_on_b = p.pos_world_on_a;
  r.normal_world_on_b = -p.normal_world_on_b;
  return r;
}

struct ContactManifoldOp {
  PersistentManifold manifold;
  bool list_has_static_body;
};

RS_HD void arena_set_contact_manifold(const ArenaStatic &st, Arena &a,
                                      const ContactManifoldOp &seed) {
  World w = arena_world(st, a);
  if (seed.list_has_static_body && a.phys.num_manifolds == 0) {
    a.phys.supplied_manifold_order = true;
  }
  const PersistentManifold &op = seed.manifold;
  int index = dispatcher_lookup(a.phys, op.body0_idx, op.body1_idx);
  if (index < 0) {
    dispatcher_insert(w, op);
    return;
  }
  PersistentManifold &stored = a.phys.manifolds[index];
  bool reversed = stored.body0_idx != op.body0_idx;
  stored.contact_breaking_threshold = op.contact_breaking_threshold;
  stored.contact_processing_threshold = op.contact_processing_threshold;
  stored.num_points = op.num_points;
  for (int i = 0; i < op.num_points; ++i) {
    stored.points[i] =
        reversed ? manifold_point_reversed(op.points[i]) : op.points[i];
  }
}

enum class ArenaOpKind : uint8_t {
  SetCarCore,
  SetCarFull,
  SetBall,
  SetPad,
  SetTiles,
  SetMutators,
  Kickoff,
  SetControls,
  SleepBall,
  WakeBall,
  SetBodyState,
  SetContactManifold,
  ClearManifolds,
  ResetCarTransientContacts,
  RefreshCarStickyGate,
  RefreshCarContacts,
  RefreshCarContactState,
  RespawnCar,
  DemolishCar,
  SeedCarPreviousExtraHit,
  SeedCarWorldWheelNormals,
  RestoreDynamicProxyOrder,
  RestoreBallExtraHitOrder,
  RestoreCarUpdateOrder,
  RestoreRetainedPairOrder,
  RefreshCollisionBounds,
  RestoreBroadphaseBounds,
  PreserveCheckpointContactOrder
};

struct ArenaOp {
  ArenaOpKind kind;
  uint32_t index;
  union {
    CarState car;
    BallState ball;
    PadOp pad;
    TileStates tiles;
    MutatorOp mutators;
    KickoffOp kickoff;
    CarControls controls;
    BodyStateOp body_state;
    ContactManifoldOp contact_manifold;
    WorldWheelNormals wheel_normals;
    ProxyOrderOp proxy_order;
    uint8_t car_order[k_max_cars];
    uint8_t pair_source[k_max_pairs];
    Aabb dyn_bounds[k_max_dyn_bodies];
  };
};

RS_HD void arena_set_mutator_config(const ArenaStatic &st, Arena &a,
                                    const MutatorOp &op) {
  using namespace consts;
  const MutatorConfig &mutators = op.mutators;
  const MutatorConfig old = a.mutators;
  bool car_mass_changed = old.car_mass != mutators.car_mass;
  bool ball_properties_changed = old.ball_radius != mutators.ball_radius ||
                                 old.ball_mass != mutators.ball_mass ||
                                 old.ball_drag != mutators.ball_drag;
  bool geometry_changed = old.ball_radius != mutators.ball_radius ||
                          old.ball_mass != mutators.ball_mass ||
                          car_mass_changed;
  World w = arena_world(st, a);
  if (old.gravity != mutators.gravity) {
    a.phys.gravity = mutators.gravity * uu_to_bt;
  }
  if (car_mass_changed) {
    for (uint32_t c = 0; c < a.num_cars; ++c) {
      Car &car = a.cars[c];
      RigidBodyUpdateInfo props;
      props.shape = make_car_shape(car.info.config, mutators.car_mass,
                                   props.local_inertia);
      props.mass = mutators.car_mass;
      props.friction = car::base_coefs.friction;
      props.restitution = car::base_coefs.restitution;
      props.linear_damping = 0.0f;
      props.damping_factor = op.car_damping_factor;
      props.invalidate_contacts = geometry_changed;
      world_update_body_properties(w, car.rigid_body_idx, props);
      apply_suspension_strengths(car, 1.0f / mutators.car_mass);
      car.vel_impulse_cache = Vec3A::zero();
    }
  }
  if (ball_properties_changed) {
    RigidBodyUpdateInfo props;
    make_ball_collision_shape(st.mode, mutators, a.phys, props.shape,
                              props.local_inertia);
    props.mass = mutators.ball_mass;
    if (st.mode == GameMode::Snowday) {
      props.friction = snowday::puck_coefs.friction;
      props.restitution = snowday::puck_coefs.restitution;
    } else {
      props.friction = ball::coefs.friction;
      props.restitution = ball::coefs.restitution;
    }
    props.linear_damping = mutators.ball_drag;
    props.damping_factor = op.ball_damping_factor;
    props.invalidate_contacts = geometry_changed;
    world_update_body_properties(w, a.ball.rigid_body_idx, props);
    a.ball.state.activation_state = ActivationState::Active;
    a.ball.state.deactivation_time = 0.0f;
  }
  a.mutators = mutators;
}

RS_HD void arena_set_pad_state(const ArenaStatic &st, Arena &a, uint32_t idx,
                               const PadOp &op) {
  PadState &pad = a.pads[idx];
  if (op.num_touching > 0) {
    a.touched_pads |= pad_bit(idx);
  } else {
    a.touched_pads &= ~pad_bit(idx);
  }
  pad.num_touching = op.num_touching;
  for (uint32_t i = 0; i < op.num_touching; ++i) {
    pad.touching[i] = op.touching[i];
  }
  if (op.cooldown > 0.0f) {
    float max_cooldown =
        pad_max_cooldown(st.pads.configs[idx].is_big, a.mutators);
    float since = max_f32_c(max_cooldown - op.cooldown, 0.0f);
    int64_t ticks =
        sat_f32_to_i64(round_half_away_f32(since * consts::tick_rate));
    pad.has_gave_tick = true;
    pad.gave_tick = static_cast<int64_t>(a.tick_count) - ticks;
  } else {
    pad.has_gave_tick = false;
    pad.gave_tick = 0;
  }
}

RS_HD void arena_apply_op(const ArenaStatic &st, Arena &a, const ArenaOp &op) {
  switch (op.kind) {
  case ArenaOpKind::SetCarCore:
    arena_set_car_state(st, a, op.index, op.car);
    break;
  case ArenaOpKind::SetCarFull:
    arena_set_car_state_full(st, a, op.index, op.car);
    break;
  case ArenaOpKind::SetBall:
    arena_set_ball_state(st, a, op.ball);
    break;
  case ArenaOpKind::SetPad:
    arena_set_pad_state(st, a, op.index, op.pad);
    break;
  case ArenaOpKind::SetTiles:
    arena_set_tile_states(a, op.tiles);
    break;
  case ArenaOpKind::SetMutators:
    arena_set_mutator_config(st, a, op.mutators);
    break;
  case ArenaOpKind::Kickoff:
    arena_reset_to_random_kickoff(st, a, op.kickoff.has_seed, op.kickoff.seed);
    break;
  case ArenaOpKind::SetControls:
    a.cars[op.index].state.controls = op.controls;
    break;
  case ArenaOpKind::SleepBall:
    arena_sleep_ball(st, a);
    break;
  case ArenaOpKind::WakeBall:
    arena_wake_ball(st, a);
    break;
  case ArenaOpKind::SetBodyState:
    arena_set_body_state(a, op.index, op.body_state);
    break;
  case ArenaOpKind::SetContactManifold:
    arena_set_contact_manifold(st, a, op.contact_manifold);
    break;
  case ArenaOpKind::ClearManifolds:
    dispatcher_clear(a.phys);
    break;
  case ArenaOpKind::ResetCarTransientContacts:
    car_reset_transient_contacts(a.cars[op.index]);
    break;
  case ArenaOpKind::RefreshCarStickyGate:
    arena_refresh_car_sticky_gate(st, a, op.index);
    break;
  case ArenaOpKind::RefreshCarContacts:
    arena_refresh_car_contacts(st, a, op.index);
    break;
  case ArenaOpKind::RefreshCarContactState:
    arena_refresh_car_contact_state(st, a, op.index);
    break;
  case ArenaOpKind::RespawnCar:
    arena_respawn_car(st, a, op.index);
    break;
  case ArenaOpKind::DemolishCar:
    arena_demolish_car(a, op.index);
    break;
  case ArenaOpKind::SeedCarPreviousExtraHit:
    arena_seed_car_previous_extra_hit(a, op.index);
    break;
  case ArenaOpKind::SeedCarWorldWheelNormals:
    arena_seed_car_world_wheel_normals(a, op.index, op.wheel_normals);
    break;
  case ArenaOpKind::RestoreDynamicProxyOrder:
    arena_restore_dynamic_proxy_order(st, a, op.proxy_order);
    break;
  case ArenaOpKind::RestoreBallExtraHitOrder:
    arena_restore_car_order(a.ball_extra_hit_order, a.num_cars, op.car_order);
    break;
  case ArenaOpKind::RestoreCarUpdateOrder:
    arena_restore_car_order(a.car_update_order, a.num_cars, op.car_order);
    break;
  case ArenaOpKind::RestoreRetainedPairOrder:
    pair_cache_restore_order(a.phys, op.pair_source);
    break;
  case ArenaOpKind::RefreshCollisionBounds:
    arena_refresh_collision_bounds(st, a);
    break;
  case ArenaOpKind::RestoreBroadphaseBounds:
    arena_restore_broadphase_bounds(st, a, op.dyn_bounds);
    break;
  case ArenaOpKind::PreserveCheckpointContactOrder:
    a.phys.supplied_manifold_order = true;
    break;
  }
}

}
