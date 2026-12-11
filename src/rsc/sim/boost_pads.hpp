#pragma once

#include <cstdint>

#include "rsc/math/bvh.hpp"
#include "rsc/sim/car.hpp"
#include "rsc/sim/consts.hpp"

namespace rsc {

inline constexpr int k_max_pads = 48;
static_assert(k_max_pads <= 64);

struct BoostPadConfig {
  Vec3A pos;
  bool is_big;
};

inline constexpr uint32_t k_pad_grid_cells = 32;

struct PadFootprintGrid {
  float min_x;
  float min_y;
  float cells_per_uu_x;
  float cells_per_uu_y;
  uint32_t rows[k_pad_grid_cells];

  RS_HDI static uint32_t cell(float pos, float min, float cells_per_uu) {
    float c = (pos - min) * cells_per_uu;
    float last = static_cast<float>(k_pad_grid_cells - 1);
    return static_cast<uint32_t>(c > 0.0f ? (c < last ? c : last) : 0.0f);
  }

  RS_HDI uint32_t columns(const Aabb &box) const {
    uint32_t first = cell(box.min.x, min_x, cells_per_uu_x);
    uint32_t last = cell(box.max.x, min_x, cells_per_uu_x);
    return (~0u << first) & (~0u >> (k_pad_grid_cells - 1 - last));
  }

  RS_HD void cover(const Aabb &box) {
    uint32_t bits = columns(box);
    uint32_t last = cell(box.max.y, min_y, cells_per_uu_y);
    for (uint32_t row = cell(box.min.y, min_y, cells_per_uu_y); row <= last;
         ++row) {
      rows[row] |= bits;
    }
  }

  RS_HD bool covers_any_cell_of(const Aabb &box) const {
    uint32_t bits = columns(box);
    uint32_t last = cell(box.max.y, min_y, cells_per_uu_y);
    for (uint32_t row = cell(box.min.y, min_y, cells_per_uu_y); row <= last;
         ++row) {
      if (rows[row] & bits) {
        return true;
      }
    }
    return false;
  }
};

struct PadLayoutView {
  uint32_t num_pads;
  const BoostPadConfig *configs;
  const Aabb *aabbs;
  BvhView bvh;
  float max_pad_z;
  PadFootprintGrid footprints;
};

struct PadState {
  bool has_gave_tick;
  int64_t gave_tick;
  uint32_t num_touching;
  uint8_t touching[k_max_cars];
};

struct PadCarSweep {
  Vec3A frame_bt;
  Vec3A last_end;
  bool has_frame;
};

RS_HDI uint64_t pad_bit(uint32_t pad_idx) { return uint64_t{1} << pad_idx; }

RS_HDI float pad_cyl_radius(bool big) {
  return big ? consts::boost_pads::cyl_rad_big
             : consts::boost_pads::cyl_rad_small;
}

RS_HDI float pad_box_radius(bool big) {
  return big ? consts::boost_pads::box_rad_big
             : consts::boost_pads::box_rad_small;
}

RS_HDI float pad_max_cooldown(bool big, const MutatorConfig &mut) {
  return big ? mut.boost_pad_cooldown_big : mut.boost_pad_cooldown_small;
}

RS_HDI float pad_boost_amount(bool big, const MutatorConfig &mut) {
  return big ? mut.boost_pad_amount_big : mut.boost_pad_amount_small;
}

RS_HD bool pad_overlaps_values(Vec3A pad_pos, float radius, Vec3A pos) {
  float dx = pad_pos.x - pos.x;
  float dy = pad_pos.y - pos.y;
  float dist_sq_2d = dx * dx + dy * dy;
  return dist_sq_2d < radius * radius &&
         abs_f32(pos.z - pad_pos.z) <= consts::boost_pads::cyl_height;
}

RS_HD bool pad_sweep_hits_cylinder(const BoostPadConfig &cfg, Vec3A from_bt,
                                   Vec3A to_bt) {
  using namespace consts;
  float center_offset = cfg.is_big ? boost_pads::sweep_center_offset_big
                                   : boost_pads::sweep_center_offset_small;
  Vec3A center{cfg.pos.x * uu_to_bt, cfg.pos.y * uu_to_bt,
               (cfg.pos.z - center_offset) * uu_to_bt};
  float radius_bt = pad_cyl_radius(cfg.is_big) * uu_to_bt;
  float half_z_bt = boost_pads::sweep_half_height_bt;
  float s0 = 0.0f;
  float s1 = 1.0f;
  float z0 = from_bt.z - center.z;
  float dz = to_bt.z - from_bt.z;
  if (abs_f32(dz) < 1e-7f) {
    if (abs_f32(z0) >= half_z_bt) {
      return false;
    }
  } else {
    float ta = div_f32(-half_z_bt - z0, dz);
    float tb = div_f32(half_z_bt - z0, dz);
    s0 = max_f32(s0, min_f32(ta, tb));
    s1 = min_f32(s1, max_f32(ta, tb));
  }
  float ax = from_bt.x - center.x;
  float ay = from_bt.y - center.y;
  float dx = to_bt.x - from_bt.x;
  float dy = to_bt.y - from_bt.y;
  float a = dx * dx + dy * dy;
  float b = ax * dx + ay * dy;
  float c = ax * ax + ay * ay - radius_bt * radius_bt;
  if (a < 1e-12f) {
    return false;
  }
  float disc = b * b - a * c;
  if (disc <= 0.0f) {
    return false;
  }
  float root = sqrt_f32(disc);
  float enter = max_f32(s0, div_f32(-b - root, a));
  return enter < min_f32(s1, div_f32(-b + root, a));
}

RS_HD bool pad_can_receive_boost(const Car &car, float max_boost) {
  if (car.state.is_demoed) {
    return false;
  }
  return car.state.boost < max_boost || is_nan_f32(car.state.boost) ||
         is_nan_f32(max_boost);
}

RS_HD bool hitbox_overlaps_pad_box(Vec3A pad_pos, float box_radius,
                                   Vec3A car_center, const Car &car) {
  const Mat3A &rot = car.state.phys.rot_mat;
  const CarBodyConfig &config = car.info.config;
  Vec3A center = car_center + rot * config.hitbox_pos_offset;
  Vec3A car_axes[3] = {rot.x_axis, rot.y_axis, rot.z_axis};
  Vec3A car_half = config.hitbox_size * 0.5f;
  Vec3A pad_half{box_radius, box_radius, consts::boost_pads::box_height};
  Vec3A delta = center - pad_pos;
  const Vec3A world_axes[3] = {
      {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
  for (int k = 0; k < 15; ++k) {
    Vec3A axis;
    if (k < 3) {
      axis = world_axes[k];
    } else if (k < 6) {
      axis = car_axes[k - 3];
    } else {
      int c = (k - 6) / 3;
      int wa = (k - 6) % 3;
      axis = car_axes[c].cross(world_axes[wa]);
    }
    if (axis.length_squared() <= k_f32_epsilon) {
      continue;
    }
    float pad_radius = pad_half.dot({abs_f32(world_axes[0].dot(axis)),
                                     abs_f32(world_axes[1].dot(axis)),
                                     abs_f32(world_axes[2].dot(axis))});
    float car_radius = car_half.dot({abs_f32(car_axes[0].dot(axis)),
                                     abs_f32(car_axes[1].dot(axis)),
                                     abs_f32(car_axes[2].dot(axis))});
    if (abs_f32(delta.dot(axis)) > pad_radius + car_radius) {
      return false;
    }
  }
  return true;
}

struct PadUpdateScratch {
  int32_t touching_pad_by_car[k_max_cars];
  int32_t winners[k_max_pads];
  Vec3A frame_uu[k_max_cars];
  Vec3A from_bt[k_max_cars];
};

RS_HD bool pad_contains(const PadState &p, uint32_t car_idx) {
  for (uint32_t i = 0; i < p.num_touching; ++i) {
    if (p.touching[i] == car_idx) {
      return true;
    }
  }
  return false;
}

RS_HD void pad_refresh_winner(PadState *pads, PadUpdateScratch &sc,
                              uint32_t pad_idx, const Car *cars,
                              uint32_t num_cars, float max_boost) {
  int32_t winner = -1;
  const PadState &p = pads[pad_idx];
  for (uint32_t i = 0; i < p.num_touching; ++i) {
    uint32_t idx = p.touching[i];
    if (idx < num_cars && pad_can_receive_boost(cars[idx], max_boost)) {
      winner = static_cast<int32_t>(idx);
      break;
    }
  }
  sc.winners[pad_idx] = winner;
}

struct PadMembershipProcessor {
  const PadLayoutView *layout;
  PadState *pads;
  PadUpdateScratch *sc;
  uint64_t *touched_pads;
  uint32_t car_idx;
  Vec3A from_bt;
  Vec3A to_bt;

  RS_HD void process_node(uint32_t pad_idx) {
    if (sc->touching_pad_by_car[car_idx] >= 0) {
      return;
    }
    if (pad_sweep_hits_cylinder(layout->configs[pad_idx], from_bt, to_bt)) {
      PadState &p = pads[pad_idx];
      if (!pad_contains(p, car_idx)) {
        p.touching[p.num_touching++] = static_cast<uint8_t>(car_idx);
      }
      *touched_pads |= pad_bit(pad_idx);
      sc->touching_pad_by_car[car_idx] = static_cast<int32_t>(pad_idx);
    }
  }
};

RS_HD void pad_begin_update(PadUpdateScratch &sc, uint32_t num_cars) {
  for (uint32_t i = 0; i < num_cars; ++i) {
    sc.touching_pad_by_car[i] = -1;
  }
}

RS_HD void pad_sample_cars(PadCarSweep *sweeps, PadUpdateScratch &sc,
                           const Car *cars, const CarTickStart *tick_start,
                           uint32_t num_cars) {
  using namespace consts;
  for (uint32_t c = 0; c < num_cars; ++c) {
    PadCarSweep &sweep = sweeps[c];
    Vec3A end_pos = cars[c].state.phys.pos;
    if (cars[c].state.is_demoed) {
      sweep.last_end = end_pos;
      sweep.has_frame = false;
      continue;
    }
    bool continued = sweep.has_frame && sweep.last_end == tick_start[c].pos;
    Vec3A start = quantize_position_uu(tick_start[c].pos);
    Vec3A delta = quantize_position_uu(end_pos) - start;
    Vec3A frame_uu = start + delta * 0.5f;
    Vec3A frame_bt = frame_uu * uu_to_bt;
    Vec3A from_bt = frame_bt - delta * uu_to_bt;
    if (continued && (frame_bt - sweep.frame_bt).length_squared() <=
                         boost_pads::max_sweep_travel_sq_bt) {
      from_bt = sweep.frame_bt;
    }
    sweep.frame_bt = frame_bt;
    sweep.last_end = end_pos;
    sweep.has_frame = true;
    sc.frame_uu[c] = frame_uu;
    sc.from_bt[c] = from_bt;
  }
}

RS_HD void pad_recheck_touching(const PadLayoutView &layout, PadState *pads,
                                PadUpdateScratch &sc, const Car *cars,
                                uint32_t num_cars, uint32_t pad_idx) {
  PadState &p = pads[pad_idx];
  if (p.num_touching == 0) {
    return;
  }
  const BoostPadConfig &cfg = layout.configs[pad_idx];
  float radius = pad_cyl_radius(cfg.is_big);
  float box_radius = pad_box_radius(cfg.is_big);
  uint32_t kept = 0;
  for (uint32_t i = 0; i < p.num_touching; ++i) {
    uint32_t idx = p.touching[i];
    bool keep = false;
    if (idx < num_cars) {
      const Car &car = cars[idx];
      if (!car.state.is_demoed && sc.touching_pad_by_car[idx] < 0) {
        Vec3A car_pos = sc.frame_uu[idx];
        if (pad_overlaps_values(cfg.pos, radius, car_pos) ||
            hitbox_overlaps_pad_box(cfg.pos, box_radius, car_pos, car)) {
          sc.touching_pad_by_car[idx] = static_cast<int32_t>(pad_idx);
          keep = true;
        }
      }
    }
    if (keep) {
      p.touching[kept++] = static_cast<uint8_t>(idx);
    }
  }
  p.num_touching = kept;
}

RS_HD void pad_prune_touched(const PadState *pads, uint64_t &touched_pads) {
  for (uint64_t m = touched_pads; m != 0; m &= m - 1) {
    uint32_t pad_idx = lowest_set_bit(m);
    if (pads[pad_idx].num_touching == 0) {
      touched_pads &= ~pad_bit(pad_idx);
    }
  }
}

RS_HD void pad_enter_touching(const PadLayoutView &layout, PadState *pads,
                              const PadCarSweep *sweeps, PadUpdateScratch &sc,
                              const Car *cars, uint32_t num_cars,
                              uint64_t &touched_pads) {
  for (uint32_t car_idx = 0; car_idx < num_cars; ++car_idx) {
    const Car &car = cars[car_idx];
    if (car.state.is_demoed || car.state.phys.pos.z > layout.max_pad_z) {
      continue;
    }
    if (sc.touching_pad_by_car[car_idx] >= 0) {
      continue;
    }
    Vec3A from_bt = sc.from_bt[car_idx];
    Vec3A from_uu = from_bt * consts::bt_to_uu;
    Vec3A frame_uu = sc.frame_uu[car_idx];
    Aabb car_aabb{from_uu.min(frame_uu), from_uu.max(frame_uu)};
    if (!layout.footprints.covers_any_cell_of(car_aabb)) {
      continue;
    }
    PadMembershipProcessor proc{&layout,
                                pads,
                                &sc,
                                &touched_pads,
                                car_idx,
                                from_bt,
                                sweeps[car_idx].frame_bt};
    layout.bvh.report_aabb_overlapping_node(proc, car_aabb);
  }
}

RS_HD bool pad_any_touching(const PadUpdateScratch &sc, uint32_t num_cars) {
  for (uint32_t i = 0; i < num_cars; ++i) {
    if (sc.touching_pad_by_car[i] >= 0) {
      return true;
    }
  }
  return false;
}

RS_HDI bool pad_update_membership(const PadLayoutView &layout, PadState *pads,
                                  PadCarSweep *sweeps, PadUpdateScratch &sc,
                                  const Car *cars,
                                  const CarTickStart *tick_start,
                                  uint32_t num_cars, float max_boost,
                                  uint64_t &touched_pads) {
  pad_begin_update(sc, num_cars);
  pad_sample_cars(sweeps, sc, cars, tick_start, num_cars);
  for (uint64_t m = touched_pads; m != 0; m &= m - 1) {
    pad_recheck_touching(layout, pads, sc, cars, num_cars, lowest_set_bit(m));
  }
  pad_prune_touched(pads, touched_pads);
  pad_enter_touching(layout, pads, sweeps, sc, cars, num_cars, touched_pads);
  for (uint64_t m = touched_pads; m != 0; m &= m - 1) {
    pad_refresh_winner(pads, sc, lowest_set_bit(m), cars, num_cars, max_boost);
  }
  return pad_any_touching(sc, num_cars);
}

RS_HD void pad_record_won_pads(const PadUpdateScratch &sc,
                               int8_t *won_pad_by_car, uint32_t num_cars) {
  for (uint32_t c = 0; c < num_cars; ++c) {
    int32_t pad_idx = sc.touching_pad_by_car[c];
    bool won = pad_idx >= 0 && sc.winners[pad_idx] == static_cast<int32_t>(c);
    won_pad_by_car[c] = static_cast<int8_t>(won ? pad_idx : -1);
  }
}

RS_HD bool pad_cooldown_expired(const PadState &p, bool big,
                                const MutatorConfig &mut, uint64_t tick_count) {
  float elapsed =
      static_cast<float>(static_cast<int64_t>(tick_count) - p.gave_tick) *
      consts::tick_time;
  return elapsed > pad_max_cooldown(big, mut) + 0.5f * consts::tick_time;
}

RS_HD void pad_give_boost(PadState &p, bool big, CarState &car_state,
                          const MutatorConfig &mut, uint64_t tick_count) {
  float pad_amount = pad_boost_amount(big, mut) / 100.0f;
  car_state.set_car_boost_amount(
      min_f32(car_state.car_boost_amount() + pad_amount,
              mut.car_max_boost_amount / 100.0f));
  if (car_state.boost > mut.car_max_boost_amount) {
    car_state.boost = mut.car_max_boost_amount;
  }
  p.has_gave_tick = true;
  p.gave_tick = static_cast<int64_t>(tick_count);
}

RS_HD bool pad_give_due_boost(const PadLayoutView &layout, PadState *pads,
                              int32_t pad_idx, Car &car,
                              const MutatorConfig &mut, uint64_t tick_count) {
  if (pad_idx < 0 || !pad_can_receive_boost(car, mut.car_max_boost_amount)) {
    return false;
  }
  PadState &p = pads[pad_idx];
  const BoostPadConfig &cfg = layout.configs[pad_idx];
  if (!p.has_gave_tick ||
      !pad_cooldown_expired(p, cfg.is_big, mut, tick_count)) {
    return false;
  }
  Vec3A pos = quantize_position_uu(car.state.phys.pos);
  if (!pad_overlaps_values(cfg.pos, pad_cyl_radius(cfg.is_big), pos) &&
      !hitbox_overlaps_pad_box(cfg.pos, pad_box_radius(cfg.is_big), pos, car)) {
    return false;
  }
  pad_give_boost(p, cfg.is_big, car.state, mut, tick_count);
  return true;
}

RS_HD int32_t pad_maybe_give_car_boost(const PadLayoutView &layout,
                                       PadState *pads, PadUpdateScratch &sc,
                                       CarState &car_state,
                                       const MutatorConfig &mut,
                                       uint64_t tick_count, uint32_t car_idx) {
  if (car_state.is_demoed) {
    return -1;
  }
  if (car_state.boost >= mut.car_max_boost_amount) {
    return -1;
  }
  int32_t pad_idx = sc.touching_pad_by_car[car_idx];
  if (pad_idx < 0) {
    return -1;
  }
  if (sc.winners[pad_idx] != static_cast<int32_t>(car_idx)) {
    return -1;
  }
  PadState &p = pads[pad_idx];
  bool big = layout.configs[pad_idx].is_big;
  if (p.has_gave_tick && !pad_cooldown_expired(p, big, mut, tick_count)) {
    return -1;
  }
  pad_give_boost(p, big, car_state, mut, tick_count);
  return pad_idx;
}

RS_HD float pad_cooldown(const PadState &p, bool big, const MutatorConfig &mut,
                         uint64_t tick_count) {
  if (!p.has_gave_tick) {
    return 0.0f;
  }
  float max_cooldown = pad_max_cooldown(big, mut);
  float time_since =
      static_cast<float>(static_cast<int64_t>(tick_count) - p.gave_tick) *
      consts::tick_time;
  return max_f32_c(max_cooldown - time_since, 0.0f);
}

}
