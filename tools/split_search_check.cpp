#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <random>
#include <vector>

#include "rocketsim_cuda/split_search.hpp"

namespace {

using rocketsim_cuda::SplitSearch;

constexpr uint64_t k_seeds = 16;
constexpr uint64_t k_steps_per_iteration = 50;
constexpr double k_learning_pause_ms = 400.0;
constexpr double k_long_learning_pause_ms = 3000.0;

struct Caller {
  explicit Caller(uint64_t seed, double learning_pause_ms = k_learning_pause_ms)
      : rng(seed), learning_pause_ms(learning_pause_ms) {}

  double unit() { return static_cast<double>(rng() >> 11) * 0x1.0p-53; }

  double jitter() {
    double step_noise = unit() + unit() + unit() + unit() - 2.0;
    drift = 0.95 * drift + 0.008 * (unit() - 0.5);
    return 1.0 + 0.03 * step_noise + drift;
  }

  void pass(double period_ms) {
    ++steps;
    double ms = period_ms * jitter();
    if (steps % k_steps_per_iteration == 0) {
      ms += learning_pause_ms;
    }
    now += std::chrono::duration_cast<SplitSearch::Clock::duration>(
        std::chrono::duration<double, std::milli>(ms));
  }

  std::mt19937_64 rng;
  double learning_pause_ms;
  double drift = 0.0;
  uint64_t steps = 0;
  SplitSearch::Clock::time_point now{};
};

struct Batch {
  Batch(uint32_t arenas, uint32_t device_arenas)
      : arenas(arenas), device(device_arenas), search(arenas, device_arenas) {}

  void step(const Caller &caller) { device = search.advance(caller.now); }

  double device_share() const { return static_cast<double>(device) / arenas; }

  uint32_t arenas;
  uint32_t device;
  SplitSearch search;
};

struct Settled {
  void add(uint32_t device) { counts.push_back(device); }

  uint32_t median() {
    auto middle =
        counts.begin() + static_cast<std::ptrdiff_t>(counts.size() / 2);
    std::nth_element(counts.begin(), middle, counts.end());
    return *middle;
  }

  double share_on_device() const {
    auto on_device = std::count_if(counts.begin(), counts.end(),
                                   [](uint32_t device) { return device != 0; });
    return static_cast<double>(on_device) / static_cast<double>(counts.size());
  }

  std::vector<uint32_t> counts;
};

bool gpu_bound_caller_moves_to_the_cpu(uint64_t seed) {
  constexpr uint32_t arenas = 5647;
  constexpr int steps = 20000;
  constexpr int settled_after = 2000;
  constexpr double most_probing = 0.1;
  Caller caller(seed);
  Batch batch(arenas, arenas / 2);
  Settled settled;
  for (int step = 0; step < steps; ++step) {
    double device_launch_ms = batch.device != 0 ? 0.13 : 0.0;
    caller.pass(12.0 + device_launch_ms + 1.3 * batch.device_share());
    batch.step(caller);
    if (step >= settled_after) {
      settled.add(batch.device);
    }
  }
  return settled.median() == 0 && settled.share_on_device() <= most_probing;
}

bool one_slow_trial_window_is_tolerated(uint64_t seed) {
  constexpr uint32_t arenas = 4096;
  constexpr int first_trial_begins = 17;
  constexpr int first_trial_ends = 33;
  constexpr int third_trial_ends = 101;
  constexpr int steps = third_trial_ends + 8;
  constexpr double burst = 1.5;
  Caller caller(seed);
  Batch batch(arenas, arenas / 2);
  for (int step = 0; step < steps; ++step) {
    bool in_first_trial =
        step >= first_trial_begins && step <= first_trial_ends;
    caller.pass((12.0 + 3.0 * batch.device_share()) *
                (in_first_trial ? burst : 1.0));
    batch.step(caller);
  }
  return batch.device == 0;
}

bool physics_bound_caller_finds_the_even_split(uint64_t seed) {
  constexpr uint32_t arenas = 4096;
  constexpr uint32_t fastest = arenas * 3 / 5;
  constexpr int steps = 12000;
  constexpr int settled_after = 3000;
  Caller caller(seed);
  Batch batch(arenas, arenas / 2);
  Settled settled;
  for (int step = 0; step < steps; ++step) {
    double share = batch.device_share();
    caller.pass(0.2 + std::max(3.0 * (1.0 - share), 2.0 * share));
    batch.step(caller);
    if (step >= settled_after) {
      settled.add(batch.device);
    }
  }
  uint32_t kept = settled.median();
  uint32_t off = kept > fastest ? kept - fastest : fastest - kept;
  return off <= arenas / 32;
}

bool batches_search_one_at_a_time(uint64_t seed) {
  constexpr uint32_t arenas = 4096;
  constexpr int steps = 12000;
  constexpr int settled_after = 3000;
  Caller caller(seed);
  Batch slower_on_device(arenas, arenas / 2);
  Batch faster_on_device(arenas, arenas / 2);
  Settled slower;
  Settled faster;
  for (int step = 0; step < steps; ++step) {
    caller.pass(6.0 + 2.0 * slower_on_device.device_share() +
                2.0 * (1.0 - faster_on_device.device_share()));
    slower_on_device.step(caller);
    faster_on_device.step(caller);
    if (step >= settled_after) {
      slower.add(slower_on_device.device);
      faster.add(faster_on_device.device);
    }
  }
  return slower.median() <= arenas / 8 &&
         faster.median() >= arenas - arenas / 8;
}

bool long_pauses_leave_the_turn_alone(uint64_t seed) {
  constexpr uint32_t arenas = 4096;
  constexpr int steps = 400;
  constexpr int both_settled_after = 200;
  Caller caller(seed, k_long_learning_pause_ms);
  Batch first(arenas, arenas / 2);
  Batch second(arenas, arenas / 2);
  Settled first_settled;
  Settled second_settled;
  for (int step = 0; step < steps; ++step) {
    caller.pass(6.0 + 2.0 * first.device_share() + 2.0 * second.device_share());
    first.step(caller);
    second.step(caller);
    if (step >= both_settled_after) {
      first_settled.add(first.device);
      second_settled.add(second.device);
    }
  }
  return first_settled.median() == 0 && second_settled.median() == 0;
}

bool idle_batch_loses_its_turn(uint64_t seed) {
  constexpr uint32_t arenas = 1024;
  constexpr uint32_t start = arenas / 2;
  constexpr int most_steps = 1000;
  constexpr int steps = 6000;
  constexpr int settled_after = 3000;
  Caller caller(seed);
  Batch idle(arenas, start);
  Batch active(arenas, start);
  const auto pass = [&] {
    caller.pass(5.0 + 1.5 * idle.device_share() + 1.5 * active.device_share());
  };
  for (int step = 0; step < most_steps && idle.device == start; ++step) {
    pass();
    idle.step(caller);
  }
  bool idle_began_a_trial = idle.device != start;
  for (int step = 0; step < most_steps && active.device == start; ++step) {
    pass();
    active.step(caller);
  }
  bool active_took_over = active.device != start;
  pass();
  idle.step(caller);
  bool idle_gave_up_its_trial = idle.device == start;
  Settled idle_settled;
  Settled active_settled;
  for (int step = 0; step < steps; ++step) {
    pass();
    idle.step(caller);
    active.step(caller);
    if (step >= settled_after) {
      idle_settled.add(idle.device);
      active_settled.add(active.device);
    }
  }
  return idle_began_a_trial && active_took_over && idle_gave_up_its_trial &&
         idle_settled.median() == 0 && active_settled.median() == 0;
}

bool destroyed_batch_frees_its_turn(uint64_t seed) {
  constexpr uint32_t arenas = 1024;
  constexpr uint32_t start = arenas / 2;
  constexpr int most_steps = 40;
  Caller caller(seed);
  std::optional<Batch> first(std::in_place, arenas, start);
  for (int step = 0; step < most_steps && first->device == start; ++step) {
    caller.pass(5.0);
    first->step(caller);
  }
  bool first_began_a_trial = first->device != start;
  first.reset();
  Batch second(arenas, start);
  for (int step = 0; step < most_steps && second.device == start; ++step) {
    caller.pass(5.0);
    second.step(caller);
  }
  return first_began_a_trial && second.device != start;
}

bool smallest_batch_stays_in_range(uint64_t seed) {
  constexpr uint32_t arenas = 2;
  constexpr int steps = 2000;
  constexpr int settled_after = 1000;
  Caller caller(seed);
  Batch batch(arenas, 1);
  Settled settled;
  bool in_range = true;
  for (int step = 0; step < steps; ++step) {
    caller.pass(1.0 + 0.5 * batch.device_share());
    batch.step(caller);
    in_range &= batch.device <= arenas;
    if (step >= settled_after) {
      settled.add(batch.device);
    }
  }
  return in_range && settled.median() == 0;
}

template <typename Case> bool check(const char *name, Case run) {
  uint64_t passed = 0;
  for (uint64_t seed = 1; seed <= k_seeds; ++seed) {
    passed += run(seed) ? 1 : 0;
  }
  bool pass = passed == k_seeds;
  std::printf("%-44s %-4s seeds=%llu passed=%llu\n", name,
              pass ? "PASS" : "FAIL", static_cast<unsigned long long>(k_seeds),
              static_cast<unsigned long long>(passed));
  return pass;
}

}

int main() {
  bool pass = true;
  pass &= check("gpu_bound_caller_moves_to_the_cpu",
                gpu_bound_caller_moves_to_the_cpu);
  pass &= check("one_slow_trial_window_is_tolerated",
                one_slow_trial_window_is_tolerated);
  pass &= check("physics_bound_caller_finds_the_even_split",
                physics_bound_caller_finds_the_even_split);
  pass &= check("batches_search_one_at_a_time", batches_search_one_at_a_time);
  pass &= check("long_pauses_leave_the_turn_alone",
                long_pauses_leave_the_turn_alone);
  pass &= check("idle_batch_loses_its_turn", idle_batch_loses_its_turn);
  pass &=
      check("destroyed_batch_frees_its_turn", destroyed_batch_frees_its_turn);
  pass &= check("smallest_batch_stays_in_range", smallest_batch_stays_in_range);
  std::printf("SPLIT SEARCH %s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
