#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>

namespace rocketsim_cuda {

class SplitSearch {
public:
  using Clock = std::chrono::steady_clock;

  SplitSearch(uint32_t arenas, uint32_t device_arenas)
      : arenas_(arenas),
        finest_stride_(std::max(1u, arenas / k_finest_stride_divisor)),
        kept_(device_arenas), placed_(device_arenas) {
    start_round();
  }

  SplitSearch(const SplitSearch &) = delete;
  SplitSearch &operator=(const SplitSearch &) = delete;

  ~SplitSearch() { release_turn(); }

  uint32_t advance(Clock::time_point now) {
    if (!previous_step_) {
      previous_step_ = now;
      return placed_;
    }
    double period_ms =
        std::chrono::duration<double, std::milli>(now - *previous_step_)
            .count();
    previous_step_ = now;
    bool wants_turn = phase_ != Phase::Resting || rest_ == 0;
    if (wants_turn && hold_turn()) {
      measure(period_ms);
      if (phase_ == Phase::Resting) {
        release_turn();
      }
    } else {
      wait();
    }
    return placed_;
  }

private:
  enum class Phase { Resting, Base, Trial };
  enum class Toward { Host, Device };

  static constexpr uint32_t k_window = 16;
  static constexpr uint32_t k_finest_stride_divisor = 256;
  static constexpr uint32_t k_confirmations = 2;
  static constexpr uint32_t k_spare_trials = 2;
  static constexpr uint32_t k_first_device_confirmations = 4;
  static constexpr double k_first_device_gain = 0.99;
  static constexpr uint32_t k_most_trials =
      std::max(k_confirmations + k_spare_trials, k_first_device_confirmations);
  static constexpr uint32_t k_first_rest = 4096;
  static constexpr uint32_t k_longest_rest = 65536;
  static constexpr uint32_t k_idle_holder_refusals = 64;

  static inline std::mutex turn_mutex_;
  static inline const SplitSearch *turn_holder_ = nullptr;
  static inline uint64_t turn_steps_ = 0;

  bool hold_turn() {
    std::lock_guard<std::mutex> lock(turn_mutex_);
    if (turn_holder_ != nullptr && turn_holder_ != this) {
      if (refused_at_ != turn_steps_) {
        refused_at_ = turn_steps_;
        refusals_ = 0;
      }
      if (++refusals_ < k_idle_holder_refusals) {
        return false;
      }
    }
    turn_holder_ = this;
    ++turn_steps_;
    refusals_ = 0;
    return true;
  }

  void release_turn() {
    std::lock_guard<std::mutex> lock(turn_mutex_);
    if (turn_holder_ == this) {
      turn_holder_ = nullptr;
    }
  }

  void start_round() {
    stride_ = std::max(1u, (arenas_ + 1) / 2);
    toward_ = Toward::Host;
    reverse_open_ = true;
  }

  void end_round() {
    rest_ = quiet_;
    quiet_ = std::min(2 * quiet_, k_longest_rest);
    start_round();
  }

  void turn_away() {
    if (reverse_open_) {
      toward_ = Toward::Device;
      reverse_open_ = false;
    } else {
      stride_ /= 2;
      toward_ = Toward::Host;
      reverse_open_ = true;
    }
  }

  bool choose_candidate() {
    while (stride_ >= finest_stride_) {
      uint32_t reach = toward_ == Toward::Host ? kept_ : arenas_ - kept_;
      if (reach != 0) {
        uint32_t moved = std::min(stride_, reach);
        candidate_ = toward_ == Toward::Host ? kept_ - moved : kept_ + moved;
        return true;
      }
      turn_away();
    }
    end_round();
    return false;
  }

  void place(uint32_t device_arenas) {
    if (device_arenas != placed_) {
      placed_ = device_arenas;
      settling_ = true;
    }
  }

  void wait() {
    settling_ = false;
    if (phase_ != Phase::Resting) {
      phase_ = Phase::Resting;
      rest_ = k_window;
      place(kept_);
    } else if (rest_ > 0) {
      --rest_;
    }
  }

  bool starts_device_use() const { return kept_ == 0; }

  uint32_t confirmations() const {
    double gain = starts_device_use() ? k_first_device_gain : 1.0;
    double bar = gain * fastest_base_;
    return static_cast<uint32_t>(
        std::count_if(trials_.begin(), trials_.begin() + trials_run_,
                      [bar](double trial_ms) { return trial_ms < bar; }));
  }

  uint32_t confirmations_needed() const {
    return starts_device_use() ? k_first_device_confirmations : k_confirmations;
  }

  uint32_t spare_trials() const {
    return starts_device_use() ? 0 : k_spare_trials;
  }

  void settle(bool keep) {
    if (keep) {
      kept_ = candidate_;
      reverse_open_ = false;
    } else {
      turn_away();
    }
    phase_ = Phase::Resting;
    place(kept_);
  }

  double window_lower_quartile() {
    auto quartile = window_.begin() + k_window / 4;
    std::nth_element(window_.begin(), quartile, window_.end());
    return *quartile;
  }

  void measure(double period_ms) {
    if (phase_ == Phase::Resting) {
      if (!choose_candidate()) {
        return;
      }
      phase_ = Phase::Base;
      filled_ = 0;
      trials_run_ = 0;
      fastest_base_ = std::numeric_limits<double>::infinity();
    }
    if (settling_) {
      settling_ = false;
      return;
    }
    window_[filled_++] = period_ms;
    if (filled_ < k_window) {
      return;
    }
    filled_ = 0;
    double period = window_lower_quartile();
    if (phase_ == Phase::Base) {
      fastest_base_ = std::min(fastest_base_, period);
      phase_ = Phase::Trial;
      place(candidate_);
    } else {
      trials_[trials_run_++] = period;
      uint32_t confirmed = confirmations();
      if (trials_run_ - confirmed > spare_trials()) {
        settle(false);
      } else if (confirmed >= confirmations_needed()) {
        settle(true);
      } else {
        phase_ = Phase::Base;
        place(kept_);
      }
    }
  }

  uint32_t arenas_;
  uint32_t finest_stride_;
  uint32_t kept_;
  uint32_t placed_;
  uint32_t candidate_ = 0;
  uint32_t stride_ = 0;
  Toward toward_ = Toward::Host;
  bool reverse_open_ = true;
  Phase phase_ = Phase::Resting;
  uint32_t rest_ = 0;
  uint32_t quiet_ = k_first_rest;
  std::optional<Clock::time_point> previous_step_;
  std::array<double, k_window> window_{};
  uint32_t filled_ = 0;
  std::array<double, k_most_trials> trials_{};
  uint32_t trials_run_ = 0;
  bool settling_ = false;
  uint64_t refused_at_ = 0;
  uint32_t refusals_ = 0;
  double fastest_base_ = 0.0;
};

}
