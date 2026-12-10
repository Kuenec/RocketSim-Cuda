#include "rocketsim_cuda/rocketsim_cuda.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <variant>

#include "rocketsim_cuda/convert.hpp"
#include "rocketsim_cuda/cuda_batch.hpp"
#include "rsc/host/builder.hpp"

#ifdef RSC_CPU_STEP
#include "rocketsim_cuda/cpu_step.hpp"
#endif

namespace rocketsim_cuda {

using namespace convert;

namespace {

constexpr uint64_t k_snapshot_magic = 0x5253435633415245ULL;

void require(bool condition, const char *message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

constexpr double k_max_broadphase_cells = 1 << 20;

void validate_arena_setup(const rsc::ArenaSetup &setup,
                          const rsc::MutatorConfig &mutators) {
  require(setup.min_pos.is_finite() && setup.max_pos.is_finite(),
          "arena bounds must be finite");
  require(setup.min_pos.x < setup.max_pos.x &&
              setup.min_pos.y < setup.max_pos.y &&
              setup.min_pos.z < setup.max_pos.z,
          "arena min_pos must be below max_pos on every axis");
  float cell_size_uu = rsc::grid_cell_size_uu(setup);
  require(std::isfinite(cell_size_uu) && cell_size_uu > 0.0f,
          "arena broadphase cell size must be finite and positive");
  rsc::Vec3A range = setup.max_pos - setup.min_pos;
  double total_cells = 1.0;
  for (int axis = 0; axis < 3; ++axis) {
    float cells = std::ceil(range[axis] / cell_size_uu);
    require(std::isfinite(cells), "arena broadphase cell count is not finite");
    total_cells *= static_cast<double>(std::max(cells, 1.0f));
  }
  require(total_cells <= k_max_broadphase_cells,
          "arena broadphase would allocate more than 2^20 cells");
  require(mutators.gravity.is_finite(), "arena gravity must be finite");
  require(std::isfinite(mutators.car_mass) && mutators.car_mass > 0.0f,
          "car mass must be finite and positive");
  require(std::isfinite(mutators.ball_mass) && mutators.ball_mass > 0.0f,
          "ball mass must be finite and positive");
  require(std::isfinite(mutators.ball_radius) && mutators.ball_radius > 0.0f,
          "ball radius must be finite and positive");
  bool uses_boost_pads = setup.mode != rsc::GameMode::TheVoid &&
                         setup.mode != rsc::GameMode::Dropshot;
  if (uses_boost_pads && setup.has_custom_pads) {
    require(!setup.custom_pads.empty(),
            "a custom boost pad layout must not be empty");
    require(std::all_of(setup.custom_pads.begin(), setup.custom_pads.end(),
                        [](const rsc::BoostPadConfig &pad) {
                          return pad.pos.is_finite();
                        }),
            "custom boost pad positions must be finite");
  }
}

uint32_t device_arena_count(Backend backend, uint32_t num_arenas,
                            uint32_t hybrid_cpu_arenas) {
  switch (backend) {
  case Backend::Cpu:
    return 0;
  case Backend::Cuda:
    return num_arenas;
  case Backend::Hybrid:
    return num_arenas -
           (hybrid_cpu_arenas != 0 ? hybrid_cpu_arenas : num_arenas / 2);
  }
  throw std::invalid_argument("unknown backend");
}

StateBuffers offset_rows(const StateBuffers &b, uint32_t rows, uint32_t cars,
                         uint32_t pads) {
  size_t car_rows = static_cast<size_t>(rows) * cars;
  size_t pad_rows = static_cast<size_t>(rows) * pads;
  StateBuffers out;
  out.infos = b.infos ? b.infos + rows : nullptr;
  out.balls = b.balls ? b.balls + rows : nullptr;
  out.cars = b.cars ? b.cars + car_rows : nullptr;
  out.pads = b.pads ? b.pads + pad_rows : nullptr;
  out.tiles = b.tiles ? b.tiles + rows : nullptr;
  out.event_counts = b.event_counts ? b.event_counts + rows : nullptr;
  return out;
}

#ifdef RSC_HAS_CUDA
template <typename T>
T *host_rows(rsc::PinnedRows<T> &rows, const T *device, size_t count) {
  if (device == nullptr || count == 0) {
    return nullptr;
  }
  return rows.reserve(count);
}

template <typename T>
void send_rows(rsc::CudaBatch &cuda, T *device, const T *rows, size_t count) {
  if (rows) {
    cuda.transfer(device, rows, sizeof(T) * count);
  }
}

struct StateRows {
  rsc::PinnedRows<ArenaInfo> infos;
  rsc::PinnedRows<BallState> balls;
  rsc::PinnedRows<CarState> cars;
  rsc::PinnedRows<PadStateView> pads;
  rsc::PinnedRows<TileStates> tiles;
  rsc::PinnedRows<EventCounts> counts;

  StateBuffers reserve(const StateBuffers &device, size_t arenas,
                       uint32_t num_cars, uint32_t num_pads) {
    StateBuffers rows;
    rows.infos = host_rows(infos, device.infos, arenas);
    rows.balls = host_rows(balls, device.balls, arenas);
    rows.cars = host_rows(cars, device.cars, arenas * num_cars);
    rows.pads = host_rows(pads, device.pads, arenas * num_pads);
    rows.tiles = host_rows(tiles, device.tiles, arenas);
    rows.event_counts = host_rows(counts, device.event_counts, arenas);
    return rows;
  }
};

void send_state_rows(rsc::CudaBatch &cuda, const StateBuffers &device,
                     const StateBuffers &rows, size_t arenas, uint32_t num_cars,
                     uint32_t num_pads) {
  send_rows(cuda, device.infos, rows.infos, arenas);
  send_rows(cuda, device.balls, rows.balls, arenas);
  send_rows(cuda, device.cars, rows.cars, arenas * num_cars);
  send_rows(cuda, device.pads, rows.pads, arenas * num_pads);
  send_rows(cuda, device.tiles, rows.tiles, arenas);
  send_rows(cuda, device.event_counts, rows.event_counts, arenas);
}

struct StepExport {
  rsc::CudaBatch *cuda;
  StateBuffers device;
  StateBuffers rows;
  size_t arenas;
  uint32_t num_cars;
  uint32_t num_pads;

  void send() const {
    cuda->bind_thread();
    send_state_rows(*cuda, device, rows, arenas, num_cars, num_pads);
  }
};

struct HostStaging {
  StateRows state;
  rsc::PinnedRows<CarControls> controls;
  rsc::PinnedRows<uint8_t> mask;
  rsc::PinnedRows<uint64_t> seeds;
  rsc::PinnedRows<CarReset> resets;
};
#endif

}

MutatorConfig default_mutators(GameMode mode) {
  return to_public(rsc::default_mutators(to_internal(mode)));
}

CarBodyConfig car_body_config(CarBody body) {
  return to_public(rsc::car_body_preset(static_cast<int>(body)));
}

CarCore car_core_default() {
  rsc::CarState d = rsc::car_state_default();
  CarState s = to_public(d);
  CarCore c{};
  c.phys = s.phys;
  c.controls = s.controls;
  c.flip_rel_torque = s.flip_rel_torque;
  c.boost = s.boost;
  return c;
}

BallState ball_state_default() { return to_public(rsc::ball_state_default()); }

struct MeshSet::Impl {
  rsc::MeshLibrary library;
};

MeshSet::MeshSet(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

MeshSet::~MeshSet() = default;

std::shared_ptr<const MeshSet>
MeshSet::load_directory(const std::string &collision_meshes_folder) {
  auto impl = std::make_unique<Impl>(
      Impl{rsc::MeshLibrary::load_directory(collision_meshes_folder)});
  return std::shared_ptr<const MeshSet>(new MeshSet(std::move(impl)));
}

bool MeshSet::has_game_mode(GameMode mode) const {
  if (mode == GameMode::TheVoid) {
    return true;
  }
  return impl_->library.has_mode(to_internal(mode));
}

struct StepJob {
  uint32_t ticks;
  uint32_t delay_ticks;
  const rsc::CarControls *delayed;
  uint32_t num_cars;
#ifdef RSC_HAS_CUDA
  const StepExport *exported = nullptr;
#endif
};

struct ExportJob {
  StateBuffers out;
  uint32_t first;
  uint32_t count;
};

using CpuJob = std::variant<StepJob, ExportJob>;

constexpr uint32_t k_parallel_export_rows = 256;
#ifdef RSC_HAS_CUDA
constexpr uint32_t k_balance_window = 16;
constexpr uint32_t k_balance_band_divisor = 256;
constexpr double k_balance_collect_share = 0.9;
#endif

class CpuPool {
public:
  CpuPool(const rsc::ArenaStatic &view, std::deque<rsc::Arena> &arenas,
          uint32_t threads, uint32_t max_arenas)
      : view_(view), arenas_(arenas) {
    uint32_t count = std::max(1u, std::min(threads, max_arenas));
    for (uint32_t w = 0; w < count; ++w) {
      scratch_.push_back(std::make_unique<rsc::StepScratch>());
    }
    for (uint32_t w = 1; w < count; ++w) {
      workers_.emplace_back([this, w] { run_worker(w); });
    }
  }

  CpuPool(const CpuPool &) = delete;
  CpuPool &operator=(const CpuPool &) = delete;

  ~CpuPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    start_.notify_all();
    for (std::thread &t : workers_) {
      t.join();
    }
  }

  void run(const CpuJob &job) {
    launch(job);
    wait();
  }

  void launch(const CpuJob &job) {
    if (running_) {
      throw std::logic_error("a CPU job is already running");
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      job_ = job;
      next_.store(0, std::memory_order_relaxed);
      pending_ = static_cast<uint32_t>(workers_.size());
      collecting_ = false;
      sent_ = false;
      started_ = std::chrono::steady_clock::now();
      finished_ = started_;
      ++generation_;
    }
    running_ = true;
    start_.notify_all();
  }

  double wait() {
    if (!running_) {
      return 0.0;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      collecting_ = true;
    }
    run_share(0, job_);
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [this] { return pending_ == 0; });
    running_ = false;
    if (failure_) {
      std::rethrow_exception(std::exchange(failure_, nullptr));
    }
    if (!sent_) {
      std::visit(Sender{}, job_);
    }
    return std::chrono::duration<double, std::milli>(finished_ - started_)
        .count();
  }

private:
  struct ShareRunner {
    CpuPool &pool;
    uint32_t worker;

    size_t operator()(const StepJob &job) const {
      size_t done = 0;
      for (size_t i = pool.claim(); i < pool.arenas_.size(); i = pool.claim()) {
        rsc::Arena &a = pool.arenas_[i];
        a.counters = rsc::ArenaEventCounters{};
        if (job.delayed == nullptr) {
          pool.step(a, *pool.scratch_[worker], job.ticks);
        } else {
          pool.step(a, *pool.scratch_[worker], job.delay_ticks);
          for (uint32_t c = 0; c < job.num_cars; ++c) {
            a.cars[c].state.controls = job.delayed[i * job.num_cars + c];
          }
          pool.step(a, *pool.scratch_[worker], job.ticks - job.delay_ticks);
        }
#ifdef RSC_HAS_CUDA
        if (job.exported) {
          convert::export_arena(pool.view_, a, static_cast<uint32_t>(i),
                                job.exported->rows);
        }
#endif
        ++done;
      }
      return done;
    }

    size_t operator()(const ExportJob &job) const {
      size_t done = 0;
      for (size_t i = pool.claim(); i < job.count; i = pool.claim()) {
        convert::export_arena(pool.view_, pool.arenas_[job.first + i],
                              static_cast<uint32_t>(i), job.out);
        ++done;
      }
      return done;
    }
  };

  struct Sender {
#ifdef RSC_HAS_CUDA
    void operator()(const StepJob &job) const {
      if (job.exported) {
        job.exported->send();
      }
    }
#else
    void operator()(const StepJob &) const {}
#endif

    void operator()(const ExportJob &) const {}
  };

  void step(rsc::Arena &a, rsc::StepScratch &scratch, uint32_t ticks) const {
#ifdef RSC_CPU_STEP_AVX2
    if (avx2_step_) {
      step_arena_avx2(view_, a, scratch, ticks);
      return;
    }
#endif
#ifdef RSC_CPU_STEP
    step_arena(view_, a, scratch, ticks);
#else
    rsc::arena_step_ticks(view_, a, scratch, ticks);
#endif
  }

  size_t claim() { return next_.fetch_add(1, std::memory_order_relaxed); }

  void run_share(uint32_t worker, const CpuJob &job) {
    if (std::visit(ShareRunner{*this, worker}, job) == 0) {
      return;
    }
    auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(mutex_);
    finished_ = std::max(finished_, now);
  }

  void run_worker(uint32_t worker) {
    uint64_t seen = 0;
    for (;;) {
      CpuJob job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        start_.wait(lock, [&] { return stop_ || generation_ != seen; });
        if (stop_) {
          return;
        }
        seen = generation_;
        job = job_;
      }
      run_share(worker, job);
      {
        std::unique_lock<std::mutex> lock(mutex_);
        if (pending_ == 1 && !collecting_) {
          sent_ = true;
          lock.unlock();
          std::exception_ptr failure;
          try {
            std::visit(Sender{}, job);
          } catch (...) {
            failure = std::current_exception();
          }
          lock.lock();
          failure_ = failure;
        }
        --pending_;
      }
      done_.notify_one();
    }
  }

  const rsc::ArenaStatic &view_;
  std::deque<rsc::Arena> &arenas_;
#ifdef RSC_CPU_STEP_AVX2
  bool avx2_step_ = cpu_supports_avx2_step();
#endif
  std::vector<std::unique_ptr<rsc::StepScratch>> scratch_;
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable start_;
  std::condition_variable done_;
  CpuJob job_;
  std::atomic<size_t> next_ = 0;
  uint64_t generation_ = 0;
  uint32_t pending_ = 0;
  bool collecting_ = false;
  bool sent_ = false;
  std::exception_ptr failure_;
  std::chrono::steady_clock::time_point started_;
  std::chrono::steady_clock::time_point finished_;
  bool running_ = false;
  bool stop_ = false;
};

struct ArenaBatch::Impl {
  Backend backend;
  GameMode mode;
  std::shared_ptr<const MeshSet> meshes;
  std::unique_ptr<rsc::HostStatic> st;
  uint32_t num_arenas;
  uint32_t num_device_arenas;
  uint32_t num_cars;
  uint32_t num_pads;
  std::vector<CarInfo> car_infos;
  std::vector<rsc::MutatorConfig> mutators;
  std::deque<rsc::Arena> host;
  std::unique_ptr<CpuPool> cpu_pool;
  bool cpu_step_running = false;
  uint32_t controls_delay = 0;
  std::vector<rsc::CarControls> delayed_host;
  bool balance = false;
  uint32_t balance_cpu_steps = 0;
  double balance_cpu_ms = 0.0;
  double balance_collect_ms = 0.0;
  uint32_t balance_gpu_launches = 0;
  double balance_gpu_ms = 0.0;
  std::optional<double> gpu_ms_per_arena;
  std::chrono::steady_clock::time_point cpu_step_launched;
  std::vector<CarControls> staged_controls;
  std::vector<uint8_t> staged_mask;
  bool any_staged = false;
#ifdef RSC_HAS_CUDA
  std::unique_ptr<rsc::CudaBatch> cuda;
  HostStaging staging;
  StateRows step_rows;
  std::optional<StepExport> step_export;
#endif

  bool on_device() const {
#ifdef RSC_HAS_CUDA
    return cuda != nullptr;
#else
    return false;
#endif
  }

  bool device_arena(uint32_t arena) const { return arena < num_device_arenas; }

  rsc::Arena &host_arena(uint32_t arena) {
    finish_cpu_step();
    return host[arena - num_device_arenas];
  }

  void check_arena(uint32_t arena) const {
    if (arena >= num_arenas) {
      throw std::out_of_range("arena index out of range");
    }
  }

  void check_car(uint32_t car) const {
    if (car >= num_cars) {
      throw std::out_of_range("car index out of range");
    }
  }

  void require_device(const void *pointer) const {
    if (!on_device()) {
      throw std::invalid_argument(
          "device memory requires a batch on the CUDA or hybrid backend");
    }
    if (pointer == nullptr) {
      throw std::invalid_argument("device pointer is null");
    }
  }

  void flush_controls() {
#ifdef RSC_HAS_CUDA
    if (cuda && any_staged) {
      cuda->apply_staged_controls(staged_controls.data(), staged_mask.data(),
                                  num_cars);
      std::fill(staged_mask.begin(), staged_mask.end(), 0);
      any_staged = false;
    }
#endif
  }

  void apply(uint32_t arena, const rsc::ArenaOp &op) {
    check_arena(arena);
#ifdef RSC_HAS_CUDA
    if (device_arena(arena)) {
      flush_controls();
      cuda->apply_op(arena, op);
      return;
    }
#endif
    rsc::arena_apply_op(st->view(), host_arena(arena), op);
  }

  void apply_car_op(uint32_t arena, uint32_t car, rsc::ArenaOpKind kind) {
    check_car(car);
    rsc::ArenaOp op{};
    op.kind = kind;
    op.index = car;
    apply(arena, op);
  }

  void read_raw(uint32_t arena, size_t offset, size_t size, void *dst) {
    check_arena(arena);
#ifdef RSC_HAS_CUDA
    if (device_arena(arena)) {
      flush_controls();
      cuda->read(arena, offset, size, dst);
      return;
    }
#endif
    std::memcpy(
        dst, reinterpret_cast<const char *>(&host_arena(arena)) + offset, size);
  }

  void export_range(const StateBuffers &out, uint32_t first, uint32_t count,
                    MemorySpace space) {
    check_tiles(out);
    if (space == MemorySpace::Device) {
      require_device(&out);
    }
    uint32_t end = first + count;
#ifdef RSC_HAS_CUDA
    uint32_t device_end = std::min(end, num_device_arenas);
    if (first < device_end) {
      flush_controls();
      cuda->export_state(out, first, device_end - first, nullptr, num_cars,
                         num_pads, space);
    }
#endif
    uint32_t host_first = std::max(first, num_device_arenas);
    if (host_first < end) {
      export_host(offset_rows(out, host_first - first, num_cars, num_pads),
                  host_first, end - host_first, space);
    }
  }

  void export_masked(const uint8_t *mask, const StateBuffers &out,
                     MemorySpace space) {
    if (space == MemorySpace::Host) {
      for (uint32_t arena = 0; arena < num_arenas; ++arena) {
        if (mask[arena]) {
          export_range(offset_rows(out, arena, num_cars, num_pads), arena, 1,
                       space);
        }
      }
      return;
    }
    require_device(&out);
    require_device(mask);
    check_tiles(out);
#ifdef RSC_HAS_CUDA
    if (num_device_arenas > 0) {
      flush_controls();
      cuda->export_state(out, 0, num_device_arenas, mask, num_cars, num_pads,
                         space);
    }
    uint32_t count = num_arenas - num_device_arenas;
    if (count == 0) {
      return;
    }
    uint8_t *selected = staging.mask.reserve(count);
    cuda->transfer(selected, mask + num_device_arenas, count);
    cuda->sync();
    std::vector<uint32_t> arenas;
    for (uint32_t i = 0; i < count; ++i) {
      if (selected[i]) {
        arenas.push_back(num_device_arenas + i);
      }
    }
    if (arenas.empty()) {
      return;
    }
    size_t rows = arenas.size();
    StateBuffers staged = staging.state.reserve(out, rows, num_cars, num_pads);
    finish_cpu_step();
    for (uint32_t row = 0; row < rows; ++row) {
      convert::export_arena(st->view(), host_arena(arenas[row]), row, staged);
    }
    for (uint32_t row = 0; row < rows;) {
      uint32_t run = 1;
      while (row + run < rows && arenas[row + run] == arenas[row] + run) {
        ++run;
      }
      send_state_rows(*cuda, offset_rows(out, arenas[row], num_cars, num_pads),
                      offset_rows(staged, row, num_cars, num_pads), run,
                      num_cars, num_pads);
      row += run;
    }
    cuda->sync();
#endif
  }

  void export_rows(const StateBuffers &out, uint32_t first, uint32_t count) {
    finish_cpu_step();
    uint32_t local = first - num_device_arenas;
    if (count >= k_parallel_export_rows) {
      cpu_pool->run(ExportJob{out, local, count});
      return;
    }
    for (uint32_t i = 0; i < count; ++i) {
      convert::export_arena(st->view(), host[local + i], i, out);
    }
  }

  void export_host(const StateBuffers &out, uint32_t first, uint32_t count,
                   MemorySpace space) {
    if (space == MemorySpace::Host) {
      export_rows(out, first, count);
      return;
    }
#ifdef RSC_HAS_CUDA
    StateBuffers rows = staging.state.reserve(out, count, num_cars, num_pads);
    export_rows(rows, first, count);
    send_state_rows(*cuda, out, rows, count, num_cars, num_pads);
    cuda->sync();
#endif
  }

  ArenaInfo info(uint32_t arena) {
    check_arena(arena);
    ArenaInfo out;
    StateBuffers b;
    b.infos = &out;
    export_range(b, arena, 1, MemorySpace::Host);
    return out;
  }

  void stage_controls(uint32_t arena, uint32_t car, const CarControls &c) {
    check_arena(arena);
    check_car(car);
    if (device_arena(arena)) {
      size_t slot = static_cast<size_t>(arena) * num_cars + car;
      staged_controls[slot] = c;
      staged_mask[slot] = 1;
      any_staged = true;
      return;
    }
    host_arena(arena).cars[car].state.controls = convert::to_internal(c);
  }

  void check_tiles(const StateBuffers &out) const {
    if (out.tiles && mode != GameMode::Dropshot) {
      throw std::invalid_argument("tile states exist only in Dropshot");
    }
  }

  void launch_step(uint32_t ticks, const StateBuffers *exported) {
    if (exported) {
      require_device(exported);
      check_tiles(*exported);
    }
    finish_cpu_step();
    const uint32_t delay = controls_delay;
    controls_delay = 0;
    if (delay > ticks) {
      throw std::invalid_argument(
          "delayed controls switch after " + std::to_string(delay) +
          " ticks but the step runs " + std::to_string(ticks));
    }
#ifdef RSC_HAS_CUDA
    if (delay == 0) {
      rebalance_if_due();
    }
    if (num_device_arenas > 0) {
      flush_controls();
      cuda->step(ticks);
      if (exported) {
        cuda->export_state(*exported, 0, num_device_arenas, nullptr, num_cars,
                           num_pads, MemorySpace::Device);
      }
    }
#endif
    if (cpu_pool && !host.empty()) {
      StepJob job{ticks, delay, delay > 0 ? delayed_host.data() : nullptr,
                  num_cars};
#ifdef RSC_HAS_CUDA
      if (exported) {
        step_export = StepExport{
            cuda.get(),
            offset_rows(*exported, num_device_arenas, num_cars, num_pads),
            step_rows.reserve(*exported, host.size(), num_cars, num_pads),
            host.size(),
            num_cars,
            num_pads};
        job.exported = &*step_export;
      }
#endif
      cpu_pool->launch(job);
      cpu_step_launched = std::chrono::steady_clock::now();
      cpu_step_running = true;
    }
  }

  void finish_cpu_step() {
    if (!cpu_step_running) {
      return;
    }
    cpu_step_running = false;
    double collect_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - cpu_step_launched)
            .count();
    double ms = cpu_pool->wait();
    if (balance) {
      balance_cpu_ms += ms;
      balance_collect_ms += collect_ms;
      ++balance_cpu_steps;
    }
#ifdef RSC_HAS_CUDA
    if (step_export) {
      cuda->sync();
      step_export.reset();
    }
#endif
  }

  void wait_idle() {
    finish_cpu_step();
#ifdef RSC_HAS_CUDA
    if (cuda) {
      cuda->sync();
    }
#endif
  }

#ifdef RSC_HAS_CUDA
  void rebalance_if_due() {
    if (!balance || balance_cpu_steps < k_balance_window) {
      return;
    }
    cuda->sync();
    rsc::StepTiming timing = cuda->take_step_timing();
    balance_gpu_ms += timing.total_ms;
    balance_gpu_launches += timing.launches;
    double device = num_device_arenas;
    double hosted = num_arenas - num_device_arenas;
    if (balance_gpu_launches != 0) {
      gpu_ms_per_arena = balance_gpu_ms / balance_gpu_launches / device;
    }
    if (!gpu_ms_per_arena) {
      return;
    }
    double cpu_per_arena = balance_cpu_ms / balance_cpu_steps / hosted;
    double collect_ms = balance_collect_ms / balance_cpu_steps;
    double total = num_arenas;
    double finishing_together =
        total * *gpu_ms_per_arena / (cpu_per_arena + *gpu_ms_per_arena);
    double done_before_collected =
        k_balance_collect_share * collect_ms / cpu_per_arena;
    double target = total - std::min(total, std::max(finishing_together,
                                                     done_before_collected));
    balance_cpu_steps = 0;
    balance_cpu_ms = 0.0;
    balance_collect_ms = 0.0;
    balance_gpu_launches = 0;
    balance_gpu_ms = 0.0;
    if (target < 0.5) {
      move_boundary(0);
      return;
    }
    if (target > total - 0.5) {
      move_boundary(num_arenas);
      return;
    }
    double band = std::max(1.0, total / k_balance_band_divisor);
    if (std::abs(target - device) < band) {
      return;
    }
    double next = device + (target - device) / 2.0;
    move_boundary(static_cast<uint32_t>(std::clamp(next, 0.0, total) + 0.5));
  }

  void move_boundary(uint32_t device_count) {
    flush_controls();
    cuda->sync();
    while (num_device_arenas > device_count) {
      rsc::Arena &a = host.emplace_front();
      cuda->download(num_device_arenas - 1, a);
      --num_device_arenas;
    }
    cuda->fit_arenas(device_count);
    uint32_t uploaded = 0;
    for (uint32_t arena = num_device_arenas; arena < device_count; ++arena) {
      cuda->upload(arena, 1, &host[uploaded++]);
    }
    if (uploaded != 0) {
      cuda->sync();
      host.erase(host.begin(), host.begin() + uploaded);
      num_device_arenas = device_count;
    }
    cuda->set_active(num_device_arenas);
    cuda->take_step_timing();
  }
#endif

  rsc::Arena download(uint32_t arena) {
    check_arena(arena);
    rsc::Arena a{};
#ifdef RSC_HAS_CUDA
    if (device_arena(arena)) {
      flush_controls();
      cuda->download(arena, a);
      return a;
    }
#endif
    a = host_arena(arena);
    return a;
  }

  void store(uint32_t arena, const rsc::Arena &a) {
    check_arena(arena);
    mutators[arena] = a.mutators;
#ifdef RSC_HAS_CUDA
    if (device_arena(arena)) {
      flush_controls();
      cuda->upload(arena, 1, &a);
      return;
    }
#endif
    host_arena(arena) = a;
  }
};

ArenaBatch::ArenaBatch(Backend backend, std::shared_ptr<const MeshSet> meshes,
                       const BatchConfig &config)
    : impl_(std::make_unique<Impl>()) {
  require(meshes != nullptr, "mesh set is null");
  require(config.cars.size() <= k_max_cars, "too many cars per arena");
  require(!config.rng_seeds.empty(), "rng_seeds must list one seed per arena");
  require(config.hybrid_cpu_arenas == 0 || backend == Backend::Hybrid,
          "hybrid_cpu_arenas applies only to the hybrid backend");
  require(config.hybrid_cpu_arenas <= config.rng_seeds.size(),
          "hybrid_cpu_arenas exceeds the number of arenas");
  Impl &im = *impl_;
  im.backend = backend;
  im.mode = config.game_mode;
  im.meshes = std::move(meshes);
  im.num_arenas = static_cast<uint32_t>(config.rng_seeds.size());
  im.num_device_arenas =
      device_arena_count(backend, im.num_arenas, config.hybrid_cpu_arenas);
  im.num_cars = static_cast<uint32_t>(config.cars.size());
  rsc::ArenaSetup setup;
  setup.mode = to_internal(config.game_mode);
  setup.mem_weight_mode = static_cast<rsc::MemWeightMode>(
      static_cast<uint8_t>(config.mem_weight_mode));
  setup.min_pos = to_internal(config.min_pos);
  setup.max_pos = to_internal(config.max_pos);
  setup.max_aabb_len = config.max_aabb_len;
  setup.num_cars = im.num_cars;
  setup.no_ball_rot = config.no_ball_rot;
  setup.ball_rotation = static_cast<rsc::BallRotationMode>(
      static_cast<uint8_t>(config.ball_rotation));
  setup.has_custom_pads = config.custom_boost_pads.has_value();
  if (config.custom_boost_pads) {
    for (const BoostPadConfig &p : *config.custom_boost_pads) {
      setup.custom_pads.push_back({to_internal(p.pos), p.is_big});
    }
  }
  rsc::MutatorConfig mutators = to_internal(config.mutators);
  validate_arena_setup(setup, mutators);
  im.st = std::make_unique<rsc::HostStatic>(im.meshes->impl().library, setup);
  const rsc::ArenaStatic &view = im.st->view();
  im.num_pads = view.has_pads ? view.pads.num_pads : 0;
  std::vector<rsc::CarSpec> cars;
  for (uint32_t c = 0; c < im.num_cars; ++c) {
    const CarSpec &spec = config.cars[c];
    rsc::CarSpec internal{to_internal(spec.team), to_internal(spec.config)};
    cars.push_back(internal);
    im.car_infos.push_back({c, spec.team, to_public(internal.config)});
  }
  im.mutators.assign(im.num_arenas, mutators);
  uint32_t device_capacity =
      backend == Backend::Hybrid ? im.num_arenas : im.num_device_arenas;
  size_t num_slots = static_cast<size_t>(device_capacity) * im.num_cars;
  im.staged_controls.resize(num_slots);
  im.staged_mask.assign(num_slots, 0);
  if (backend != Backend::Cpu) {
#ifdef RSC_HAS_CUDA
    im.cuda = std::make_unique<rsc::CudaBatch>(
        *im.st, device_capacity, im.num_device_arenas, im.num_cars);
    im.cuda->set_active(im.num_device_arenas);
    constexpr uint32_t chunk = 64;
    std::vector<rsc::Arena> staging(chunk);
    for (uint32_t first = 0; first < im.num_device_arenas; first += chunk) {
      uint32_t count = std::min(chunk, im.num_device_arenas - first);
      for (uint32_t i = 0; i < count; ++i) {
        rsc::create_arena(*im.st, mutators, config.rng_seeds[first + i], cars,
                          staging[i]);
      }
      im.cuda->upload(first, count, staging.data());
    }
#else
    throw std::runtime_error(
        "this build of rocketsim_cuda has no CUDA backend");
#endif
  }
  im.host.resize(im.num_arenas - im.num_device_arenas);
  for (size_t i = 0; i < im.host.size(); ++i) {
    rsc::create_arena(*im.st, mutators,
                      config.rng_seeds[im.num_device_arenas + i], cars,
                      im.host[i]);
  }
  if (!im.host.empty() || backend == Backend::Hybrid) {
    uint32_t threads = config.cpu_threads != 0
                           ? config.cpu_threads
                           : std::max(1u, std::thread::hardware_concurrency());
    uint32_t max_host = backend == Backend::Hybrid
                            ? im.num_arenas
                            : static_cast<uint32_t>(im.host.size());
    im.cpu_pool = std::make_unique<CpuPool>(view, im.host, threads, max_host);
  }
  im.balance = backend == Backend::Hybrid && im.num_arenas >= 2;
}

ArenaBatch::~ArenaBatch() = default;

Backend ArenaBatch::backend() const { return impl_->backend; }

GameMode ArenaBatch::game_mode() const { return impl_->mode; }

uint32_t ArenaBatch::num_arenas() const { return impl_->num_arenas; }

uint32_t ArenaBatch::num_cars() const { return impl_->num_cars; }

uint32_t ArenaBatch::num_boost_pads() const { return impl_->num_pads; }

uint32_t ArenaBatch::num_device_arenas() const {
  return impl_->num_device_arenas;
}

void ArenaBatch::set_car_controls(uint32_t arena, uint32_t car,
                                  const CarControls &controls) {
  impl_->stage_controls(arena, car, controls);
}

void ArenaBatch::set_all_controls(std::span<const CarControls> controls) {
  Impl &im = *impl_;
  require(controls.size() == static_cast<size_t>(im.num_arenas) * im.num_cars,
          "controls must hold num_arenas * num_cars entries");
  for (uint32_t a = 0; a < im.num_arenas; ++a) {
    for (uint32_t c = 0; c < im.num_cars; ++c) {
      im.stage_controls(a, c,
                        controls[static_cast<size_t>(a) * im.num_cars + c]);
    }
  }
}

#ifdef RSC_HAS_CUDA
void ArenaBatch::set_all_controls_device(const CarControls *device_controls,
                                         uint32_t delay_ticks) {
  Impl &im = *impl_;
  im.require_device(device_controls);
  if (delay_ticks > 0) {
    im.finish_cpu_step();
    im.rebalance_if_due();
  }
  im.flush_controls();
  if (delay_ticks == 0) {
    im.cuda->set_controls_device(device_controls, im.num_cars);
  } else {
    im.cuda->queue_controls_device(device_controls, im.num_cars, delay_ticks);
  }
  im.controls_delay = delay_ticks;
  size_t host_slots = im.host.size() * im.num_cars;
  if (host_slots == 0) {
    return;
  }
  CarControls *rows = im.staging.controls.reserve(host_slots);
  im.cuda->transfer(rows,
                    device_controls +
                        static_cast<size_t>(im.num_device_arenas) * im.num_cars,
                    sizeof(CarControls) * host_slots);
  im.cuda->sync();
  im.finish_cpu_step();
  if (delay_ticks > 0) {
    im.delayed_host.resize(host_slots);
    for (size_t i = 0; i < host_slots; ++i) {
      im.delayed_host[i] = convert::to_internal(rows[i]);
    }
    return;
  }
  for (size_t i = 0; i < host_slots; ++i) {
    im.host[i / im.num_cars].cars[i % im.num_cars].state.controls =
        convert::to_internal(rows[i]);
  }
}
#else
void ArenaBatch::set_all_controls_device(const CarControls *device_controls,
                                         uint32_t) {
  impl_->require_device(device_controls);
}
#endif

void ArenaBatch::reset_to_random_kickoff_masked(const uint8_t *mask,
                                                const uint64_t *seeds,
                                                MemorySpace space) {
  Impl &im = *impl_;
  require(mask != nullptr, "reset mask is null");
  if (space == MemorySpace::Device) {
    im.require_device(mask);
  }
  uint32_t first = im.num_device_arenas;
  size_t count = im.host.size();
  const uint8_t *host_mask = mask + first;
  const uint64_t *host_seeds = seeds ? seeds + first : nullptr;
#ifdef RSC_HAS_CUDA
  if (im.cuda) {
    im.flush_controls();
    im.cuda->reset_kickoff_masked(mask, seeds, space);
  }
  if (space == MemorySpace::Device && count != 0) {
    uint8_t *mask_rows = im.staging.mask.reserve(count);
    im.cuda->transfer(mask_rows, host_mask, count);
    host_mask = mask_rows;
    if (seeds) {
      uint64_t *seed_rows = im.staging.seeds.reserve(count);
      im.cuda->transfer(seed_rows, host_seeds, sizeof(uint64_t) * count);
      host_seeds = seed_rows;
    }
    im.cuda->sync();
  }
#endif
  im.finish_cpu_step();
  for (size_t i = 0; i < count; ++i) {
    if (host_mask[i]) {
      rsc::ArenaOp op{};
      op.kind = rsc::ArenaOpKind::Kickoff;
      op.kickoff = {host_seeds != nullptr, host_seeds ? host_seeds[i] : 0};
      rsc::arena_apply_op(im.st->view(), im.host[i], op);
    }
  }
}

void ArenaBatch::set_states_masked(const uint8_t *mask, const BallState *balls,
                                   const CarReset *cars, MemorySpace space) {
  Impl &im = *impl_;
  require(mask != nullptr, "state mask is null");
  require(balls != nullptr, "ball states are null");
  require(cars != nullptr || im.num_cars == 0, "car states are null");
  if (space == MemorySpace::Device) {
    im.require_device(mask);
  }
  uint32_t first = im.num_device_arenas;
  size_t count = im.host.size();
  const uint8_t *host_mask = mask + first;
  const BallState *host_balls = balls + first;
  const CarReset *host_cars =
      cars ? cars + static_cast<size_t>(first) * im.num_cars : nullptr;
#ifdef RSC_HAS_CUDA
  size_t car_rows = count * im.num_cars;
  if (im.cuda) {
    im.flush_controls();
    im.cuda->set_states_masked(mask, balls, cars, im.num_cars, space);
  }
  if (space == MemorySpace::Device && count != 0) {
    uint8_t *mask_rows = im.staging.mask.reserve(count);
    im.cuda->transfer(mask_rows, host_mask, count);
    host_mask = mask_rows;
    BallState *ball_rows = im.staging.state.balls.reserve(count);
    im.cuda->transfer(ball_rows, host_balls, sizeof(BallState) * count);
    host_balls = ball_rows;
    if (car_rows != 0) {
      CarReset *car_rows_host = im.staging.resets.reserve(car_rows);
      im.cuda->transfer(car_rows_host, host_cars, sizeof(CarReset) * car_rows);
      host_cars = car_rows_host;
    }
    im.cuda->sync();
  }
#endif
  im.finish_cpu_step();
  rsc::CarState cores[rsc::k_max_cars];
  bool on_ground[rsc::k_max_cars];
  for (size_t i = 0; i < count; ++i) {
    if (!host_mask[i]) {
      continue;
    }
    for (uint32_t c = 0; c < im.num_cars; ++c) {
      const CarReset &reset = host_cars[i * im.num_cars + c];
      cores[c] = convert::core_to_internal(reset.core);
      on_ground[c] = reset.on_ground;
    }
    rsc::arena_set_state(im.st->view(), im.host[i],
                         convert::to_internal(host_balls[i]), cores, on_ground);
  }
}

void ArenaBatch::export_state(const StateBuffers &out, MemorySpace space) {
  impl_->export_range(out, 0, impl_->num_arenas, space);
}

void ArenaBatch::export_state_masked(const uint8_t *mask,
                                     const StateBuffers &out,
                                     MemorySpace space) {
  require(mask != nullptr, "export mask is null");
  impl_->export_masked(mask, out, space);
}

void *ArenaBatch::cuda_stream() const {
#ifdef RSC_HAS_CUDA
  if (impl_->cuda) {
    return impl_->cuda->stream();
  }
#endif
  return nullptr;
}

void ArenaBatch::step(uint32_t ticks) {
  impl_->launch_step(ticks, nullptr);
  impl_->wait_idle();
}

void ArenaBatch::step_async(uint32_t ticks) {
  impl_->launch_step(ticks, nullptr);
}

void ArenaBatch::step_export_async(uint32_t ticks, const StateBuffers &out) {
  impl_->launch_step(ticks, &out);
}

void ArenaBatch::collect_step_export() { impl_->finish_cpu_step(); }

void ArenaBatch::sync() { impl_->wait_idle(); }

ArenaState ArenaBatch::get_arena_state(uint32_t arena) {
  Impl &im = *impl_;
  im.check_arena(arena);
  ArenaInfo info;
  BallState ball;
  TileStates tiles;
  std::vector<CarState> cars(im.num_cars);
  std::vector<PadStateView> pads(im.num_pads);
  StateBuffers b;
  b.infos = &info;
  b.balls = &ball;
  b.cars = cars.data();
  b.pads = pads.data();
  b.tiles = im.mode == GameMode::Dropshot ? &tiles : nullptr;
  im.export_range(b, arena, 1, MemorySpace::Host);
  const rsc::ArenaStatic &view = im.st->view();
  ArenaState s;
  s.game_mode = im.mode;
  s.tick_count = info.tick_count;
  s.car_infos = im.car_infos;
  s.cars = std::move(cars);
  s.ball = ball;
  for (uint32_t p = 0; p < im.num_pads; ++p) {
    s.boost_pad_configs.push_back(
        {to_public(view.pads.configs[p].pos), view.pads.configs[p].is_big});
    BoostPadState ps;
    ps.cooldown = pads[p].cooldown;
    ps.touching_car_idxs.assign(pads[p].touching,
                                pads[p].touching + pads[p].num_touching);
    s.boost_pads.push_back(std::move(ps));
  }
  if (b.tiles) {
    s.tile_states = tiles;
  }
  return s;
}

ArenaInfo ArenaBatch::get_arena_info(uint32_t arena) {
  return impl_->info(arena);
}

CarState ArenaBatch::get_car_state(uint32_t arena, uint32_t car) {
  Impl &im = *impl_;
  im.check_car(car);
  rsc::CarState s;
  im.read_raw(arena,
              offsetof(rsc::Arena, cars) + car * sizeof(rsc::Car) +
                  offsetof(rsc::Car, state),
              sizeof(s), &s);
  return to_public(s);
}

BallState ArenaBatch::get_ball_state(uint32_t arena) {
  rsc::BallState s;
  impl_->read_raw(arena,
                  offsetof(rsc::Arena, ball) + offsetof(rsc::Ball, state),
                  sizeof(s), &s);
  return to_public(s);
}

BoostPadState ArenaBatch::get_boost_pad_state(uint32_t arena, uint32_t pad) {
  Impl &im = *impl_;
  if (pad >= im.num_pads) {
    throw std::out_of_range("boost pad index out of range");
  }
  std::vector<PadStateView> pads(im.num_pads);
  StateBuffers b;
  b.pads = pads.data();
  im.check_arena(arena);
  im.export_range(b, arena, 1, MemorySpace::Host);
  BoostPadState s;
  s.cooldown = pads[pad].cooldown;
  s.touching_car_idxs.assign(pads[pad].touching,
                             pads[pad].touching + pads[pad].num_touching);
  return s;
}

TileStates ArenaBatch::get_tile_states(uint32_t arena) {
  Impl &im = *impl_;
  if (im.mode != GameMode::Dropshot) {
    throw std::logic_error("this arena has no dropshot tiles");
  }
  rsc::TileStates t;
  im.read_raw(arena, offsetof(rsc::Arena, tiles), sizeof(t), &t);
  return to_public(t);
}

MutatorConfig ArenaBatch::get_mutator_config(uint32_t arena) {
  impl_->check_arena(arena);
  return to_public(impl_->mutators[arena]);
}

std::vector<ArenaEvent> ArenaBatch::get_last_step_events(uint32_t arena) {
  Impl &im = *impl_;
  uint32_t count = im.info(arena).num_events;
  std::vector<rsc::ArenaEvent> events(count);
  if (count != 0) {
    im.read_raw(arena, offsetof(rsc::Arena, events),
                sizeof(rsc::ArenaEvent) * count, events.data());
  }
  rsc::LandedWheels landed[rsc::k_max_cars];
  im.read_raw(arena, offsetof(rsc::Arena, landed), sizeof(landed), landed);
  std::vector<ArenaEvent> out;
  for (const rsc::ArenaEvent &e : events) {
    out.push_back(to_public(e, landed[e.car_idx]));
  }
  return out;
}

EventCounts ArenaBatch::get_event_counts(uint32_t arena) {
  rsc::ArenaEventCounters c;
  impl_->read_raw(arena, offsetof(rsc::Arena, counters), sizeof(c), &c);
  return to_public(c);
}

void ArenaBatch::set_car_state(uint32_t arena, uint32_t car,
                               const CarCore &core) {
  impl_->check_car(car);
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::SetCarCore;
  op.index = car;
  op.car = core_to_internal(core);
  impl_->apply(arena, op);
}

void ArenaBatch::set_car_state_full(uint32_t arena, uint32_t car,
                                    const CarState &state) {
  impl_->check_car(car);
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::SetCarFull;
  op.index = car;
  op.car = to_internal(state);
  impl_->apply(arena, op);
}

void ArenaBatch::reset_car_transient_contacts(uint32_t arena, uint32_t car) {
  impl_->apply_car_op(arena, car, rsc::ArenaOpKind::ResetCarTransientContacts);
}

void ArenaBatch::refresh_car_sticky_gate(uint32_t arena, uint32_t car) {
  impl_->apply_car_op(arena, car, rsc::ArenaOpKind::RefreshCarStickyGate);
}

void ArenaBatch::refresh_car_contacts(uint32_t arena, uint32_t car) {
  impl_->apply_car_op(arena, car, rsc::ArenaOpKind::RefreshCarContacts);
}

void ArenaBatch::refresh_car_contact_state(uint32_t arena, uint32_t car) {
  impl_->apply_car_op(arena, car, rsc::ArenaOpKind::RefreshCarContactState);
}

void ArenaBatch::respawn_car(uint32_t arena, uint32_t car) {
  impl_->apply_car_op(arena, car, rsc::ArenaOpKind::RespawnCar);
}

void ArenaBatch::demolish_car(uint32_t arena, uint32_t car) {
  impl_->apply_car_op(arena, car, rsc::ArenaOpKind::DemolishCar);
}

void ArenaBatch::seed_car_previous_extra_hit(uint32_t arena, uint32_t car) {
  impl_->apply_car_op(arena, car, rsc::ArenaOpKind::SeedCarPreviousExtraHit);
}

void ArenaBatch::seed_car_world_wheel_normals(
    uint32_t arena, uint32_t car, const WorldWheelNormals &normals) {
  impl_->check_car(car);
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::SeedCarWorldWheelNormals;
  op.index = car;
  for (int i = 0; i < rsc::k_num_wheels; ++i) {
    rsc::Vec3A normal = to_internal(normals.normal[i]);
    if (normals.has_normal[i] && !normal.is_finite()) {
      throw std::invalid_argument("world wheel normal must be finite");
    }
    op.wheel_normals.has_normal[i] = normals.has_normal[i];
    op.wheel_normals.normal[i] = normal;
  }
  impl_->apply(arena, op);
}

static bool car_order_permutation(std::span<const uint32_t> car_order,
                                  uint32_t num_cars, uint8_t *out) {
  if (car_order.size() != num_cars) {
    return false;
  }
  bool seen[rsc::k_max_cars] = {};
  for (size_t k = 0; k < car_order.size(); ++k) {
    uint32_t car = car_order[k];
    if (car >= num_cars || seen[car]) {
      return false;
    }
    seen[car] = true;
    out[k] = static_cast<uint8_t>(car);
  }
  return true;
}

bool ArenaBatch::restore_dynamic_proxy_order(
    uint32_t arena, std::span<const uint32_t> car_order,
    uint32_t ball_position) {
  Impl &im = *impl_;
  im.check_arena(arena);
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::RestoreDynamicProxyOrder;
  if (ball_position > car_order.size() ||
      !car_order_permutation(car_order, im.num_cars,
                             op.proxy_order.car_order)) {
    return false;
  }
  op.proxy_order.ball_position = static_cast<uint8_t>(ball_position);
  size_t phys = offsetof(rsc::Arena, phys);
  uint32_t num_manifolds = 0;
  bool closed = false;
  im.read_raw(arena, phys + offsetof(rsc::ArenaPhysics, num_manifolds),
              sizeof(num_manifolds), &num_manifolds);
  im.read_raw(arena, phys + offsetof(rsc::ArenaPhysics, pair_order_closed),
              sizeof(closed), &closed);
  if (num_manifolds != 0 || closed) {
    return false;
  }
  im.apply(arena, op);
  return true;
}

bool ArenaBatch::restore_ball_extra_hit_order(
    uint32_t arena, std::span<const uint32_t> car_order) {
  Impl &im = *impl_;
  im.check_arena(arena);
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::RestoreBallExtraHitOrder;
  if (!car_order_permutation(car_order, im.num_cars, op.car_order)) {
    return false;
  }
  im.apply(arena, op);
  return true;
}

bool ArenaBatch::restore_car_update_order(uint32_t arena,
                                          std::span<const uint32_t> car_order) {
  Impl &im = *impl_;
  im.check_arena(arena);
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::RestoreCarUpdateOrder;
  if (!car_order_permutation(car_order, im.num_cars, op.car_order)) {
    return false;
  }
  im.apply(arena, op);
  return true;
}

bool ArenaBatch::restore_retained_pair_order(uint32_t arena,
                                             std::span<const BodyPair> order) {
  Impl &im = *impl_;
  im.check_arena(arena);
  uint32_t num_static = im.st->view().world.num_static_bodies;
  size_t phys = offsetof(rsc::Arena, phys);
  uint32_t num_pairs = 0;
  rsc::BroadphasePair pairs[rsc::k_max_pairs];
  rsc::BroadphaseProxy dyn_proxies[rsc::k_max_dyn_bodies];
  im.read_raw(arena, phys + offsetof(rsc::ArenaPhysics, num_pairs),
              sizeof(num_pairs), &num_pairs);
  im.read_raw(arena, phys + offsetof(rsc::ArenaPhysics, pairs),
              num_pairs * sizeof(rsc::BroadphasePair), pairs);
  im.read_raw(arena, phys + offsetof(rsc::ArenaPhysics, dyn_proxies),
              sizeof(dyn_proxies), dyn_proxies);
  auto body_of = [&](uint16_t handle) {
    return handle <= num_static
               ? im.st->static_proxies[handle - 1].client_obj_idx
               : dyn_proxies[handle - num_static - 1].client_obj_idx;
  };
  std::span<const rsc::BroadphasePair> retained(pairs, num_pairs);
  std::vector<uint32_t> listed;
  listed.reserve(order.size());
  for (const BodyPair &named : order) {
    auto found =
        std::ranges::find_if(retained, [&](const rsc::BroadphasePair &pair) {
          uint32_t body0 = body_of(pair.proxy0);
          uint32_t body1 = body_of(pair.proxy1);
          return (body0 == named.body0 && body1 == named.body1) ||
                 (body0 == named.body1 && body1 == named.body0);
        });
    if (found == retained.end()) {
      return false;
    }
    listed.push_back(static_cast<uint32_t>(found - retained.begin()));
  }
  std::vector<uint32_t> slots = listed;
  std::sort(slots.begin(), slots.end());
  if (std::adjacent_find(slots.begin(), slots.end()) != slots.end()) {
    return false;
  }
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::RestoreRetainedPairOrder;
  for (uint32_t slot = 0; slot < num_pairs; ++slot) {
    op.pair_source[slot] = static_cast<uint8_t>(slot);
  }
  for (size_t k = 0; k < slots.size(); ++k) {
    op.pair_source[slots[k]] = static_cast<uint8_t>(listed[k]);
  }
  im.apply(arena, op);
  return true;
}

bool ArenaBatch::restore_broadphase_bounds(
    uint32_t arena, std::span<const BroadphaseBounds> bounds) {
  Impl &im = *impl_;
  im.check_arena(arena);
  uint32_t first_dynamic = im.st->view().world.num_static_bodies;
  if (bounds.size() != im.num_cars + 1) {
    return false;
  }
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::RestoreBroadphaseBounds;
  for (uint32_t i = 0; i < bounds.size(); ++i) {
    const BroadphaseBounds &bound = bounds[i];
    rsc::Vec3A min{bound.min.x, bound.min.y, bound.min.z};
    rsc::Vec3A max{bound.max.x, bound.max.y, bound.max.z};
    if (bound.body != first_dynamic + i || !min.is_finite() ||
        !max.is_finite() || !min.cmple(max).all() ||
        (max - min).length_squared() >= 1e12f) {
      return false;
    }
    op.dyn_bounds[i] = {min, max};
  }
  im.apply(arena, op);
  return true;
}

void ArenaBatch::refresh_collision_bounds(uint32_t arena) {
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::RefreshCollisionBounds;
  impl_->apply(arena, op);
}

void ArenaBatch::clear_persistent_manifolds(uint32_t arena) {
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::ClearManifolds;
  impl_->apply(arena, op);
}

void ArenaBatch::preserve_checkpoint_contact_order(uint32_t arena) {
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::PreserveCheckpointContactOrder;
  impl_->apply(arena, op);
}

void ArenaBatch::set_ball_state(uint32_t arena, const BallState &state) {
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::SetBall;
  op.ball = to_internal(state);
  impl_->apply(arena, op);
}

void ArenaBatch::sleep_ball(uint32_t arena) {
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::SleepBall;
  impl_->apply(arena, op);
}

void ArenaBatch::wake_ball(uint32_t arena) {
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::WakeBall;
  impl_->apply(arena, op);
}

namespace {

std::string state_error_text(const StateErrorInfo &error) {
  switch (error.kind) {
  case StateErrorKind::UnknownBody:
    return "unknown body " + std::to_string(error.body);
  case StateErrorKind::UnknownManifoldBody:
    return "manifold " + std::to_string(error.manifold) +
           " names unknown body " + std::to_string(error.body);
  case StateErrorKind::SameBodyPair:
    return "manifold " + std::to_string(error.manifold) +
           " names the same body twice";
  case StateErrorKind::DuplicateBodyPair:
    return "manifold " + std::to_string(error.manifold) +
           " repeats an earlier body pair";
  case StateErrorKind::TooManyPoints:
    return "manifold " + std::to_string(error.manifold) + " has " +
           std::to_string(error.points) + " points";
  case StateErrorKind::NonFinitePoint:
    return "manifold " + std::to_string(error.manifold) + " point " +
           std::to_string(error.point) + " is not finite";
  case StateErrorKind::NormalNotUnit:
    return "manifold " + std::to_string(error.manifold) + " point " +
           std::to_string(error.point) + " has a normal that is not unit";
  case StateErrorKind::NegativeAppliedImpulse:
    return "manifold " + std::to_string(error.manifold) + " point " +
           std::to_string(error.point) + " has a negative applied impulse";
  case StateErrorKind::InvalidBreakingThreshold:
    return "manifold " + std::to_string(error.manifold) +
           " has an invalid contact breaking threshold";
  case StateErrorKind::InvalidProcessingThreshold:
    return "manifold " + std::to_string(error.manifold) +
           " has an invalid contact processing threshold";
  case StateErrorKind::NonFiniteBodyState:
    return "body state field " +
           std::to_string(static_cast<uint32_t>(error.field)) +
           " is not finite";
  case StateErrorKind::NegativeSleepingThreshold:
    return "body state field " +
           std::to_string(static_cast<uint32_t>(error.field)) + " is negative";
  }
  return "invalid state";
}

StateErrorInfo state_error(StateErrorKind kind) {
  StateErrorInfo error{};
  error.kind = kind;
  return error;
}

StateErrorInfo body_error(StateErrorKind kind, uint32_t body) {
  StateErrorInfo error = state_error(kind);
  error.body = body;
  return error;
}

StateErrorInfo field_error(StateErrorKind kind, BodyStateField field) {
  StateErrorInfo error = state_error(kind);
  error.field = field;
  return error;
}

StateErrorInfo manifold_error(StateErrorKind kind, uint32_t manifold) {
  StateErrorInfo error = state_error(kind);
  error.manifold = manifold;
  return error;
}

StateErrorInfo point_error(StateErrorKind kind, uint32_t manifold,
                           uint32_t point) {
  StateErrorInfo error = manifold_error(kind, manifold);
  error.point = point;
  return error;
}

bool mat3_is_finite(const rsc::Mat3A &m) {
  return m.x_axis.is_finite() && m.y_axis.is_finite() && m.z_axis.is_finite();
}

void validate_sleeping_threshold(float threshold, BodyStateField field) {
  if (!rsc::is_finite_f32(threshold)) {
    throw StateError(field_error(StateErrorKind::NonFiniteBodyState, field));
  }
  if (threshold < 0.0f) {
    throw StateError(
        field_error(StateErrorKind::NegativeSleepingThreshold, field));
  }
}

rsc::BodyStateOp validated_body_state(const BodyState &state) {
  rsc::BodyStateOp op{
      mat3_to_internal(state.inv_inertia_tensor_world).transpose(),
      mat3_to_internal(state.interp_world_basis),
      state.linear_sleeping_threshold, state.angular_sleeping_threshold};
  if (!mat3_is_finite(op.inv_inertia_tensor_world)) {
    throw StateError(field_error(StateErrorKind::NonFiniteBodyState,
                                 BodyStateField::InvInertiaTensorWorld));
  }
  if (!mat3_is_finite(op.interp_world_basis)) {
    throw StateError(field_error(StateErrorKind::NonFiniteBodyState,
                                 BodyStateField::InterpWorldBasis));
  }
  validate_sleeping_threshold(op.linear_sleeping_threshold,
                              BodyStateField::LinearSleepingThreshold);
  validate_sleeping_threshold(op.angular_sleeping_threshold,
                              BodyStateField::AngularSleepingThreshold);
  return op;
}

bool threshold_is_valid(float threshold) {
  return rsc::is_finite_f32(threshold) && !(threshold < 0.0f);
}

rsc::ManifoldPoint validated_contact_point(const ContactPoint &point,
                                           uint32_t manifold, uint32_t index) {
  rsc::ManifoldPoint p;
  p.local_point_a = to_internal(point.local_point_a);
  p.local_point_b = to_internal(point.local_point_b);
  p.pos_world_on_a = to_internal(point.pos_world_on_a);
  p.pos_world_on_b = to_internal(point.pos_world_on_b);
  p.normal_world_on_b = to_internal(point.normal_world_on_b);
  p.distance_1 = point.distance;
  p.combined_friction = point.combined_friction;
  p.combined_restitution = point.combined_restitution;
  p.applied_impulse = point.applied_impulse;
  p.is_special = point.is_special;
  bool finite = p.local_point_a.is_finite() && p.local_point_b.is_finite() &&
                p.pos_world_on_a.is_finite() && p.pos_world_on_b.is_finite() &&
                p.normal_world_on_b.is_finite() &&
                rsc::is_finite_f32(p.distance_1) &&
                rsc::is_finite_f32(p.combined_friction) &&
                rsc::is_finite_f32(p.combined_restitution) &&
                rsc::is_finite_f32(p.applied_impulse);
  if (!finite) {
    throw StateError(
        point_error(StateErrorKind::NonFinitePoint, manifold, index));
  }
  if (!(rsc::abs_f32(p.normal_world_on_b.length_squared() - 1.0f) <= 2e-4f)) {
    throw StateError(
        point_error(StateErrorKind::NormalNotUnit, manifold, index));
  }
  if (p.applied_impulse < 0.0f) {
    throw StateError(
        point_error(StateErrorKind::NegativeAppliedImpulse, manifold, index));
  }
  return p;
}

std::vector<rsc::PersistentManifold>
validated_contact_manifolds(std::span<const ContactManifold> manifolds,
                            uint32_t body_count) {
  std::vector<rsc::PersistentManifold> out;
  out.reserve(manifolds.size());
  for (uint32_t i = 0; i < manifolds.size(); ++i) {
    const ContactManifold &m = manifolds[i];
    for (uint32_t body : {m.body0, m.body1}) {
      if (body >= body_count) {
        StateErrorInfo error =
            manifold_error(StateErrorKind::UnknownManifoldBody, i);
        error.body = body;
        throw StateError(error);
      }
    }
    if (m.body0 == m.body1) {
      throw StateError(manifold_error(StateErrorKind::SameBodyPair, i));
    }
    for (const rsc::PersistentManifold &earlier : out) {
      if ((earlier.body0_idx == m.body0 && earlier.body1_idx == m.body1) ||
          (earlier.body0_idx == m.body1 && earlier.body1_idx == m.body0)) {
        throw StateError(manifold_error(StateErrorKind::DuplicateBodyPair, i));
      }
    }
    rsc::PersistentManifold stored;
    stored.body0_idx = m.body0;
    stored.body1_idx = m.body1;
    stored.contact_breaking_threshold = m.contact_breaking_threshold;
    stored.contact_processing_threshold = m.contact_processing_threshold;
    stored.num_points = 0;
    out.push_back(stored);
    if (!threshold_is_valid(m.contact_breaking_threshold)) {
      throw StateError(
          manifold_error(StateErrorKind::InvalidBreakingThreshold, i));
    }
    if (!threshold_is_valid(m.contact_processing_threshold)) {
      throw StateError(
          manifold_error(StateErrorKind::InvalidProcessingThreshold, i));
    }
    if (m.num_points > k_max_contact_points) {
      StateErrorInfo error = manifold_error(StateErrorKind::TooManyPoints, i);
      error.points = m.num_points;
      throw StateError(error);
    }
    rsc::PersistentManifold &target = out.back();
    for (uint32_t p = 0; p < m.num_points; ++p) {
      target.points[p] = validated_contact_point(m.points[p], i, p);
    }
    target.num_points = static_cast<int>(m.num_points);
  }
  return out;
}

ContactManifold contact_manifold_to_public(const rsc::PersistentManifold &m) {
  ContactManifold out{};
  out.body0 = m.body0_idx;
  out.body1 = m.body1_idx;
  out.contact_breaking_threshold = m.contact_breaking_threshold;
  out.contact_processing_threshold = m.contact_processing_threshold;
  out.num_points = static_cast<uint32_t>(m.num_points);
  for (int i = 0; i < m.num_points; ++i) {
    const rsc::ManifoldPoint &p = m.points[i];
    out.points[i] = {to_public(p.local_point_a),
                     to_public(p.local_point_b),
                     to_public(p.pos_world_on_a),
                     to_public(p.pos_world_on_b),
                     to_public(p.normal_world_on_b),
                     p.distance_1,
                     p.combined_friction,
                     p.combined_restitution,
                     p.applied_impulse,
                     p.is_special};
  }
  return out;
}

constexpr size_t k_dyn_bodies_offset =
    offsetof(rsc::Arena, phys) + offsetof(rsc::ArenaPhysics, dyn_bodies);

constexpr size_t k_dyn_proxies_offset =
    offsetof(rsc::Arena, phys) + offsetof(rsc::ArenaPhysics, dyn_proxies);

}

StateError::StateError(const StateErrorInfo &error)
    : std::runtime_error(state_error_text(error)), info(error) {}

Vec3 BodyInfo::world_point(Vec3 local_point) const {
  if (collision_flags & rsc::k_flag_identity_transform) {
    return local_point;
  }
  rsc::Vec3A translation = to_internal(world_transform.translation);
  if (collision_flags & rsc::k_flag_no_angular_motion) {
    return to_public(to_internal(local_point) + translation);
  }
  rsc::Affine3A trans{mat3_to_internal(world_transform.matrix3), translation};
  return to_public(trans.transform_point3a(to_internal(local_point)));
}

uint32_t ArenaBatch::physics_body_count(uint32_t arena) {
  Impl &im = *impl_;
  im.check_arena(arena);
  return im.st->view().world.num_static_bodies + im.num_cars + 1;
}

uint32_t ArenaBatch::ball_body_id(uint32_t arena) {
  uint32_t body = 0;
  impl_->read_raw(
      arena, offsetof(rsc::Arena, ball) + offsetof(rsc::Ball, rigid_body_idx),
      sizeof(body), &body);
  return body;
}

std::optional<uint32_t> ArenaBatch::car_body_id(uint32_t arena, uint32_t car) {
  Impl &im = *impl_;
  im.check_arena(arena);
  if (car >= im.num_cars) {
    return std::nullopt;
  }
  uint32_t body = 0;
  im.read_raw(arena,
              offsetof(rsc::Arena, cars) + car * sizeof(rsc::Car) +
                  offsetof(rsc::Car, rigid_body_idx),
              sizeof(body), &body);
  return body;
}

static rsc::RigidBody read_body(ArenaBatch::Impl &im, uint32_t arena,
                                uint32_t body) {
  im.check_arena(arena);
  const rsc::StaticWorldData &world = im.st->view().world;
  if (body >= world.num_static_bodies + im.num_cars + 1) {
    throw StateError(body_error(StateErrorKind::UnknownBody, body));
  }
  if (body < world.num_static_bodies) {
    return world.static_bodies[body];
  }
  rsc::RigidBody rb;
  im.read_raw(arena,
              k_dyn_bodies_offset +
                  (body - world.num_static_bodies) * sizeof(rsc::RigidBody),
              sizeof(rb), &rb);
  return rb;
}

static uint32_t read_collision_order(ArenaBatch::Impl &im, uint32_t arena,
                                     uint32_t handle) {
  const rsc::StaticWorldData &world = im.st->view().world;
  rsc::BroadphaseProxy proxy;
  if (handle <= world.num_static_bodies) {
    proxy = world.static_proxies[handle - 1];
  } else {
    im.read_raw(arena,
                k_dyn_proxies_offset + (handle - world.num_static_bodies - 1) *
                                           sizeof(rsc::BroadphaseProxy),
                sizeof(proxy), &proxy);
  }
  if (rsc::proxy_is_static(proxy)) {
    return handle;
  }
  return rsc::proxy_dynamic_pair_order(proxy, static_cast<uint16_t>(handle));
}

BodyInfo ArenaBatch::body_info(uint32_t arena, uint32_t body) {
  rsc::RigidBody rb = read_body(*impl_, arena, body);
  rsc::Aabb aabb = rb.shape.get_aabb(rb.world_trans);
  return {static_cast<UserInfoType>(static_cast<uint8_t>(rb.user_idx)),
          {mat3_to_public(rb.world_trans.matrix3),
           to_public(rb.world_trans.translation)},
          {to_public(aabb.min), to_public(aabb.max)},
          rb.contact_breaking_threshold,
          rb.contact_processing_threshold,
          read_collision_order(*impl_, arena, rb.broadphase_handle),
          rb.collision_flags};
}

BodyState ArenaBatch::body_state(uint32_t arena, uint32_t body) {
  rsc::RigidBody rb = read_body(*impl_, arena, body);
  return {mat3_to_public(rb.inv_inertia_tensor_world.transpose()),
          mat3_to_public(rb.interp_world_trans.matrix3),
          rb.linear_sleeping_threshold, rb.angular_sleeping_threshold};
}

void ArenaBatch::set_body_state(uint32_t arena, uint32_t body,
                                const BodyState &state) {
  Impl &im = *impl_;
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::SetBodyState;
  op.body_state = validated_body_state(state);
  im.check_arena(arena);
  uint32_t num_static = im.st->view().world.num_static_bodies;
  if (body >= num_static + im.num_cars + 1) {
    throw StateError(body_error(StateErrorKind::UnknownBody, body));
  }
  if (body < num_static) {
    throw std::logic_error("static bodies are shared by all arenas of a batch "
                           "and cannot be changed");
  }
  op.index = body - num_static;
  im.apply(arena, op);
}

std::vector<ContactManifold> ArenaBatch::contact_manifolds(uint32_t arena) {
  Impl &im = *impl_;
  size_t phys = offsetof(rsc::Arena, phys);
  uint32_t count = 0;
  im.read_raw(arena, phys + offsetof(rsc::ArenaPhysics, num_manifolds),
              sizeof(count), &count);
  std::vector<rsc::PersistentManifold> stored(count);
  if (count != 0) {
    im.read_raw(arena, phys + offsetof(rsc::ArenaPhysics, manifolds),
                sizeof(rsc::PersistentManifold) * count, stored.data());
  }
  std::vector<ContactManifold> out;
  out.reserve(count);
  for (const rsc::PersistentManifold &m : stored) {
    out.push_back(contact_manifold_to_public(m));
  }
  return out;
}

void ArenaBatch::set_contact_manifolds(
    uint32_t arena, std::span<const ContactManifold> manifolds) {
  Impl &im = *impl_;
  im.check_arena(arena);
  uint32_t num_static = im.st->view().world.num_static_bodies;
  std::vector<rsc::PersistentManifold> stored =
      validated_contact_manifolds(manifolds, num_static + im.num_cars + 1);
  bool list_has_static_body = std::any_of(
      stored.begin(), stored.end(), [&](const rsc::PersistentManifold &m) {
        return m.body0_idx < num_static || m.body1_idx < num_static;
      });
  for (const rsc::PersistentManifold &m : stored) {
    rsc::ArenaOp op{};
    op.kind = rsc::ArenaOpKind::SetContactManifold;
    op.contact_manifold = {m, list_has_static_body};
    im.apply(arena, op);
  }
}

void ArenaBatch::set_boost_pad_state(uint32_t arena, uint32_t pad,
                                     const BoostPadState &state) {
  Impl &im = *impl_;
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::SetPad;
  op.index = pad;
  op.pad = rsc::make_pad_op(*im.st, im.num_cars, pad, state.cooldown,
                            state.touching_car_idxs);
  im.apply(arena, op);
}

void ArenaBatch::set_tile_states(uint32_t arena, const TileStates &states) {
  Impl &im = *impl_;
  if (im.mode != GameMode::Dropshot) {
    throw std::logic_error("this arena has no dropshot tiles");
  }
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::SetTiles;
  op.tiles = to_internal(states);
  im.apply(arena, op);
}

void ArenaBatch::set_mutator_config(uint32_t arena,
                                    const MutatorConfig &mutators) {
  Impl &im = *impl_;
  im.check_arena(arena);
  rsc::MutatorConfig next = to_internal(mutators);
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::SetMutators;
  op.mutators = rsc::make_mutator_op(im.mutators[arena], next);
  im.apply(arena, op);
  im.mutators[arena] = next;
}

void ArenaBatch::reset_to_random_kickoff(uint32_t arena,
                                         std::optional<uint64_t> seed) {
  rsc::ArenaOp op{};
  op.kind = rsc::ArenaOpKind::Kickoff;
  op.kickoff = {seed.has_value(), seed.value_or(0)};
  impl_->apply(arena, op);
}

void ArenaBatch::copy_arenas(const ArenaBatch &source,
                             std::span<const uint32_t> source_arenas,
                             std::span<const uint32_t> dest_arenas) {
  Impl &dst = *impl_;
  Impl &src = *source.impl_;
  require(source_arenas.size() == dest_arenas.size(),
          "source and destination index lists differ in length");
  require(src.meshes == dst.meshes && src.mode == dst.mode &&
              src.num_cars == dst.num_cars && src.num_pads == dst.num_pads &&
              src.st->view().world.num_static_bodies ==
                  dst.st->view().world.num_static_bodies,
          "arena batches have different static configurations");
  for (size_t k = 0; k < source_arenas.size(); ++k) {
    src.check_arena(source_arenas[k]);
    dst.check_arena(dest_arenas[k]);
  }
  std::vector<rsc::MutatorConfig> copied;
  for (uint32_t s : source_arenas) {
    copied.push_back(src.mutators[s]);
  }
#ifdef RSC_HAS_CUDA
  bool all_device =
      std::all_of(source_arenas.begin(), source_arenas.end(),
                  [&](uint32_t a) { return src.device_arena(a); }) &&
      std::all_of(dest_arenas.begin(), dest_arenas.end(),
                  [&](uint32_t a) { return dst.device_arena(a); });
  if (src.cuda && dst.cuda && all_device) {
    src.flush_controls();
    dst.flush_controls();
    dst.cuda->copy_from(*src.cuda, source_arenas.data(), dest_arenas.data(),
                        static_cast<uint32_t>(source_arenas.size()));
    for (size_t k = 0; k < dest_arenas.size(); ++k) {
      dst.mutators[dest_arenas[k]] = copied[k];
    }
    return;
  }
#endif
  std::vector<rsc::Arena> staged;
  staged.reserve(source_arenas.size());
  for (uint32_t s : source_arenas) {
    staged.push_back(src.download(s));
  }
  for (size_t k = 0; k < dest_arenas.size(); ++k) {
    dst.store(dest_arenas[k], staged[k]);
  }
}

std::vector<uint8_t> ArenaBatch::save_arena(uint32_t arena) {
  rsc::Arena a = impl_->download(arena);
  std::vector<uint8_t> out(sizeof(uint64_t) * 2 + sizeof(rsc::Arena));
  uint64_t header[2] = {k_snapshot_magic, sizeof(rsc::Arena)};
  std::memcpy(out.data(), header, sizeof(header));
  std::memcpy(out.data() + sizeof(header), &a, sizeof(rsc::Arena));
  return out;
}

void ArenaBatch::load_arena(uint32_t arena, std::span<const uint8_t> snapshot) {
  uint64_t header[2];
  require(snapshot.size() == sizeof(header) + sizeof(rsc::Arena),
          "arena snapshot has the wrong size");
  std::memcpy(header, snapshot.data(), sizeof(header));
  require(header[0] == k_snapshot_magic && header[1] == sizeof(rsc::Arena),
          "arena snapshot header does not match this build");
  rsc::Arena a;
  std::memcpy(&a, snapshot.data() + sizeof(header), sizeof(rsc::Arena));
  impl_->store(arena, a);
}

}
