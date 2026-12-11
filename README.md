# RocketSim-CUDA V3

A bit-exact C++ and CUDA port of [RocketSim](https://github.com/ZealanL/RocketSim) v0.4.2. It steps batches of arenas on the CPU, the GPU, or both, supports every game mode and car body with up to 8 cars per arena, and is verified bit for bit against the upstream crate after every tick.

## Build

```bash
cmake -S . -B build/cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
```

```bash
cmake --build build/cmake
```

Requires CMake 3.28+, a C++20 compiler, and CUDA; `-DRSC_ENABLE_CUDA=OFF` builds the CPU backend only. Place the `.cmf` collision meshes in `collision_meshes/soccar`, `hoops`, and `dropshot`.

The build matches upstream built with its default features, including its engine-style scalar math (integer rotators, the sine table, and the engine's own `acos`, `atan2`, `pow`, `sin`, and `cos`) and the GJK and EPA pair detector for arena triangle contacts of the car box and the car impact poses of bumps and demos. On the GPU these pairs are computed by one lane per arena.

## Usage

```cpp
#include "rocketsim_cuda/rocketsim_cuda.hpp"

using namespace rocketsim_cuda;

BatchConfig config;
config.game_mode = GameMode::Soccar;
config.mutators = default_mutators(GameMode::Soccar);
config.cars = {{Team::Blue, car_body_config(CarBody::Octane)},
               {Team::Orange, car_body_config(CarBody::Octane)}};
config.rng_seeds = {0, 1, 2, 3};

ArenaBatch batch(Backend::Cuda, MeshSet::load_directory("collision_meshes"),
                 config);
std::vector<CarControls> controls(batch.num_arenas() * batch.num_cars());
batch.set_all_controls(controls);
batch.step(8);
CarState car = batch.get_car_state(0, 0);
```

`sleep_ball(arena)` stops the ball and puts it to sleep, and `wake_ball(arena)` activates it and clears its deactivation timer, as `Arena::sleep_ball` and `Arena::wake_ball` do upstream.

Car state follows upstream 0.4: `set_car_state(arena, car, core)` places a car as `Arena::place_car` does (tuning derived from the core, transient wheel contacts cleared), and `set_car_state_full(arena, car, state)` seeds every supplied field as `Arena::seed_car_state` does and keeps the wheel contacts and the sticky gate. Neither clears retained contact manifolds: after a far teleport call `clear_persistent_manifolds(arena)`. `refresh_car_contacts`, `refresh_car_sticky_gate`, `refresh_car_contact_state`, `reset_car_transient_contacts`, `demolish_car`, `respawn_car` and `seed_car_previous_extra_hit` take `(arena, car)` and do what the `Arena` methods of the same names do upstream. `seed_car_world_wheel_normals(arena, car, normals)` takes a `WorldWheelNormals` (per wheel `has_normal` and a world-space `normal`) and seeds the prior world-wheel contacts that the next step uses for sticky force and auto-roll, as the upstream method of that name does; a non-finite normal is rejected with an error instead of a panic. `restore_ball_extra_hit_order(arena, car_order)` sets the order in which the extra hit velocities of cars touching the ball in the same tick are added (car index order by default) and returns false without a change unless the list names each car once, as `Arena::restore_ball_extra_hit_order` does upstream. `restore_car_update_order(arena, car_order)` sets the order of the cars' pre-physics updates (car index order by default, restored when a car is added), which matters when one car's wheels push another, and returns false without a change unless the list names each car once, as `Arena::restore_car_update_order` does upstream. `restore_retained_pair_order(arena, pairs)` takes `BodyPair`s (`body0`, `body1`, in either order) and puts those retained broadphase pairs into the slots they hold, in list order, leaving other pairs, manifolds and handles alone; it returns false without a change if a body or pair is missing or a pair is named twice, as `Arena::restore_retained_pair_order` does upstream (for a replay seed call `refresh_collision_bounds` first). `refresh_collision_bounds(arena)` updates the broadphase bounds and pairs without advancing time, as `Arena::refresh_collision_bounds` does upstream: call it after moving bodies to seed poses and before restoring their contact manifolds, so the next step does not remove and re-add a pair and discard its manifold. `CarBodyConfig` carries the selected preset (`has_preset`, `preset`) and an optional demo respawn height (`has_respawn_height`, `respawn_height_uu`), which applies only when a demolished car respawns.

The body and contact access of upstream's `sim/physics.rs` is available per arena, in native Bullet units (one unit is 50 Unreal units):

```cpp
uint32_t bodies = batch.physics_body_count(0);
uint32_t ball = batch.ball_body_id(0);
std::optional<uint32_t> car_body = batch.car_body_id(0, 0);
BodyInfo info = batch.body_info(0, ball);
Vec3 top = info.world_point({0.0f, 0.0f, 1.0f});
BodyState state = batch.body_state(0, ball);
batch.set_body_state(0, ball, state);
std::vector<ContactManifold> manifolds = batch.contact_manifolds(0);
batch.set_contact_manifolds(0, manifolds);
```

Body ids index the arena's body array: the static arena bodies first, then the ball and the cars. The setters check every value before they write and throw `StateError` with the same cases as upstream's `StateError`, leaving the arena unchanged. One difference from upstream: the static bodies are shared by all arenas of a batch, so `set_body_state` on a static body throws `std::logic_error`. Another: an arena holds one contact manifold for every pair of bodies that includes the ball or a car, 128 at most, and a batch stores exactly that many on the GPU. A manifold between two static bodies takes one of those places, and one that no longer fits raises the arena's manifold overflow error flag.

## Verification

```bash
tools/run_gates.sh
```

Needs Rust. Compares every backend against the upstream crate and prints `ALL GATES PASS` or `GATES FAIL`.

## Performance

Soccar 1v1, millions of arena-ticks per second, Ryzen 7 7700X and RTX 5070.

| Arenas | Upstream, 1 thread | CPU, 1 thread | CPU, 16 threads | CUDA | Hybrid |
| --- | --- | --- | --- | --- | --- |
| 100 | 0.76 | 0.85 | 6.25 | 1.00 | 4.27 |
| 1,000 | 0.60 | 0.76 | 7.78 | 5.26 | 7.31 |
| 10,000 | 0.61 | 0.75 | 7.34 | 10.68 | 15.17 |
| 20,000 | 0.61 | 0.77 | 7.28 | 11.57 | 16.92 |

## License

MIT. Based on RocketSim by ZealanL and VirxEC; see [NOTICE](NOTICE).
