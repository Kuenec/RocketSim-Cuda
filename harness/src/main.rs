mod bench;
mod ffi;
mod flatten;
mod mirror;
mod scenario;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use rocketsim::{BallRotationMode, CarControls, DemoMode, GameMode, Team};
use rocketsim_test::rlpr::Recording;

use scenario::{
    Action, Backend, BodySteering, CarOrder, CarStatePath, ControlSource, ManifoldCacheEdit,
    ManifoldReversal, MutatorChange, PadDueStep, Scenario,
};

enum Command {
    Gate,
    Bench,
}

struct Options {
    command: Command,
    bench_targets: Vec<bench::Target>,
    bench_arenas: Vec<usize>,
    bench_reps: usize,
    bench_ticks: u32,
    bench_warmup: u32,
    bench_hybrid_cpu_share: f64,
    bench_seed: u64,
    backends: Vec<Backend>,
    filter: Vec<String>,
    quick: bool,
    meshes: PathBuf,
    recordings: PathBuf,
}

fn parse_args() -> Result<Options, String> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut opts = Options {
        command: Command::Gate,
        bench_targets: vec![
            bench::Target::Upstream,
            bench::Target::Ours(Backend::Cpu),
            bench::Target::Ours(Backend::Cuda),
        ],
        bench_arenas: vec![100, 1000, 10000],
        bench_reps: 5,
        bench_ticks: 240,
        bench_warmup: 1200,
        bench_hybrid_cpu_share: 0.4,
        bench_seed: 0,
        backends: vec![Backend::Cpu, Backend::Cuda, Backend::Hybrid],
        filter: Vec::new(),
        quick: false,
        meshes: root.join("collision_meshes"),
        recordings: root.join("build/upstream/rs/rocketsim_test/recordings"),
    };
    let mut args = std::env::args().skip(1);
    opts.command = match args.next().as_deref() {
        Some("gate") => Command::Gate,
        Some("bench") => Command::Bench,
        other => {
            return Err(format!(
                "unknown command {other:?}; usage: rsv3_harness gate [--backend cpu|cuda|hybrid|both|all] [--filter NAME]... [--quick] [--meshes DIR] [--recordings DIR] | rsv3_harness bench [--targets upstream,cpu,cpu-mt,cuda,hybrid] [--arenas 100,1000,10000] [--reps N] [--ticks N] [--warmup N] [--hybrid-cpu-share F] [--seed N]"
            ));
        }
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--backend" => {
                opts.backends = match args.next().as_deref() {
                    Some("cpu") => vec![Backend::Cpu],
                    Some("cuda") => vec![Backend::Cuda],
                    Some("hybrid") => vec![Backend::Hybrid],
                    Some("both") => vec![Backend::Cpu, Backend::Cuda],
                    Some("all") => vec![Backend::Cpu, Backend::Cuda, Backend::Hybrid],
                    other => return Err(format!("invalid backend {other:?}")),
                }
            }
            "--filter" => opts
                .filter
                .push(args.next().ok_or("--filter needs a value")?),
            "--quick" => opts.quick = true,
            "--meshes" => opts.meshes = PathBuf::from(args.next().ok_or("--meshes needs a value")?),
            "--recordings" => {
                opts.recordings = PathBuf::from(args.next().ok_or("--recordings needs a value")?)
            }
            "--targets" => {
                opts.bench_targets = args
                    .next()
                    .ok_or("--targets needs a value")?
                    .split(',')
                    .map(|t| match t {
                        "upstream" => Ok(bench::Target::Upstream),
                        "cpu" => Ok(bench::Target::Ours(Backend::Cpu)),
                        "cuda" => Ok(bench::Target::Ours(Backend::Cuda)),
                        "hybrid" => Ok(bench::Target::Ours(Backend::Hybrid)),
                        "cpu-mt" => Ok(bench::Target::CpuThreads),
                        other => Err(format!("invalid bench target {other}")),
                    })
                    .collect::<Result<_, _>>()?
            }
            "--arenas" => {
                opts.bench_arenas = args
                    .next()
                    .ok_or("--arenas needs a value")?
                    .split(',')
                    .map(|n| {
                        n.parse()
                            .map_err(|e| format!("invalid arena count {n}: {e}"))
                    })
                    .collect::<Result<_, _>>()?
            }
            "--reps" => {
                let v = args.next().ok_or("--reps needs a value")?;
                opts.bench_reps = v.parse().map_err(|e| format!("invalid --reps {v}: {e}"))?;
            }
            "--warmup" => {
                let v = args.next().ok_or("--warmup needs a value")?;
                opts.bench_warmup = v
                    .parse()
                    .map_err(|e| format!("invalid --warmup {v}: {e}"))?;
            }
            "--hybrid-cpu-share" => {
                let v = args.next().ok_or("--hybrid-cpu-share needs a value")?;
                let share: f64 = v
                    .parse()
                    .map_err(|e| format!("invalid --hybrid-cpu-share {v}: {e}"))?;
                if !(0.0..=1.0).contains(&share) {
                    return Err(format!("--hybrid-cpu-share {v} is outside 0 to 1"));
                }
                opts.bench_hybrid_cpu_share = share;
            }
            "--ticks" => {
                let v = args.next().ok_or("--ticks needs a value")?;
                opts.bench_ticks = v.parse().map_err(|e| format!("invalid --ticks {v}: {e}"))?;
            }
            "--seed" => {
                let v = args.next().ok_or("--seed needs a value")?;
                opts.bench_seed = v.parse().map_err(|e| format!("invalid --seed {v}: {e}"))?;
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(opts)
}

fn load_recording_controls(path: &Path) -> Result<Arc<Vec<Vec<CarControls>>>, String> {
    let rec = Recording::from_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let rows: Vec<Vec<CarControls>> = rec
        .ticks
        .iter()
        .filter(|t| !t.car_records.is_empty())
        .map(|t| {
            t.car_records
                .iter()
                .map(|c| c.prev_controls.into())
                .collect()
        })
        .collect();
    if rows.is_empty() {
        return Err(format!("{} has no car inputs", path.display()));
    }
    Ok(Arc::new(rows))
}

fn team_layout(blue: usize, orange: usize, body_offset: usize) -> Vec<(Team, usize)> {
    let mut cars = Vec::new();
    for i in 0..blue {
        cars.push((Team::Blue, (body_offset + i) % 7));
    }
    for i in 0..orange {
        cars.push((Team::Orange, (body_offset + blue + i) % 7));
    }
    cars
}

fn mode_name(mode: GameMode) -> &'static str {
    match mode {
        GameMode::Soccar => "soccar",
        GameMode::Hoops => "hoops",
        GameMode::Heatseeker => "heatseeker",
        GameMode::Snowday => "snowday",
        GameMode::Dropshot => "dropshot",
        GameMode::TheVoid => "void",
    }
}

fn scenarios(quick: bool, recordings: &[(String, Arc<Vec<Vec<CarControls>>>)]) -> Vec<Scenario> {
    let scale = |ticks: u32| if quick { ticks / 10 } else { ticks };
    let mut out = Vec::new();
    let base = |name: String, mode: GameMode, cars: Vec<(Team, usize)>| Scenario {
        name,
        game_mode: mode,
        cars,
        demo_mode: DemoMode::Normal,
        arenas: 1,
        ticks: 1000,
        controls: ControlSource::Random,
        compare_every: 1,
        ticks_per_step: 1,
        actions: Vec::new(),
        seed: 1,
        physics_access: false,
        no_ball_rot: false,
        ball_rotation: BallRotationMode::Simulated,
        body_steering: BodySteering::Preset,
    };

    let mut long = base(
        "soccar_1v1_20k".into(),
        GameMode::Soccar,
        team_layout(1, 1, 0),
    );
    long.ticks = scale(20_000);
    long.actions = vec![
        (scale(2500), Action::KickoffSeeded),
        (scale(5000), Action::KickoffUnseeded),
        (scale(7000), Action::RandomBall),
        (scale(9000), Action::RandomCars),
        (scale(11000), Action::Mutators(MutatorChange::Mixed)),
        (scale(13000), Action::PadStates),
        (scale(15000), Action::KickoffSeeded),
        (scale(17000), Action::TransplantCars),
        (scale(3000), Action::CarsCollide),
        (scale(10000), Action::CarsCollide),
        (scale(18000), Action::BallIntoGoal),
        (scale(19000), Action::SnapshotRoundTrip),
        (scale(6000), Action::KickoffMaskedSeeded),
        (scale(8000), Action::CarOps),
        (scale(16000), Action::CarOps),
    ];
    out.push(long);

    let mut batch = base(
        "soccar_1v1_batch128".into(),
        GameMode::Soccar,
        team_layout(1, 1, 0),
    );
    batch.arenas = 128;
    batch.ticks = scale(1500);
    batch.compare_every = 5;
    batch.seed = 2;
    batch.actions = vec![
        (scale(400), Action::CloneArena),
        (scale(500), Action::SnapshotRoundTrip),
        (scale(600), Action::CrossBatchCopy),
        (scale(800), Action::CrossBackendCopy),
        (scale(700), Action::TransplantCars),
        (scale(1000), Action::KickoffUnseeded),
        (scale(200), Action::CarsCollide),
        (scale(1200), Action::CarsCollide),
        (scale(900), Action::KickoffMaskedRng),
        (scale(1100), Action::KickoffMaskedSeeded),
        (scale(1300), Action::PermuteCopy),
    ];
    out.push(batch);

    let mut pad_sweeps = base(
        "soccar_1v1_pad_sweeps".into(),
        GameMode::Soccar,
        team_layout(1, 1, 0),
    );
    pad_sweeps.arenas = 4;
    pad_sweeps.ticks = 600;
    pad_sweeps.controls = ControlSource::Idle;
    pad_sweeps.compare_every = 1;
    pad_sweeps.seed = 11;
    pad_sweeps.actions = vec![(5, Action::PadApproach), (9, Action::PadKick)];
    out.push(pad_sweeps);

    let mut pad_due = base(
        "soccar_1v1_pad_due_awards".into(),
        GameMode::Soccar,
        team_layout(1, 1, 0),
    );
    pad_due.arenas = 16;
    pad_due.ticks = 400;
    pad_due.controls = ControlSource::BoostHeld;
    pad_due.compare_every = 1;
    pad_due.seed = 553;
    pad_due.actions = [5, 205]
        .into_iter()
        .flat_map(|start| {
            [
                (start, Action::PadDue(PadDueStep::PlaceOwner)),
                (start + 5, Action::PadDue(PadDueStep::ClearCooldown)),
                (start + 17, Action::PadDue(PadDueStep::LiftOwner)),
            ]
        })
        .collect();
    out.push(pad_due);

    let mut extra_hit_seeds = base(
        "soccar_1v1_extra_hit_seeds".into(),
        GameMode::Soccar,
        team_layout(1, 1, 0),
    );
    extra_hit_seeds.arenas = 16;
    extra_hit_seeds.ticks = 800;
    extra_hit_seeds.controls = ControlSource::Idle;
    extra_hit_seeds.compare_every = 1;
    extra_hit_seeds.seed = 543;
    extra_hit_seeds.actions = (0..4u32)
        .flat_map(|k| {
            let start = 200 * k + 1;
            std::iter::once((start, Action::BallOnRoof))
                .chain((0..60u32).map(move |j| (start + 3 + 2 * j, Action::ExtraHitSeeds)))
        })
        .collect();
    out.push(extra_hit_seeds);

    let mut bound_refresh = base(
        "soccar_1v1_bound_refresh".into(),
        GameMode::Soccar,
        team_layout(1, 1, 0),
    );
    bound_refresh.arenas = 16;
    bound_refresh.ticks = 300;
    bound_refresh.controls = ControlSource::Idle;
    bound_refresh.compare_every = 1;
    bound_refresh.physics_access = true;
    bound_refresh.seed = 555;
    bound_refresh.actions = (0..3u32)
        .flat_map(|k| {
            let start = 100 * k + 1;
            let placement = if k < 2 {
                Action::BallOnRoof
            } else {
                Action::BallOnFloor
            };
            [(start, placement), (start + 30, Action::LiftBallAndReseed)]
        })
        .collect();
    out.push(bound_refresh);

    let mut ceiling_wheels = base(
        "soccar_1v1_ceiling_wheels".into(),
        GameMode::Soccar,
        team_layout(1, 1, 0),
    );
    ceiling_wheels.arenas = 16;
    ceiling_wheels.ticks = 200;
    ceiling_wheels.controls = ControlSource::Idle;
    ceiling_wheels.compare_every = 1;
    ceiling_wheels.seed = 556;
    ceiling_wheels.actions = (0..8u32)
        .map(|k| (25 * k + 1, Action::CarUnderCeiling))
        .collect();
    out.push(ceiling_wheels);

    let mut car_update_order = base(
        "soccar_2v2_car_update_order".into(),
        GameMode::Soccar,
        team_layout(2, 2, 0),
    );
    car_update_order.arenas = 16;
    car_update_order.ticks = scale(3000);
    car_update_order.controls = ControlSource::Idle;
    car_update_order.seed = 557;
    car_update_order.actions = (0..30)
        .flat_map(|k| {
            let at = scale(100) * k + 1;
            let placement = if k % 2 == 0 {
                Action::CarsDropTogether
            } else {
                Action::CarSlidesOnRoof
            };
            [
                (at, Action::RestoreCarOrder(CarOrder::Update)),
                (at, placement),
            ]
        })
        .collect();
    out.push(car_update_order);

    let mut pair_order = base(
        "soccar_3v3_pair_order".into(),
        GameMode::Soccar,
        team_layout(3, 3, 0),
    );
    pair_order.arenas = 16;
    pair_order.ticks = scale(3000);
    pair_order.seed = 558;
    pair_order.physics_access = true;
    pair_order.actions = (0..30)
        .flat_map(|k| {
            let at = scale(100) * k + 1;
            let placement = if k % 2 == 0 {
                Action::CarsCollide
            } else {
                Action::CarsIntoSleepingBall(3)
            };
            [(at, placement), (at + scale(40), Action::RestorePairOrder)]
        })
        .collect();
    out.push(pair_order);

    let mut flip_clock_imports = base(
        "soccar_2v2_flip_clock_imports".into(),
        GameMode::Soccar,
        team_layout(2, 2, 0),
    );
    flip_clock_imports.arenas = 8;
    flip_clock_imports.ticks = scale(3000);
    flip_clock_imports.seed = 546;
    flip_clock_imports.actions = (0..30)
        .map(|k| (scale(100) * k + 7, Action::FlipClockImports))
        .collect();
    out.push(flip_clock_imports);

    for (arenas, seed) in [(512usize, 6u64), (1024, 5), (2048, 3), (4096, 4), (8192, 7)] {
        let mut wide = base(
            format!("soccar_1v1_batch{arenas}"),
            GameMode::Soccar,
            team_layout(1, 1, 0),
        );
        wide.arenas = arenas;
        wide.ticks = scale(320);
        wide.compare_every = 80;
        wide.ticks_per_step = 8;
        wide.seed = seed;
        wide.actions = vec![
            (scale(120), Action::CarsCollide),
            (scale(200), Action::KickoffMaskedSeeded),
        ];
        out.push(wide);
    }

    for (name, rec) in recordings {
        let mut s = base(
            format!("soccar_recording_{name}"),
            GameMode::Soccar,
            team_layout(3, 3, 0),
        );
        s.arenas = 8;
        s.ticks = scale(4000);
        s.controls = ControlSource::Recording(rec.clone());
        s.compare_every = 2;
        s.seed = 3;
        s.actions = vec![(scale(2000), Action::KickoffSeeded)];
        out.push(s);
    }

    let layouts: [(usize, usize); 7] = [(0, 0), (1, 0), (1, 1), (2, 2), (3, 3), (2, 1), (4, 4)];
    for (mi, &mode) in scenario::GAME_MODES.iter().enumerate() {
        for (li, &(blue, orange)) in layouts.iter().enumerate() {
            let name = format!("{}_{}v{}", mode_name(mode), blue, orange);
            let mut s = base(name, mode, team_layout(blue, orange, li + mi));
            s.arenas = 4;
            s.ticks = scale(3000);
            s.compare_every = 2;
            s.seed = 100 + (mi * 10 + li) as u64;
            s.actions = vec![
                (scale(800), Action::RandomBall),
                (scale(1200), Action::KickoffSeeded),
                (scale(1800), Action::RandomCars),
                (scale(2400), Action::CloneArena),
                (scale(300), Action::CarsCollide),
                (scale(2000), Action::CarsCollide),
                (scale(2200), Action::CarsOnRoof),
                (scale(1550), Action::JumpFlags(CarStatePath::Full)),
                (scale(1650), Action::JumpFlags(CarStatePath::Core)),
                (scale(1650) + 2, Action::ReseedCars),
                (scale(900), Action::CarOps),
                (scale(2100), Action::CarOps),
                (scale(2500), Action::CarOps),
            ];
            s.actions.push((scale(2700), Action::KickoffMaskedRng));
            if mode == GameMode::Dropshot {
                s.actions.push((scale(1500), Action::Tiles));
            } else if mode != GameMode::TheVoid {
                s.actions.push((scale(1500), Action::PadStates));
            }
            out.push(s);
        }
    }

    for (demo, label) in [
        (DemoMode::Normal, "normal"),
        (DemoMode::OnContact, "on_contact"),
        (DemoMode::Disabled, "disabled"),
    ] {
        let mut s = base(
            format!("soccar_3v3_demos_{label}"),
            GameMode::Soccar,
            team_layout(3, 3, 0),
        );
        s.demo_mode = demo;
        s.arenas = 8;
        s.ticks = scale(3000);
        s.compare_every = 2;
        s.seed = 200;
        s.actions = (0..10)
            .map(|k| (scale(300) * k + 5, Action::CarsCollide))
            .collect();
        s.actions
            .push((1, Action::Mutators(MutatorChange::RespawnDelay)));
        out.push(s);
    }

    for (change, label) in [
        (MutatorChange::Gravity, "gravity"),
        (MutatorChange::CarMass, "car_mass"),
        (MutatorChange::BallGeometry, "ball_geometry"),
        (MutatorChange::BoostAndPads, "boost"),
        (MutatorChange::Mixed, "mixed"),
    ] {
        for mode in [GameMode::Soccar, GameMode::Snowday, GameMode::Hoops] {
            let mut s = base(
                format!("{}_mutators_{label}", mode_name(mode)),
                mode,
                team_layout(2, 2, 3),
            );
            s.arenas = 4;
            s.ticks = scale(2000);
            s.compare_every = 2;
            s.seed = 300;
            s.actions = vec![
                (scale(300), Action::Mutators(change)),
                (scale(1200), Action::Mutators(change)),
            ];
            out.push(s);
        }
    }

    let mut side_walls = base(
        "soccar_2v2_side_walls".into(),
        GameMode::Soccar,
        team_layout(2, 2, 2),
    );
    side_walls.arenas = 8;
    side_walls.ticks = scale(3000);
    side_walls.seed = 520;
    side_walls.actions = (0..3)
        .map(|k| (scale(1000) * k + 1, Action::CarsOnSideWalls))
        .collect();
    out.push(side_walls);

    let mut goal_backs = base(
        "soccar_2v2_goal_backs".into(),
        GameMode::Soccar,
        team_layout(2, 2, 0),
    );
    goal_backs.arenas = 16;
    goal_backs.ticks = scale(4000);
    goal_backs.seed = 530;
    goal_backs.actions = (0..8)
        .map(|k| (scale(500) * k + 1, Action::CarsIntoGoalBacks))
        .collect();
    out.push(goal_backs);

    let mut broadphase_bounds = base(
        "soccar_2v2_broadphase_bounds".into(),
        GameMode::Soccar,
        team_layout(2, 2, 0),
    );
    broadphase_bounds.arenas = 16;
    broadphase_bounds.ticks = scale(4000);
    broadphase_bounds.seed = 563;
    broadphase_bounds.actions = (0..20)
        .flat_map(|k| {
            let start = scale(200) * k + 1;
            let place = if k % 2 == 0 {
                Action::CarsIntoGoalBacks
            } else {
                Action::KickoffSeeded
            };
            [
                (start, place),
                (start + scale(20), Action::RestoreBroadphaseBounds),
            ]
        })
        .collect();
    out.push(broadphase_bounds);

    let mut supersonic_jumps = base(
        "soccar_2v2_supersonic_jumps".into(),
        GameMode::Soccar,
        team_layout(2, 2, 0),
    );
    supersonic_jumps.arenas = 16;
    supersonic_jumps.ticks = scale(3000);
    supersonic_jumps.controls = ControlSource::SupersonicJumps;
    supersonic_jumps.seed = 560;
    supersonic_jumps.actions = (0..10)
        .map(|k| (scale(300) * k + 1, Action::CarsAtMaxSpeed))
        .collect();
    out.push(supersonic_jumps);

    let mut held_jump_states = base(
        "soccar_2v2_held_jump_states".into(),
        GameMode::Soccar,
        team_layout(2, 2, 0),
    );
    held_jump_states.arenas = 32;
    held_jump_states.ticks = scale(3000);
    held_jump_states.controls = ControlSource::SupersonicJumps;
    held_jump_states.seed = 566;
    held_jump_states.actions = (0..30)
        .flat_map(|k| {
            let start = scale(100) * k + 1;
            [
                (start, Action::CarsAtMaxSpeed),
                (start + scale(10), Action::SeedHeldJumps),
            ]
        })
        .collect();
    out.push(held_jump_states);

    let mut stored_steering = base(
        "soccar_4v4_stored_steering".into(),
        GameMode::Soccar,
        team_layout(4, 4, 0),
    );
    stored_steering.arenas = 16;
    stored_steering.ticks = scale(2000);
    stored_steering.seed = 567;
    stored_steering.body_steering = BodySteering::StoredCurves;
    stored_steering.actions = (0..10)
        .map(|k| {
            let place = if k % 2 == 0 {
                Action::CarsAtMaxSpeed
            } else {
                Action::KickoffSeeded
            };
            (scale(200) * k + 1, place)
        })
        .collect();
    out.push(stored_steering);

    let mut mesh_first_seeds = base(
        "soccar_2v2_mesh_first_seeds".into(),
        GameMode::Soccar,
        team_layout(2, 2, 0),
    );
    mesh_first_seeds.arenas = 16;
    mesh_first_seeds.ticks = scale(4000);
    mesh_first_seeds.seed = 559;
    mesh_first_seeds.actions = (0..8)
        .flat_map(|k| {
            let start = scale(500) * k + 1;
            let reverse = Action::ReverseManifolds(ManifoldReversal::CarSoccarMesh);
            [
                (start, Action::CarsIntoGoalBacks),
                (start + scale(30), reverse),
                (start + scale(150), reverse),
            ]
        })
        .collect();
    out.push(mesh_first_seeds);

    let mut manifold_order_edits = base(
        "soccar_2v2_manifold_order_edits".into(),
        GameMode::Soccar,
        team_layout(2, 2, 0),
    );
    manifold_order_edits.arenas = 16;
    manifold_order_edits.ticks = scale(6000);
    manifold_order_edits.seed = 561;
    manifold_order_edits.actions = (0..12)
        .flat_map(|k| {
            let start = scale(500) * k + 1;
            let edits = match k % 3 {
                0 => vec![(
                    start + scale(30),
                    Action::EditManifoldCache(ManifoldCacheEdit::ResupplyStored),
                )],
                1 => vec![(
                    start + scale(30),
                    Action::EditManifoldCache(ManifoldCacheEdit::KeepDynamicPairs),
                )],
                _ => vec![
                    (
                        start + scale(30),
                        Action::ReverseManifolds(ManifoldReversal::CarSoccarMesh),
                    ),
                    (
                        start + scale(60),
                        Action::EditManifoldCache(ManifoldCacheEdit::Clear),
                    ),
                ],
            };
            std::iter::once((start, Action::CarsIntoGoalBacks)).chain(edits)
        })
        .collect();
    out.push(manifold_order_edits);

    let mut checkpoint_contact_order = base(
        "soccar_2v2_checkpoint_contact_order".into(),
        GameMode::Soccar,
        team_layout(2, 2, 0),
    );
    checkpoint_contact_order.arenas = 16;
    checkpoint_contact_order.ticks = scale(6000);
    checkpoint_contact_order.seed = 565;
    checkpoint_contact_order.actions = (0..12)
        .flat_map(|k| {
            let start = scale(500) * k + 1;
            let edits = if k % 2 == 0 {
                vec![
                    (
                        start + scale(30),
                        Action::EditManifoldCache(ManifoldCacheEdit::PreserveCheckpointOrder),
                    ),
                    (
                        start + scale(400),
                        Action::EditManifoldCache(ManifoldCacheEdit::Clear),
                    ),
                ]
            } else {
                vec![
                    (
                        start + scale(20),
                        Action::EditManifoldCache(ManifoldCacheEdit::Clear),
                    ),
                    (
                        start + scale(20),
                        Action::EditManifoldCache(ManifoldCacheEdit::PreserveCheckpointOrder),
                    ),
                ]
            };
            std::iter::once((start, Action::CarsIntoGoalBacks)).chain(edits)
        })
        .collect();
    out.push(checkpoint_contact_order);

    let mut ball_into_floor = base(
        "soccar_ball_into_floor".into(),
        GameMode::Soccar,
        Vec::new(),
    );
    ball_into_floor.arenas = 32;
    ball_into_floor.ticks = scale(4000);
    ball_into_floor.seed = 540;
    ball_into_floor.actions = (0..20)
        .map(|k| (scale(200) * k + 1, Action::BallIntoFloor))
        .collect();
    out.push(ball_into_floor);

    let mut ball_into_walls = base(
        "soccar_ball_into_walls".into(),
        GameMode::Soccar,
        Vec::new(),
    );
    ball_into_walls.arenas = 32;
    ball_into_walls.ticks = scale(4000);
    ball_into_walls.seed = 541;
    ball_into_walls.actions = (0..20)
        .map(|k| (scale(200) * k + 1, Action::BallIntoWalls))
        .collect();
    out.push(ball_into_walls);

    let mut goal_floor_edges = base(
        "soccar_2v2_goal_floor_edges".into(),
        GameMode::Soccar,
        team_layout(2, 2, 0),
    );
    goal_floor_edges.arenas = 16;
    goal_floor_edges.ticks = scale(4000);
    goal_floor_edges.seed = 546;
    goal_floor_edges.actions = (0..20)
        .flat_map(|k| {
            let at = scale(200) * k + 1;
            [
                (at, Action::BallOverGoalFloorEdge),
                (at, Action::CarsOverGoalFloorEdge),
            ]
        })
        .collect();
    out.push(goal_floor_edges);

    let mut wheel_seeds = base(
        "soccar_2v2_wheel_seeds".into(),
        GameMode::Soccar,
        team_layout(2, 2, 0),
    );
    wheel_seeds.arenas = 8;
    wheel_seeds.ticks = scale(3000);
    wheel_seeds.seed = 545;
    wheel_seeds.actions = (0..30)
        .map(|k| (scale(100) * k + 5, Action::WheelSeeds))
        .collect();
    out.push(wheel_seeds);

    let mut sleeping_ball_touch = base(
        "soccar_1v1_sleeping_ball_touch".into(),
        GameMode::Soccar,
        team_layout(1, 1, 0),
    );
    sleeping_ball_touch.arenas = 16;
    sleeping_ball_touch.ticks = scale(3000);
    sleeping_ball_touch.seed = 548;
    sleeping_ball_touch.actions = (0..30)
        .map(|k| (scale(100) * k + 1, Action::CarsIntoSleepingBall(1)))
        .collect();
    out.push(sleeping_ball_touch);

    let mut sleeping_ball_two_cars = base(
        "soccar_2v2_sleeping_ball_two_cars".into(),
        GameMode::Soccar,
        team_layout(2, 2, 0),
    );
    sleeping_ball_two_cars.arenas = 16;
    sleeping_ball_two_cars.ticks = scale(3000);
    sleeping_ball_two_cars.seed = 551;
    sleeping_ball_two_cars.actions = (0..30)
        .map(|k| (scale(100) * k + 1, Action::CarsIntoSleepingBall(2)))
        .collect();
    out.push(sleeping_ball_two_cars);

    let mut extra_hit_order = base(
        "soccar_2v2_extra_hit_order".into(),
        GameMode::Soccar,
        team_layout(2, 2, 0),
    );
    extra_hit_order.arenas = 16;
    extra_hit_order.ticks = scale(3000);
    extra_hit_order.seed = 552;
    extra_hit_order.actions = (0..30)
        .flat_map(|k| {
            let at = scale(100) * k + 1;
            [
                (at, Action::RestoreCarOrder(CarOrder::BallExtraHit)),
                (at, Action::CarsIntoSleepingBall(2)),
            ]
        })
        .collect();
    out.push(extra_hit_order);

    for (mode, cars, seed) in [
        (GameMode::Soccar, team_layout(3, 3, 0), 549),
        (GameMode::Snowday, team_layout(2, 2, 0), 550),
    ] {
        let mut proxy_order = base(format!("{}_proxy_order", mode_name(mode)), mode, cars);
        proxy_order.arenas = 16;
        proxy_order.ticks = scale(3000);
        proxy_order.seed = seed;
        proxy_order.physics_access = true;
        proxy_order.actions = vec![
            (0, Action::RestoreProxyOrder),
            (scale(500), Action::CarsCollide),
            (scale(1200), Action::RestoreProxyOrder),
            (scale(1500), Action::CarsCollide),
            (scale(2200), Action::CarsCollide),
        ];
        out.push(proxy_order);
    }

    let mut config_errors = base("soccar_config_errors".into(), GameMode::Soccar, Vec::new());
    config_errors.ticks = 2;
    config_errors.actions = vec![(1, Action::ConfigErrors)];
    out.push(config_errors);

    let mut heatseeker_car_on_ball = base(
        "heatseeker_car_on_ball".into(),
        GameMode::Heatseeker,
        team_layout(1, 1, 0),
    );
    heatseeker_car_on_ball.arenas = 16;
    heatseeker_car_on_ball.ticks = scale(3000);
    heatseeker_car_on_ball.seed = 547;
    heatseeker_car_on_ball.actions = (0..30)
        .map(|k| (scale(100) * k + 1, Action::HeatseekerCarOnBall))
        .collect();
    out.push(heatseeker_car_on_ball);

    let mut heatseeker_steering = base(
        "heatseeker_ball_steering".into(),
        GameMode::Heatseeker,
        Vec::new(),
    );
    heatseeker_steering.arenas = 32;
    heatseeker_steering.ticks = scale(4000);
    heatseeker_steering.seed = 544;
    heatseeker_steering.actions = (0..20)
        .map(|k| (scale(200) * k + 1, Action::HeatseekerBall))
        .collect();
    out.push(heatseeker_steering);

    let mut car_on_car = base(
        "soccar_car_on_car_inertia_import".into(),
        GameMode::Soccar,
        team_layout(1, 1, 0),
    );
    car_on_car.arenas = 16;
    car_on_car.ticks = scale(4000);
    car_on_car.seed = 542;
    car_on_car.actions = (0..20)
        .map(|k| (scale(200) * k + 1, Action::CarOnCarInertiaImport))
        .collect();
    out.push(car_on_car);

    let mut roof_slides = base(
        "soccar_1v1_roof_slides".into(),
        GameMode::Soccar,
        team_layout(1, 1, 0),
    );
    roof_slides.arenas = 64;
    roof_slides.ticks = scale(2000);
    roof_slides.controls = ControlSource::Idle;
    roof_slides.seed = 554;
    roof_slides.actions = (0..7)
        .flat_map(|k| {
            let start = scale(300) * k + 1;
            [
                (start, Action::CarSlidesOnRoof),
                (
                    start + scale(80),
                    Action::ReverseManifolds(ManifoldReversal::CarCar),
                ),
            ]
        })
        .collect();
    out.push(roof_slides);

    for ticks_per_step in [1, 8] {
        let mut overdriven = base(
            format!("soccar_2v2_overdriven_controls_x{ticks_per_step}"),
            GameMode::Soccar,
            team_layout(2, 2, 3),
        );
        overdriven.arenas = 8;
        overdriven.ticks = scale(3000);
        overdriven.ticks_per_step = ticks_per_step;
        overdriven.controls = ControlSource::Overdriven;
        overdriven.seed = 510 + ticks_per_step as u64;
        overdriven.actions = vec![
            (scale(1000), Action::KickoffUnseeded),
            (scale(2000), Action::CarsCollide),
        ];
        out.push(overdriven);
    }

    let mut multi = base(
        "soccar_2v2_multitick".into(),
        GameMode::Soccar,
        team_layout(2, 2, 1),
    );
    multi.arenas = 32;
    multi.ticks = scale(4000);
    multi.ticks_per_step = 8;
    multi.seed = 500;
    multi.actions = vec![
        (scale(1600), Action::KickoffUnseeded),
        (scale(2000), Action::CrossBackendCopy),
        (scale(3000), Action::SnapshotRoundTrip),
        (scale(3400), Action::KickoffMaskedSeeded),
        (scale(3600), Action::KickoffMaskedRng),
        (scale(2400), Action::Mutators(MutatorChange::Mixed)),
    ];
    out.push(multi);

    for mode in [
        GameMode::Soccar,
        GameMode::Heatseeker,
        GameMode::Snowday,
        GameMode::Hoops,
    ] {
        let mut goals = base(
            format!("{}_goals", mode_name(mode)),
            mode,
            team_layout(1, 1, 2),
        );
        goals.arenas = 8;
        goals.ticks = scale(2400);
        goals.controls = ControlSource::Idle;
        goals.seed = 600;
        goals.actions = (0..6)
            .map(|k| (scale(400) * k + 1, Action::BallIntoGoal))
            .collect();
        out.push(goals);
    }

    let mut idle = base(
        "soccar_kickoffs_idle".into(),
        GameMode::Soccar,
        team_layout(3, 3, 0),
    );
    idle.arenas = 16;
    idle.ticks = scale(1200);
    idle.controls = ControlSource::Idle;
    idle.seed = 400;
    idle.actions = vec![
        (scale(400), Action::BallNudge),
        (scale(600), Action::KickoffUnseeded),
        (scale(1000), Action::BallNudge),
        (scale(1100), Action::BallWake),
    ];
    out.push(idle);

    let mut ball_sleep = base(
        "soccar_ball_sleep".into(),
        GameMode::Soccar,
        team_layout(2, 2, 0),
    );
    ball_sleep.arenas = 16;
    ball_sleep.ticks = scale(2400);
    ball_sleep.seed = 410;
    ball_sleep.actions = vec![
        (scale(300), Action::BallSleep),
        (scale(900), Action::BallNudge),
        (scale(1200), Action::BallSleep),
        (scale(1800), Action::BallSleep),
    ];
    out.push(ball_sleep);

    let mut ball_wake = base(
        "soccar_ball_wake".into(),
        GameMode::Soccar,
        team_layout(1, 1, 0),
    );
    ball_wake.arenas = 16;
    ball_wake.ticks = scale(2400);
    ball_wake.controls = ControlSource::Idle;
    ball_wake.seed = 420;
    ball_wake.actions = vec![
        (scale(200), Action::BallNudge),
        (scale(300), Action::BallSleep),
        (scale(600), Action::BallWake),
        (scale(1500), Action::BallNudge),
        (scale(1600), Action::BallSleep),
        (scale(2000), Action::BallWake),
    ];
    out.push(ball_wake);

    let mut solver_boundaries = base(
        "soccar_solver_boundaries".into(),
        GameMode::Soccar,
        team_layout(1, 1, 0),
    );
    solver_boundaries.arenas = 8;
    solver_boundaries.ticks = scale(4000);
    solver_boundaries.controls = ControlSource::Idle;
    solver_boundaries.seed = 430;
    solver_boundaries.actions = vec![
        (scale(200), Action::SleepingBallNearMiss),
        (scale(1500), Action::NegativeZeroVelocities),
        (scale(2500), Action::SleepingBallNearMiss),
        (scale(3500), Action::NegativeZeroVelocities),
    ];
    out.push(solver_boundaries);

    for (mode, cars) in [
        (GameMode::Soccar, team_layout(2, 2, 0)),
        (GameMode::Snowday, team_layout(1, 1, 0)),
    ] {
        let mut physics = base(format!("{}_physics_access", mode_name(mode)), mode, cars);
        physics.arenas = 8;
        physics.ticks = scale(3000);
        physics.seed = 430;
        physics.physics_access = true;
        physics.actions = vec![
            (scale(600), Action::PhysicsEdit),
            (scale(1000), Action::CarsCollide),
            (scale(1500), Action::PhysicsEdit),
            (scale(1700), Action::CarOps),
            (scale(2000), Action::CarsCollide),
            (scale(2400), Action::KickoffSeeded),
        ];
        out.push(physics);
    }

    for (no_ball_rot, label) in [(false, "locked"), (true, "no_rot_over_locked")] {
        for (mode, cars) in [
            (GameMode::Soccar, team_layout(2, 2, 0)),
            (GameMode::Snowday, team_layout(1, 1, 0)),
        ] {
            let mut rotation = base(
                format!("{}_ball_rotation_{label}", mode_name(mode)),
                mode,
                cars,
            );
            rotation.arenas = 8;
            rotation.ticks = scale(3000);
            rotation.seed = 440;
            rotation.physics_access = true;
            rotation.no_ball_rot = no_ball_rot;
            rotation.ball_rotation = BallRotationMode::Locked;
            rotation.actions = vec![
                (scale(100), Action::RandomBall),
                (scale(400), Action::BallIntoGoal),
                (scale(700), Action::RandomBall),
                (scale(1000), Action::BallSleep),
                (scale(1200), Action::BallNudge),
                (scale(1500), Action::RandomBall),
                (scale(1700), Action::SnapshotRoundTrip),
                (scale(1900), Action::CloneArena),
                (scale(2100), Action::RandomBall),
                (scale(2300), Action::BallWake),
                (scale(2500), Action::KickoffSeeded),
                (scale(2700), Action::RandomBall),
            ];
            out.push(rotation);
        }
    }
    for (blue, orange) in [(1, 1), (2, 2)] {
        let mut full = base(
            format!("soccar_{blue}v{orange}_full_contact_table"),
            GameMode::Soccar,
            team_layout(blue, orange, 0),
        );
        full.arenas = 8;
        full.ticks = scale(1600);
        full.seed = 431;
        full.physics_access = true;
        full.actions = vec![
            (scale(400), Action::FullContactTable),
            (scale(800), Action::CarsCollide),
            (scale(1200), Action::FullContactTable),
        ];
        out.push(full);
    }
    out
}

fn run_bench(opts: &Options, meshes: &ffi::MeshSet) -> ExitCode {
    let mut ok = true;
    for &arenas in &opts.bench_arenas {
        for target in &opts.bench_targets {
            let label = match target {
                bench::Target::Ours(Backend::Hybrid) => {
                    format!("hybrid-cpu{:.2}", opts.bench_hybrid_cpu_share)
                }
                _ => target.name().to_string(),
            };
            match bench::run(
                meshes,
                target,
                arenas,
                opts.bench_reps,
                opts.bench_ticks,
                opts.bench_warmup,
                opts.bench_hybrid_cpu_share,
                opts.bench_seed,
            ) {
                Ok(s) => println!(
                    "bench soccar_1v1 {:<14} arenas {:>6}  median {:>12.0}  min {:>12.0}  max {:>12.0} arena-ticks/s  samples {:?}",
                    label,
                    arenas,
                    s.median,
                    s.min,
                    s.max,
                    s.samples
                        .iter()
                        .map(|v| v.round() as u64)
                        .collect::<Vec<_>>()
                ),
                Err(e) => {
                    ok = false;
                    println!(
                        "bench soccar_1v1 {:<14} arenas {:>6}  FAILED {e}",
                        label, arenas
                    );
                }
            }
        }
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn main() -> ExitCode {
    let opts = match parse_args() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = ffi::check_abi() {
        eprintln!("ABI check failed: {e}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = rocketsim::init(&opts.meshes, true) {
        eprintln!("upstream init failed: {e}");
        return ExitCode::FAILURE;
    }
    let meshes = match ffi::MeshSet::load(opts.meshes.to_str().unwrap()) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    if let Command::Bench = opts.command {
        return run_bench(&opts, &meshes);
    }
    let mut recordings = Vec::new();
    for name in ["nexto_1v1_300s", "wisp_3v3_300s"] {
        let path = opts.recordings.join(format!("{name}.rlpr.zst"));
        match load_recording_controls(&path) {
            Ok(rec) => recordings.push((name.to_string(), rec)),
            Err(e) => {
                eprintln!("recording unavailable: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    let dropshot_loaded = opts.meshes.join("dropshot").is_dir();

    let mut failures = 0usize;
    let mut blocked = 0usize;
    let mut passed = 0usize;
    for s in scenarios(opts.quick, &recordings) {
        if !opts.filter.is_empty() && !opts.filter.iter().any(|f| s.name.contains(f.as_str())) {
            continue;
        }
        if s.game_mode == GameMode::Dropshot && !dropshot_loaded {
            println!("BLOCKED {} (no dropshot collision meshes)", s.name);
            blocked += 1;
            continue;
        }
        for backend in &opts.backends {
            let start = Instant::now();
            match scenario::run(&s, backend, &meshes) {
                Ok(o) => {
                    passed += 1;
                    let c = &o.coverage;
                    println!(
                        "PASS    {:<34} {:<4} {:>7} arena-ticks {:>6} cmp {:>6.1}s  goals {} touches {} bumps {} demos {} pickups {} landings {}",
                        s.name,
                        backend.name(),
                        o.ticks,
                        o.comparisons,
                        start.elapsed().as_secs_f64(),
                        c.goals,
                        c.ball_touches,
                        c.bumps,
                        c.demos,
                        c.pickups,
                        c.landings
                    );
                }
                Err(e) => {
                    failures += 1;
                    println!("FAIL    {:<40} {:<4} {e}", s.name, backend.name());
                }
            }
        }
    }
    println!("summary: {passed} passed, {failures} failed, {blocked} blocked");
    if failures == 0 && passed > 0 {
        println!("GATES PASS");
        ExitCode::SUCCESS
    } else {
        println!("GATES FAIL");
        ExitCode::FAILURE
    }
}
