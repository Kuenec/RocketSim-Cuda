use std::sync::Arc;

use rocketsim::consts::boost_pads::CYL_RAD_SMALL;
use rocketsim::physics::{
    BodyId, BodyState, BroadphaseBounds, ContactManifold, ContactPoint, StateError,
};
use rocketsim::{
    Arena, ArenaConfig, ArenaEvent, ArenaMemWeightMode, ArenaState, BallRotationMode, BallState,
    BoostPadConfig, BoostPadState, CarBodyConfig, CarControls, CarCore, DemoMode, GameMode,
    LinearPieceCurve, Mat3A, MutatorConfig, PhysState, Team, TileDamageState, TileStates, Vec3A,
};
use serde::Serialize;

use crate::ffi;
use crate::flatten::{first_difference, flatten};
use crate::mirror;

pub const GAME_MODES: [GameMode; 6] = [
    GameMode::Soccar,
    GameMode::Hoops,
    GameMode::Heatseeker,
    GameMode::Snowday,
    GameMode::Dropshot,
    GameMode::TheVoid,
];

pub fn mode_code(mode: GameMode) -> u8 {
    GAME_MODES.iter().position(|&m| m == mode).unwrap() as u8
}

const BODIES: [CarBodyConfig; 7] = [
    CarBodyConfig::OCTANE,
    CarBodyConfig::DOMINUS,
    CarBodyConfig::PLANK,
    CarBodyConfig::BREAKOUT,
    CarBodyConfig::HYBRID,
    CarBodyConfig::MERC,
    CarBodyConfig::PSYCLOPS,
];

pub struct SplitMix(u64);

impl SplitMix {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    fn axis(&mut self, limit: f32) -> f32 {
        match self.below(6) {
            0 => -limit,
            1 => limit,
            2 => 0.0,
            _ => self.range(-limit, limit),
        }
    }
}

#[derive(Clone)]
pub enum ControlSource {
    Idle,
    BoostHeld,
    SupersonicJumps,
    Random,
    Overdriven,
    Recording(Arc<Vec<Vec<CarControls>>>),
}

#[derive(Clone, Copy)]
pub enum MutatorChange {
    Gravity,
    CarMass,
    BallGeometry,
    BoostAndPads,
    RespawnDelay,
    Mixed,
}

#[derive(Clone, Copy)]
pub enum ManifoldReversal {
    CarCar,
    CarSoccarMesh,
}

#[derive(Clone, Copy)]
pub enum ManifoldCacheEdit {
    ResupplyStored,
    KeepDynamicPairs,
    Clear,
    PreserveCheckpointOrder,
}

#[derive(Clone, Copy)]
pub enum CarStatePath {
    Core,
    Full,
}

#[derive(Clone, Copy, Debug)]
pub enum CarOrder {
    BallExtraHit,
    Update,
}

#[derive(Clone, Copy)]
pub enum PadDueStep {
    PlaceOwner,
    ClearCooldown,
    LiftOwner,
}

#[derive(Clone, Copy)]
pub enum Action {
    KickoffSeeded,
    KickoffUnseeded,
    RandomBall,
    BallIntoFloor,
    BallIntoWalls,
    BallOverGoalFloorEdge,
    HeatseekerBall,
    RandomCars,
    TransplantCars,
    CloneArena,
    Mutators(MutatorChange),
    PadStates,
    Tiles,
    BallIntoGoal,
    BallNudge,
    BallWake,
    BallSleep,
    SleepingBallNearMiss,
    CarsIntoSleepingBall(usize),
    RestoreProxyOrder,
    RestoreCarOrder(CarOrder),
    RestorePairOrder,
    CarsDropTogether,
    NegativeZeroVelocities,
    PhysicsEdit,
    FullContactTable,
    KickoffMaskedSeeded,
    KickoffMaskedRng,
    CarsCollide,
    CarsOnRoof,
    CarOnCarInertiaImport,
    CarSlidesOnRoof,
    ReverseManifolds(ManifoldReversal),
    EditManifoldCache(ManifoldCacheEdit),
    JumpFlags(CarStatePath),
    ReseedCars,
    PadApproach,
    PadKick,
    PadDue(PadDueStep),
    CarsOnSideWalls,
    CarsIntoGoalBacks,
    CarsAtMaxSpeed,
    SeedHeldJumps,
    RestoreBroadphaseBounds,
    CarsOverGoalFloorEdge,
    BallOnRoof,
    BallOnFloor,
    LiftBallAndReseed,
    CarUnderCeiling,
    HeatseekerCarOnBall,
    ConfigErrors,
    ExtraHitSeeds,
    WheelSeeds,
    FlipClockImports,
    CarOps,
    SnapshotRoundTrip,
    CrossBatchCopy,
    CrossBackendCopy,
    PermuteCopy,
}

#[derive(Clone)]
pub struct Scenario {
    pub name: String,
    pub game_mode: GameMode,
    pub cars: Vec<(Team, usize)>,
    pub demo_mode: DemoMode,
    pub arenas: usize,
    pub ticks: u32,
    pub controls: ControlSource,
    pub compare_every: u32,
    pub ticks_per_step: u32,
    pub actions: Vec<(u32, Action)>,
    pub seed: u64,
    pub physics_access: bool,
    pub no_ball_rot: bool,
    pub ball_rotation: BallRotationMode,
    pub body_steering: BodySteering,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BodySteering {
    Preset,
    StoredCurves,
}

type SteeringPoints = ([(f32, f32); 6], [(f32, f32); 2]);

fn stored_steering(car_index: usize) -> SteeringPoints {
    let three_wheel_steer = [
        (0.0, 0.342_473),
        (2300.0, 0.034_837),
        (2300.0, 0.034_837),
        (2300.0, 0.034_837),
        (2300.0, 0.034_837),
        (2300.0, 0.034_837),
    ];
    let default_powerslide = [(0.0, 0.392_35), (2500.0, 0.126_10)];
    match car_index % 3 {
        0 => (three_wheel_steer, default_powerslide),
        1 => (
            three_wheel_steer,
            [
                (0.0, 24.427_292_f32.to_radians()),
                (2500.0, 7.443_766_f32.to_radians()),
            ],
        ),
        _ => (
            [
                (0.0, 0.533_56),
                (500.0, 0.319_30),
                (1000.0, 0.182_03),
                (1500.0, 0.105_70),
                (1750.0, 0.085_07),
                (3000.0, 0.034_54),
            ],
            default_powerslide,
        ),
    }
}

#[derive(Clone, Copy)]
pub enum Backend {
    Cpu,
    Cuda,
    Hybrid,
}

impl Backend {
    pub fn code(&self) -> u8 {
        match self {
            Backend::Cpu => 0,
            Backend::Cuda => 1,
            Backend::Hybrid => 2,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Backend::Cpu => "cpu",
            Backend::Cuda => "cuda",
            Backend::Hybrid => "hybrid",
        }
    }

    pub fn has_device_io(&self) -> bool {
        match self {
            Backend::Cpu => false,
            Backend::Cuda | Backend::Hybrid => true,
        }
    }
}

#[derive(Serialize)]
struct UpstreamSnapshot<'a> {
    state: ArenaState,
    rng: u64,
    events: &'a [ArenaEvent],
    mutators: MutatorConfig,
    ball_scored: bool,
    last_world_contact_normals: Vec<Option<Vec3A>>,
}

fn upstream_flat(arena: &Arena) -> crate::flatten::Flat {
    let state = arena.get_arena_state();
    flatten(&UpstreamSnapshot {
        last_world_contact_normals: state
            .cars
            .iter()
            .map(|(_, car)| car.last_world_contact_normal())
            .collect(),
        state,
        rng: arena.rng.get_seed(),
        events: arena.get_last_step_events(),
        mutators: *arena.mutator_config(),
        ball_scored: arena.is_ball_scored(),
    })
}

fn upstream_manifold_view(m: &ContactManifold) -> mirror::ManifoldView {
    mirror::ManifoldView {
        body0: m.body0.index() as u64,
        body1: m.body1.index() as u64,
        contact_breaking_threshold: m.contact_breaking_threshold,
        contact_processing_threshold: m.contact_processing_threshold,
        points: m
            .points
            .iter()
            .map(|p| mirror::ContactPointView {
                local_point_a: p.local_point_a.to_array(),
                local_point_b: p.local_point_b.to_array(),
                pos_world_on_a: p.pos_world_on_a.to_array(),
                pos_world_on_b: p.pos_world_on_b.to_array(),
                normal_world_on_b: p.normal_world_on_b.to_array(),
                distance: p.distance,
                combined_friction: p.combined_friction,
                combined_restitution: p.combined_restitution,
                applied_impulse: p.applied_impulse,
                is_special: p.is_special,
            })
            .collect(),
    }
}

fn upstream_physics_view(arena: &Arena, num_cars: usize) -> Result<mirror::PhysicsView, String> {
    let mut bodies = Vec::new();
    for id in arena.physics_body_ids() {
        let info = arena.body_info(id).map_err(|e| e.to_string())?;
        let state = arena.body_state(id).map_err(|e| e.to_string())?;
        let mut world_transform = [0.0; 12];
        world_transform[..9].copy_from_slice(&info.world_transform.matrix3.to_cols_array());
        world_transform[9..].copy_from_slice(&info.world_transform.translation.to_array());
        let (min, max) = (info.aabb.min.to_array(), info.aabb.max.to_array());
        bodies.push(mirror::BodyView {
            kind: info.kind as u8,
            world_transform,
            aabb: [min[0], min[1], min[2], max[0], max[1], max[2]],
            contact_breaking_threshold: info.contact_breaking_threshold,
            contact_processing_threshold: info.contact_processing_threshold,
            collision_order: info.collision_order as u64,
            world_points: mirror::WORLD_POINT_PROBES
                .iter()
                .map(|p| info.world_point(Vec3A::from_array(*p)).to_array())
                .collect(),
            inv_inertia_tensor_world: state.inv_inertia_tensor_world.to_cols_array(),
            interp_world_basis: state.interp_world_basis.to_cols_array(),
            linear_sleeping_threshold: state.linear_sleeping_threshold,
            angular_sleeping_threshold: state.angular_sleeping_threshold,
        });
    }
    Ok(mirror::PhysicsView {
        body_count: arena.physics_body_ids().len() as u64,
        ball_body: arena.ball_body_id().index() as u64,
        car_bodies: (0..=num_cars)
            .map(|car| arena.car_body_id(car).map(|id| id.index() as u64))
            .collect(),
        bodies,
        manifolds: arena
            .contact_manifolds()
            .map(|m| upstream_manifold_view(&m))
            .collect(),
    })
}

fn to_ffi_mat3(m: Mat3A) -> ffi::Mat3 {
    ffi::Mat3 {
        x_axis: to_ffi_vec(m.x_axis),
        y_axis: to_ffi_vec(m.y_axis),
        z_axis: to_ffi_vec(m.z_axis),
    }
}

fn to_ffi_body_state(s: &BodyState) -> ffi::BodyState {
    ffi::BodyState {
        inv_inertia_tensor_world: to_ffi_mat3(s.inv_inertia_tensor_world),
        interp_world_basis: to_ffi_mat3(s.interp_world_basis),
        linear_sleeping_threshold: s.linear_sleeping_threshold,
        angular_sleeping_threshold: s.angular_sleeping_threshold,
    }
}

fn to_ffi_manifold(m: &ContactManifold) -> ffi::ContactManifold {
    let mut out = ffi::ContactManifold {
        body0: m.body0.index() as u32,
        body1: m.body1.index() as u32,
        contact_breaking_threshold: m.contact_breaking_threshold,
        contact_processing_threshold: m.contact_processing_threshold,
        num_points: m.points.len() as u32,
        ..Default::default()
    };
    for (slot, p) in out.points.iter_mut().zip(&m.points) {
        *slot = ffi::ContactPoint {
            local_point_a: to_ffi_vec(p.local_point_a),
            local_point_b: to_ffi_vec(p.local_point_b),
            pos_world_on_a: to_ffi_vec(p.pos_world_on_a),
            pos_world_on_b: to_ffi_vec(p.pos_world_on_b),
            normal_world_on_b: to_ffi_vec(p.normal_world_on_b),
            distance: p.distance,
            combined_friction: p.combined_friction,
            combined_restitution: p.combined_restitution,
            applied_impulse: p.applied_impulse,
            is_special: p.is_special,
        };
    }
    out
}

fn state_error_field(field: &str) -> u8 {
    match field {
        "inv_inertia_tensor_world" => 0,
        "interp_world_basis" => 1,
        "linear_sleeping_threshold" => 2,
        _ => 3,
    }
}

fn to_ffi_state_error(e: StateError) -> ffi::StateErrorInfo {
    let mut out = ffi::StateErrorInfo::default();
    match e {
        StateError::UnknownBody { body } => {
            out.kind = 0;
            out.body = body as u32;
        }
        StateError::UnknownManifoldBody { manifold, body } => {
            out.kind = 1;
            out.manifold = manifold as u32;
            out.body = body as u32;
        }
        StateError::SameBodyPair { manifold } => {
            out.kind = 2;
            out.manifold = manifold as u32;
        }
        StateError::DuplicateBodyPair { manifold } => {
            out.kind = 3;
            out.manifold = manifold as u32;
        }
        StateError::TooManyPoints { manifold, points } => {
            out.kind = 4;
            out.manifold = manifold as u32;
            out.points = points as u32;
        }
        StateError::NonFinitePoint { manifold, point } => {
            out.kind = 5;
            out.manifold = manifold as u32;
            out.point = point as u32;
        }
        StateError::NormalNotUnit { manifold, point } => {
            out.kind = 6;
            out.manifold = manifold as u32;
            out.point = point as u32;
        }
        StateError::NegativeAppliedImpulse { manifold, point } => {
            out.kind = 7;
            out.manifold = manifold as u32;
            out.point = point as u32;
        }
        StateError::InvalidBreakingThreshold { manifold } => {
            out.kind = 8;
            out.manifold = manifold as u32;
        }
        StateError::InvalidProcessingThreshold { manifold } => {
            out.kind = 9;
            out.manifold = manifold as u32;
        }
        StateError::NonFiniteBodyState { field } => {
            out.kind = 10;
            out.field = state_error_field(field);
        }
        StateError::NegativeSleepingThreshold { field } => {
            out.kind = 11;
            out.field = state_error_field(field);
        }
    }
    out
}

fn expect_same_outcome(
    what: &str,
    expected: Result<(), StateError>,
    actual: Result<(), ffi::StateErrorInfo>,
) -> Result<(), String> {
    let expected = expected.map_err(to_ffi_state_error);
    if expected == actual {
        Ok(())
    } else {
        Err(format!("{what}: expected {expected:?}, got {actual:?}"))
    }
}

fn set_manifolds_both(
    what: &str,
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: u32,
    manifolds: &[ContactManifold],
) -> Result<(), String> {
    let ffi_manifolds: Vec<ffi::ContactManifold> = manifolds.iter().map(to_ffi_manifold).collect();
    expect_same_outcome(
        what,
        arena.set_contact_manifolds(manifolds),
        ours.set_contact_manifolds(i, &ffi_manifolds)?,
    )
}

fn restore_proxy_order_both(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: u32,
    car_order: &[usize],
    ball_position: usize,
) -> Result<bool, String> {
    let expected = arena.restore_dynamic_proxy_order(car_order, ball_position);
    let ours_order: Vec<u32> = car_order.iter().map(|&car| car as u32).collect();
    let actual = ours.restore_dynamic_proxy_order(i, &ours_order, ball_position as u32)?;
    if expected != actual {
        return Err(format!(
            "restore_dynamic_proxy_order({car_order:?}, {ball_position}): expected {expected}, got {actual}"
        ));
    }
    Ok(expected)
}

fn shuffle_in_place<T>(order: &mut [T], rng: &mut SplitMix) {
    for k in (1..order.len()).rev() {
        order.swap(k, rng.below(k as u64 + 1) as usize);
    }
}

fn invalid_car_orders(order: &[usize], num_cars: usize) -> Vec<Vec<usize>> {
    let mut invalid = Vec::new();
    if let Some((_, rest)) = order.split_first() {
        invalid.push(rest.to_vec());
        let mut extra = order.to_vec();
        extra.push(order[0]);
        invalid.push(extra);
        let mut out_of_range = order.to_vec();
        out_of_range[0] = num_cars;
        invalid.push(out_of_range);
    }
    if num_cars >= 2 {
        let mut duplicate = order.to_vec();
        duplicate[1] = duplicate[0];
        invalid.push(duplicate);
    }
    invalid
}

fn restore_proxy_orders(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: u32,
    num_cars: usize,
    rng: &mut SplitMix,
) -> Result<(), String> {
    let mut order: Vec<usize> = (0..num_cars).collect();
    let shuffle = |order: &mut Vec<usize>, rng: &mut SplitMix| {
        shuffle_in_place(order, rng);
        rng.below(order.len() as u64 + 1) as usize
    };
    let ball_position = shuffle(&mut order, rng);

    let mut invalid = vec![(order.clone(), num_cars + 1), (order.clone(), usize::MAX)];
    for bad_order in invalid_car_orders(&order, num_cars) {
        let bad_position = if bad_order.len() == num_cars {
            ball_position
        } else {
            0
        };
        invalid.push((bad_order, bad_position));
    }
    for (bad_order, bad_position) in &invalid {
        restore_proxy_order_both(arena, ours, i, bad_order, *bad_position)?;
    }

    if num_cars > 0 && i % 2 == 1 {
        let probe = ContactManifold {
            body0: arena.ball_body_id(),
            body1: arena
                .car_body_id(0)
                .ok_or_else(|| "proxy order probe needs a car".to_string())?,
            contact_breaking_threshold: 0.02,
            contact_processing_threshold: 0.02,
            points: vec![ContactPoint {
                local_point_a: Vec3A::new(0.0, 0.0, -1.8),
                local_point_b: Vec3A::new(0.0, 0.0, 0.3),
                pos_world_on_a: Vec3A::new(1.0, 2.0, 0.5),
                pos_world_on_b: Vec3A::new(1.0, 2.0, 0.49),
                normal_world_on_b: Vec3A::Z,
                distance: 0.01,
                combined_friction: 0.3,
                combined_restitution: 0.1,
                applied_impulse: 0.25,
                is_special: false,
            }],
        };
        set_manifolds_both("proxy order probe manifold", arena, ours, i, &[probe])?;
        restore_proxy_order_both(arena, ours, i, &order, ball_position)?;
        arena.clear_persistent_manifolds();
        ours.clear_persistent_manifolds(i)?;
    }

    restore_proxy_order_both(arena, ours, i, &order, ball_position)?;
    let ball_position = shuffle(&mut order, rng);
    restore_proxy_order_both(arena, ours, i, &order, ball_position)?;
    Ok(())
}

fn restore_car_order_both(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: u32,
    which: CarOrder,
    car_order: &[usize],
) -> Result<(), String> {
    let ours_order: Vec<u32> = car_order.iter().map(|&car| car as u32).collect();
    let (expected, actual) = match which {
        CarOrder::BallExtraHit => (
            arena.restore_ball_extra_hit_order(car_order),
            ours.restore_ball_extra_hit_order(i, &ours_order)?,
        ),
        CarOrder::Update => (
            arena.restore_car_update_order(car_order),
            ours.restore_car_update_order(i, &ours_order)?,
        ),
    };
    if expected != actual {
        return Err(format!(
            "restore {which:?} car order {car_order:?}: expected {expected}, got {actual}"
        ));
    }
    Ok(())
}

fn restore_car_orders(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: u32,
    which: CarOrder,
    num_cars: usize,
    rng: &mut SplitMix,
) -> Result<(), String> {
    let mut order: Vec<usize> = (0..num_cars).collect();
    shuffle_in_place(&mut order, rng);
    for bad_order in invalid_car_orders(&order, num_cars) {
        restore_car_order_both(arena, ours, i, which, &bad_order)?;
    }
    restore_car_order_both(arena, ours, i, which, &order)
}

fn restore_pair_order_both(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: u32,
    pairs: &[(BodyId, BodyId)],
) -> Result<(), String> {
    let ours_pairs: Vec<ffi::BodyPair> = pairs
        .iter()
        .map(|&(body0, body1)| ffi::BodyPair {
            body0: body0.index() as u32,
            body1: body1.index() as u32,
        })
        .collect();
    let expected = arena.restore_retained_pair_order(pairs);
    let actual = ours.restore_retained_pair_order(i, &ours_pairs)?;
    if expected != actual {
        return Err(format!(
            "restore_retained_pair_order({pairs:?}): expected {expected}, got {actual}"
        ));
    }
    Ok(())
}

fn restore_bounds_both(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: u32,
    bounds: &[BroadphaseBounds],
) -> Result<(), String> {
    let ours_bounds: Vec<ffi::BroadphaseBounds> = bounds
        .iter()
        .map(|b| ffi::BroadphaseBounds {
            body: b.body.index() as u32,
            min: to_ffi_vec(b.min),
            max: to_ffi_vec(b.max),
        })
        .collect();
    let expected = arena.restore_broadphase_bounds(bounds);
    let actual = ours.restore_broadphase_bounds(i, &ours_bounds)?;
    if expected != actual {
        return Err(format!(
            "restore_broadphase_bounds({bounds:?}): expected {expected}, got {actual}"
        ));
    }
    Ok(())
}

fn restore_padded_bounds(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: u32,
    rng: &mut SplitMix,
) -> Result<(), String> {
    let mut bodies: Vec<BodyId> = (0..arena.num_cars())
        .filter_map(|c| arena.car_body_id(c))
        .chain(std::iter::once(arena.ball_body_id()))
        .collect();
    bodies.sort_by_key(|b| b.index());
    let mut bounds = Vec::with_capacity(bodies.len());
    for body in bodies {
        let aabb = arena.body_info(body).map_err(|e| e.to_string())?.aabb;
        let pad = Vec3A::new(
            rng.range(0.0, 6.0),
            rng.range(0.0, 6.0),
            rng.range(0.0, 6.0),
        );
        bounds.push(BroadphaseBounds {
            body,
            min: aabb.min - pad,
            max: aabb.max + pad,
        });
    }
    let last = bounds.len() - 1;
    let mut rejected = vec![bounds[..last].to_vec()];
    if last > 0 {
        let mut swapped = bounds.clone();
        swapped.swap(0, 1);
        rejected.push(swapped);
    }
    let mut non_finite = bounds.clone();
    non_finite[last].min.y = f32::INFINITY;
    non_finite[last].max.y = f32::INFINITY;
    rejected.push(non_finite);
    let mut inverted = bounds.clone();
    let first = &mut inverted[0];
    std::mem::swap(&mut first.min.x, &mut first.max.x);
    rejected.push(inverted);
    let mut huge = bounds.clone();
    huge[last].max.z = huge[last].min.z + 1.0e6;
    rejected.push(huge);
    for candidate in &rejected {
        restore_bounds_both(arena, ours, i, candidate)?;
    }
    restore_bounds_both(arena, ours, i, &bounds)
}

fn restore_pair_orders(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: u32,
    rng: &mut SplitMix,
) -> Result<(), String> {
    let manifolds: Vec<ContactManifold> = arena.contact_manifolds().collect();
    let mut pairs: Vec<(BodyId, BodyId)> = manifolds
        .iter()
        .map(|m| {
            if rng.below(2) == 0 {
                (m.body0, m.body1)
            } else {
                (m.body1, m.body0)
            }
        })
        .collect();
    shuffle_in_place(&mut pairs, rng);
    let ball = arena.ball_body_id();
    let mut invalid = vec![vec![(ball, ball)]];
    if let Some(&first) = pairs.first() {
        let mut twice = pairs.clone();
        twice.push((first.1, first.0));
        invalid.push(twice);
        let mut missing = pairs.clone();
        missing.push((ball, ball));
        invalid.push(missing);
    }
    for bad in &invalid {
        restore_pair_order_both(arena, ours, i, bad)?;
    }
    restore_pair_order_both(arena, ours, i, &pairs)
}

fn cars_drop_together(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: usize,
    rng: &mut SplitMix,
) -> Result<(), String> {
    let height = rng.range(40.0, 120.0);
    let base = Vec3A::new(
        rng.range(-2500.0, 2500.0),
        rng.range(-3500.0, 3500.0),
        height,
    );
    for car in 0..arena.num_cars() {
        let offset = Vec3A::new(400.0 * car as f32, rng.range(-50.0, 50.0), 0.0);
        let core = CarCore {
            phys: PhysState {
                pos: base + offset,
                rot_mat: Mat3A::from_rotation_z(
                    rng.range(-std::f32::consts::PI, std::f32::consts::PI),
                ),
                vel: Vec3A::ZERO,
                ang_vel: Vec3A::ZERO,
            },
            ..CarCore::DEFAULT
        };
        arena.place_car(car, core);
        ours.set_car_state(i as u32, car as u32, &ffi_core(&core))?;
    }
    Ok(())
}

fn full_contact_table(arena: &mut Arena, ours: &mut ffi::Batch, i: u32) -> Result<(), String> {
    let bodies: Vec<_> = arena.physics_body_ids().collect();
    let first_moving = arena.ball_body_id().index();
    let mut manifolds: Vec<ContactManifold> = arena.contact_manifolds().collect();
    let held = |manifolds: &[ContactManifold], a: usize, b: usize| {
        manifolds.iter().any(|m| {
            let (m0, m1) = (m.body0.index(), m.body1.index());
            (m0, m1) == (a, b) || (m0, m1) == (b, a)
        })
    };
    for (k, &body0) in bodies.iter().enumerate() {
        for &body1 in &bodies[k + 1..] {
            if body1.index() < first_moving || held(&manifolds, body0.index(), body1.index()) {
                continue;
            }
            manifolds.push(ContactManifold {
                body0,
                body1,
                contact_breaking_threshold: 0.02,
                contact_processing_threshold: 0.02,
                points: Vec::new(),
            });
        }
    }
    set_manifolds_both("full contact table", arena, ours, i, &manifolds)?;
    let stored = ours.contact_manifolds(i)?.len();
    if stored != manifolds.len() {
        return Err(format!(
            "the batch holds {stored} of the {} manifolds a full table has",
            manifolds.len()
        ));
    }
    Ok(())
}

fn set_pad_state_both(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: usize,
    pad: usize,
    cooldown: f32,
    touching: &[usize],
) -> Result<(), String> {
    arena.set_boost_pad_state(
        pad,
        BoostPadState {
            touching_car_idxs: touching.to_vec(),
            cooldown,
        },
    );
    let ours_touching: Vec<u32> = touching.iter().map(|&car| car as u32).collect();
    ours.set_pad_state(i as u32, pad as u32, cooldown, &ours_touching)
}

fn place_car_at_rest(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: usize,
    car: usize,
    pos: Vec3A,
    rot_mat: Mat3A,
) -> Result<(), String> {
    let phys = PhysState {
        pos,
        rot_mat,
        vel: Vec3A::ZERO,
        ang_vel: Vec3A::ZERO,
    };
    let core = CarCore::grounded(phys, 0.0);
    arena.place_car(car, core);
    ours.set_car_state(i as u32, car as u32, &ffi_core(&core))
}

fn pad_due_step(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: usize,
    step: PadDueStep,
    rng: &mut SplitMix,
) -> Result<(), String> {
    let cooldown = 16.0 / 120.0;
    match step {
        PadDueStep::PlaceOwner => {
            let shared = i % 4 == 3;
            let pads: Vec<usize> = (0..arena.num_boost_pads())
                .filter(|&p| !shared || arena.get_boost_pad_config(p).is_big)
                .collect();
            let pad = pads[rng.below(pads.len() as u64) as usize];
            let center = arena.get_boost_pad_config(pad).pos;
            let rot_mat =
                Mat3A::from_rotation_z(rng.range(-std::f32::consts::PI, std::f32::consts::PI));
            if shared {
                let side = rot_mat.y_axis * 55.0;
                let ground = Vec3A::new(center.x, center.y, 17.0);
                place_car_at_rest(arena, ours, i, 0, ground - side, rot_mat)?;
                place_car_at_rest(arena, ours, i, 1, ground + side, rot_mat)?;
                return set_pad_state_both(arena, ours, i, pad, cooldown, &[1, 0]);
            }
            let angle = rng.range(-std::f32::consts::PI, std::f32::consts::PI);
            let offset = rng.range(0.0, 0.5 * CYL_RAD_SMALL);
            let pos = Vec3A::new(
                center.x + angle.cos() * offset,
                center.y + angle.sin() * offset,
                17.0,
            );
            place_car_at_rest(arena, ours, i, 0, pos, rot_mat)?;
            set_pad_state_both(arena, ours, i, pad, cooldown, &[0])
        }
        PadDueStep::ClearCooldown if i % 4 == 2 => {
            let pad = (0..arena.num_boost_pads())
                .find(|&p| arena.get_boost_pad_state(p).touching_car_idxs.contains(&0))
                .ok_or_else(|| format!("arena {i}: car 0 holds no pad"))?;
            set_pad_state_both(arena, ours, i, pad, 0.0, &[0])
        }
        PadDueStep::LiftOwner if i % 4 == 1 => {
            let phys = arena.get_car_state(0).phys;
            let lifted = phys.pos + Vec3A::new(0.0, 0.0, 400.0);
            place_car_at_rest(arena, ours, i, 0, lifted, phys.rot_mat)
        }
        PadDueStep::ClearCooldown | PadDueStep::LiftOwner => Ok(()),
    }
}

fn physics_edit(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: u32,
    rng: &mut SplitMix,
) -> Result<(), String> {
    let ball = arena.ball_body_id();
    let car = arena
        .car_body_id(0)
        .ok_or_else(|| "physics edit needs a car".to_string())?;
    let probe = ContactPoint {
        local_point_a: Vec3A::new(0.0, 0.0, -1.8),
        local_point_b: Vec3A::new(0.0, 0.0, 0.3),
        pos_world_on_a: Vec3A::new(1.0, 2.0, 0.5),
        pos_world_on_b: Vec3A::new(1.0, 2.0, 0.49),
        normal_world_on_b: Vec3A::Z,
        distance: 0.01,
        combined_friction: 0.3,
        combined_restitution: 0.1,
        applied_impulse: 0.25,
        is_special: false,
    };
    let probe_manifold = |points: Vec<ContactPoint>| ContactManifold {
        body0: ball,
        body1: car,
        contact_breaking_threshold: 0.02,
        contact_processing_threshold: 0.02,
        points,
    };

    let mut manifolds: Vec<ContactManifold> = arena.contact_manifolds().collect();
    for (k, m) in manifolds.iter_mut().enumerate() {
        m.contact_processing_threshold *= 1.25;
        if k % 2 == 1 {
            std::mem::swap(&mut m.body0, &mut m.body1);
        }
        for p in &mut m.points {
            p.applied_impulse *= 0.5;
            p.combined_friction *= 0.75;
        }
    }
    let pair = |m: &ContactManifold| {
        let (a, b) = (m.body0.index(), m.body1.index());
        (a.min(b), a.max(b))
    };
    let probe_pair = (ball.index().min(car.index()), ball.index().max(car.index()));
    if !manifolds.iter().any(|m| pair(m) == probe_pair) {
        manifolds.push(probe_manifold(vec![probe]));
    }
    set_manifolds_both("valid manifolds", arena, ours, i, &manifolds)?;

    for id in [ball, car] {
        let mut state = arena.body_state(id).map_err(|e| e.to_string())?;
        state.linear_sleeping_threshold *= 2.0;
        state.angular_sleeping_threshold *= 0.5;
        state.interp_world_basis = random_rot(rng);
        state.inv_inertia_tensor_world *= 1.125;
        expect_same_outcome(
            "valid body state",
            arena.set_body_state(id, state),
            ours.set_body_state(i, id.index() as u32, &to_ffi_body_state(&state))?,
        )?;

        let mut invalid = [state; 4];
        invalid[0].inv_inertia_tensor_world.y_axis.x = f32::NAN;
        invalid[1].interp_world_basis.z_axis.y = f32::INFINITY;
        invalid[2].linear_sleeping_threshold = -1.0;
        invalid[3].angular_sleeping_threshold = f32::NEG_INFINITY;
        for bad in invalid {
            expect_same_outcome(
                "invalid body state",
                arena.set_body_state(id, bad),
                ours.set_body_state(i, id.index() as u32, &to_ffi_body_state(&bad))?,
            )?;
        }
    }

    let with = |edit: &dyn Fn(&mut ContactPoint)| {
        let mut p = probe;
        edit(&mut p);
        p
    };
    let mut reversed = probe_manifold(vec![probe]);
    std::mem::swap(&mut reversed.body0, &mut reversed.body1);
    let mut same_body = probe_manifold(vec![probe]);
    same_body.body1 = same_body.body0;
    let mut bad_breaking = probe_manifold(vec![probe]);
    bad_breaking.contact_breaking_threshold = -1.0;
    let mut bad_processing = probe_manifold(vec![probe]);
    bad_processing.contact_processing_threshold = f32::NAN;
    let invalid_lists = [
        vec![same_body],
        vec![probe_manifold(vec![probe]), reversed],
        vec![probe_manifold(vec![
            probe,
            with(&|p| p.distance = f32::NAN),
        ])],
        vec![probe_manifold(vec![with(&|p| {
            p.normal_world_on_b = Vec3A::new(0.0, 0.0, 2.0)
        })])],
        vec![probe_manifold(vec![with(&|p| p.applied_impulse = -0.5)])],
        vec![bad_breaking],
        vec![bad_processing],
        vec![probe_manifold(vec![probe; 5])],
    ];
    for list in &invalid_lists {
        set_manifolds_both("invalid manifolds", arena, ours, i, list)?;
    }
    Ok(())
}

fn to_ffi_vec(v: Vec3A) -> ffi::Vec3 {
    ffi::Vec3 {
        x: v.x,
        y: v.y,
        z: v.z,
    }
}

fn to_ffi_mat(m: Mat3A) -> ffi::RotMat {
    ffi::RotMat {
        forward: to_ffi_vec(m.x_axis),
        right: to_ffi_vec(m.y_axis),
        up: to_ffi_vec(m.z_axis),
    }
}

fn to_ffi_phys(p: &PhysState) -> ffi::PhysState {
    ffi::PhysState {
        pos: to_ffi_vec(p.pos),
        rot_mat: to_ffi_mat(p.rot_mat),
        vel: to_ffi_vec(p.vel),
        ang_vel: to_ffi_vec(p.ang_vel),
    }
}

pub fn to_ffi_controls(c: &CarControls) -> ffi::CarControls {
    ffi::CarControls {
        throttle: c.throttle,
        steer: c.steer,
        pitch: c.pitch,
        yaw: c.yaw,
        roll: c.roll,
        jump: c.jump,
        boost: c.boost,
        handbrake: c.handbrake,
    }
}

pub fn to_ffi_mutators(m: &MutatorConfig) -> ffi::MutatorConfig {
    ffi::MutatorConfig {
        gravity: to_ffi_vec(m.gravity),
        car_mass: m.car_mass,
        ball_mass: m.ball_mass,
        ball_max_speed: m.ball_max_speed,
        ball_drag: m.ball_drag,
        jump_accel: m.jump_accel,
        jump_immediate_force: m.jump_immediate_force,
        boost_accel_ground: m.boost_accel_ground,
        boost_accel_air: m.boost_accel_air,
        boost_used_per_second: m.boost_used_per_second,
        respawn_delay: m.respawn_delay,
        bump_cooldown_time: m.bump_cooldown_time,
        car_max_boost_amount: m.car_max_boost_amount,
        car_spawn_boost_amount: m.car_spawn_boost_amount,
        boost_pad_amount_small: m.boost_pad_amount_small,
        boost_pad_amount_big: m.boost_pad_amount_big,
        boost_pad_cooldown_big: m.boost_pad_cooldown_big,
        boost_pad_cooldown_small: m.boost_pad_cooldown_small,
        ball_hit_extra_force_scale: m.ball_hit_extra_force_scale,
        bump_force_scale: m.bump_force_scale,
        ball_radius: m.ball_radius,
        unlimited_flips: m.unlimited_flips,
        unlimited_double_jumps: m.unlimited_double_jumps,
        recharge_boost_enabled: m.recharge_boost_enabled,
        recharge_boost_per_second: m.recharge_boost_per_second,
        recharge_boost_delay: m.recharge_boost_delay,
        demo_mode: match m.demo_mode {
            DemoMode::Normal => 0,
            DemoMode::OnContact => 1,
            DemoMode::Disabled => 2,
        },
        enable_team_demos: m.enable_team_demos,
        goal_base_threshold_y: m.goal_base_threshold_y,
        boost_pads_enabled: m.boost_pads_enabled,
    }
}

fn random_rot(rng: &mut SplitMix) -> Mat3A {
    let q = glam::Quat::from_xyzw(
        rng.range(-1.0, 1.0),
        rng.range(-1.0, 1.0),
        rng.range(-1.0, 1.0),
        rng.range(-1.0, 1.0),
    )
    .normalize();
    Mat3A::from_quat(q)
}

fn random_vec(rng: &mut SplitMix, lo: Vec3A, hi: Vec3A) -> Vec3A {
    Vec3A::new(
        rng.range(lo.x, hi.x),
        rng.range(lo.y, hi.y),
        rng.range(lo.z, hi.z),
    )
}

fn random_phys(rng: &mut SplitMix, mode: GameMode) -> PhysState {
    let half = match mode {
        GameMode::Hoops => Vec3A::new(2700.0, 3300.0, 1700.0),
        GameMode::Dropshot => Vec3A::new(4500.0, 4000.0, 1900.0),
        _ => Vec3A::new(3900.0, 4900.0, 1900.0),
    };
    PhysState {
        pos: random_vec(rng, Vec3A::new(-half.x, -half.y, 120.0), half),
        rot_mat: random_rot(rng),
        vel: random_vec(rng, Vec3A::splat(-2000.0), Vec3A::splat(2000.0)),
        ang_vel: random_vec(rng, Vec3A::splat(-5.0), Vec3A::splat(5.0)),
    }
}

fn ball_into_floor(rng: &mut SplitMix) -> PhysState {
    PhysState {
        pos: Vec3A::new(
            rng.range(-3500.0, 3500.0),
            rng.range(-4500.0, 4500.0),
            rng.range(95.0, 160.0),
        ),
        rot_mat: random_rot(rng),
        vel: Vec3A::new(
            rng.range(-1500.0, 1500.0),
            rng.range(-1500.0, 1500.0),
            -rng.range(3000.0, 5500.0),
        ),
        ang_vel: random_vec(rng, Vec3A::splat(-5.0), Vec3A::splat(5.0)),
    }
}

fn ball_into_walls(rng: &mut SplitMix) -> PhysState {
    let sx = if rng.below(2) == 0 { 1.0 } else { -1.0 };
    let sy = if rng.below(2) == 0 { 1.0 } else { -1.0 };
    let (pos_x, pos_y, vel_x, vel_y) = match rng.below(3) {
        0 => (
            sx * rng.range(3000.0, 3600.0),
            rng.range(-3500.0, 3500.0),
            sx * rng.range(1500.0, 4000.0),
            rng.range(-800.0, 800.0),
        ),
        1 => (
            rng.range(-2500.0, 2500.0),
            sy * rng.range(4200.0, 4700.0),
            rng.range(-800.0, 800.0),
            sy * rng.range(1500.0, 4000.0),
        ),
        _ => (
            sx * rng.range(2800.0, 3400.0),
            sy * rng.range(3800.0, 4400.0),
            sx * rng.range(1200.0, 3000.0),
            sy * rng.range(1200.0, 3000.0),
        ),
    };
    PhysState {
        pos: Vec3A::new(pos_x, pos_y, rng.range(93.0, 140.0)),
        rot_mat: random_rot(rng),
        vel: Vec3A::new(vel_x, vel_y, -rng.range(0.0, 1500.0)),
        ang_vel: random_vec(rng, Vec3A::splat(-5.0), Vec3A::splat(5.0)),
    }
}

fn goal_floor_edge_y(rng: &mut SplitMix) -> f32 {
    let side = if rng.below(2) == 0 { 1.0 } else { -1.0 };
    side * rng.range(5040.0, 5240.0)
}

fn ball_over_goal_floor_edge(rng: &mut SplitMix) -> PhysState {
    PhysState {
        pos: Vec3A::new(
            rng.range(-650.0, 650.0),
            goal_floor_edge_y(rng),
            rng.range(91.3, 93.0),
        ),
        rot_mat: random_rot(rng),
        vel: Vec3A::new(rng.range(-300.0, 300.0), rng.range(-700.0, 700.0), 0.0),
        ang_vel: random_vec(rng, Vec3A::splat(-3.0), Vec3A::splat(3.0)),
    }
}

fn random_wheel_normals(rng: &mut SplitMix) -> [Option<Vec3A>; 4] {
    std::array::from_fn(|_| {
        (rng.below(3) != 0).then(|| {
            Vec3A::new(
                rng.range(-0.6, 0.6),
                rng.range(-0.6, 0.6),
                rng.range(0.3, 1.0),
            )
            .normalize()
        })
    })
}

fn ffi_wheel_normals(normals: &[Option<Vec3A>; 4]) -> ffi::WorldWheelNormals {
    ffi::WorldWheelNormals {
        has_normal: normals.map(|n| n.is_some()),
        normal: normals.map(|n| to_ffi_vec(n.unwrap_or(Vec3A::ZERO))),
    }
}

fn heatseeker_ball(rng: &mut SplitMix, ball: &mut BallState) -> PhysState {
    let side: i8 = if rng.below(2) == 0 { 1 } else { -1 };
    let sy = f32::from(side);
    ball.hs_info.y_target_dir = side;
    ball.hs_info.cur_target_speed = rng.range(2900.0, 4600.0);
    ball.hs_info.time_since_hit = rng.range(0.0, 2.0);
    let (pos, vel) = if rng.below(2) == 0 {
        let sx = if rng.below(2) == 0 { 1.0 } else { -1.0 };
        (
            Vec3A::new(
                sx * rng.range(1100.0, 3000.0),
                sy * rng.range(4200.0, 4650.0),
                rng.range(200.0, 1400.0),
            ),
            Vec3A::new(
                rng.range(-600.0, 600.0),
                sy * rng.range(2000.0, 4000.0),
                rng.range(-300.0, 300.0),
            ),
        )
    } else {
        let yaw = rng.range(-std::f32::consts::PI, std::f32::consts::PI);
        let speed = rng.range(400.0, 3000.0);
        (
            Vec3A::new(
                rng.range(-3000.0, 3000.0),
                rng.range(-4000.0, 4000.0),
                rng.range(200.0, 1600.0),
            ),
            Vec3A::new(
                yaw.cos() * speed,
                yaw.sin() * speed,
                rng.range(-500.0, 500.0),
            ),
        )
    };
    PhysState {
        pos,
        rot_mat: random_rot(rng),
        vel,
        ang_vel: random_vec(rng, Vec3A::splat(-5.0), Vec3A::splat(5.0)),
    }
}

fn car_on_car_inertia_import(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: u32,
    rng: &mut SplitMix,
) -> Result<(), String> {
    let rot_mat = Mat3A::from_rotation_z(rng.range(-std::f32::consts::PI, std::f32::consts::PI));
    let ground = Vec3A::new(rng.range(-2000.0, 2000.0), rng.range(-3000.0, 3000.0), 17.0);
    let lift = Vec3A::new(
        rng.range(-20.0, 20.0),
        rng.range(-10.0, 10.0),
        rng.range(38.0, 50.0),
    );
    let placements = [
        (ground, Vec3A::ZERO),
        (
            ground + rot_mat * lift,
            Vec3A::new(0.0, 0.0, -rng.range(0.0, 300.0)),
        ),
    ];
    for (c, (pos, vel)) in placements.into_iter().enumerate() {
        let core = CarCore {
            phys: PhysState {
                pos,
                rot_mat,
                vel,
                ang_vel: Vec3A::ZERO,
            },
            ..CarCore::DEFAULT
        };
        arena.place_car(c, core);
        ours.set_car_state(i, c as u32, &ffi_core(&core))?;
    }
    for c in 0..placements.len() {
        let id = arena
            .car_body_id(c)
            .ok_or_else(|| "car on car needs two cars".to_string())?;
        let mut state = arena.body_state(id).map_err(|e| e.to_string())?;
        state.inv_inertia_tensor_world *= 1.125;
        expect_same_outcome(
            "car body state",
            arena.set_body_state(id, state),
            ours.set_body_state(i, id.index() as u32, &to_ffi_body_state(&state))?,
        )?;
    }
    Ok(())
}

fn car_slides_on_roof(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: usize,
    rng: &mut SplitMix,
) -> Result<(), String> {
    let yaw = rng.range(-std::f32::consts::PI, std::f32::consts::PI);
    let yaw_offset = if i % 2 == 0 {
        0.0
    } else {
        rng.range(-std::f32::consts::PI, std::f32::consts::PI)
    };
    let ground = Vec3A::new(rng.range(-2000.0, 2000.0), rng.range(-3000.0, 3000.0), 17.0);
    let bottom = Mat3A::from_rotation_z(yaw);
    let top = Mat3A::from_rotation_z(yaw + yaw_offset)
        * Mat3A::from_rotation_x(rng.range(-0.05, 0.05))
        * Mat3A::from_rotation_y(rng.range(-0.05, 0.05));
    let lift = Vec3A::new(
        rng.range(-80.0, 80.0),
        rng.range(-50.0, 50.0),
        rng.range(38.0, 41.0),
    );
    let heading = rng.range(-std::f32::consts::PI, std::f32::consts::PI);
    let speed = rng.range(0.0, 300.0);
    let slide = Vec3A::new(heading.cos() * speed, heading.sin() * speed, -20.0);
    let spin = Vec3A::new(0.0, 0.0, rng.range(-2.0, 2.0));
    let placements = [
        (ground, bottom, Vec3A::ZERO, Vec3A::ZERO),
        (ground + bottom * lift, top, slide, spin),
    ];
    for (c, (pos, rot_mat, vel, ang_vel)) in placements.into_iter().enumerate() {
        let core = CarCore {
            phys: PhysState {
                pos,
                rot_mat,
                vel,
                ang_vel,
            },
            ..CarCore::DEFAULT
        };
        arena.place_car(c, core);
        ours.set_car_state(i as u32, c as u32, &ffi_core(&core))?;
    }
    Ok(())
}

fn lift_ball_and_reseed(arena: &mut Arena, ours: &mut ffi::Batch, i: u32) -> Result<(), String> {
    let manifolds: Vec<ContactManifold> = arena.contact_manifolds().collect();
    let mut ball = *arena.get_ball_state();
    ball.phys.pos.z += 300.0;
    arena.set_ball_state(ball);
    let mut ours_ball = ours.snapshot(i)?.ball;
    ours_ball.phys = to_ffi_phys(&ball.phys);
    ours.set_ball_state(i, &ours_ball)?;
    if i % 2 == 1 {
        arena.refresh_collision_bounds();
        ours.refresh_collision_bounds(i)?;
    }
    set_manifolds_both("manifolds after a lift", arena, ours, i, &manifolds)
}

const SOCCAR_PLANE_BODIES: usize = 6;

fn edit_manifold_cache(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: u32,
    edit: ManifoldCacheEdit,
) -> Result<(), String> {
    let num_static = arena.ball_body_id().index();
    let manifolds: Vec<ContactManifold> = arena.contact_manifolds().collect();
    match edit {
        ManifoldCacheEdit::ResupplyStored => {
            set_manifolds_both("resupplied manifolds", arena, ours, i, &manifolds)
        }
        ManifoldCacheEdit::KeepDynamicPairs => {
            let dynamic: Vec<ContactManifold> = manifolds
                .into_iter()
                .filter(|m| m.body0.index() >= num_static && m.body1.index() >= num_static)
                .collect();
            arena.clear_persistent_manifolds();
            ours.clear_persistent_manifolds(i)?;
            set_manifolds_both("dynamic manifolds", arena, ours, i, &dynamic)
        }
        ManifoldCacheEdit::Clear => {
            arena.clear_persistent_manifolds();
            ours.clear_persistent_manifolds(i)
        }
        ManifoldCacheEdit::PreserveCheckpointOrder => {
            arena.preserve_checkpoint_contact_order();
            ours.preserve_checkpoint_contact_order(i)
        }
    }
}

fn reverse_manifolds(
    arena: &mut Arena,
    ours: &mut ffi::Batch,
    i: u32,
    reversal: ManifoldReversal,
) -> Result<(), String> {
    let car_bodies: Vec<BodyId> = (0..arena.num_cars())
        .filter_map(|c| arena.car_body_id(c))
        .collect();
    let num_meshes = arena.ball_body_id().index() - SOCCAR_PLANE_BODIES;
    let is_mesh = |body: BodyId| body.index() < num_meshes;
    let mut manifolds: Vec<ContactManifold> = arena.contact_manifolds().collect();
    for m in &mut manifolds {
        let car0 = car_bodies.contains(&m.body0);
        let car1 = car_bodies.contains(&m.body1);
        let reversed = match reversal {
            ManifoldReversal::CarCar => car0 && car1,
            ManifoldReversal::CarSoccarMesh => car0 && is_mesh(m.body1),
        };
        if !reversed {
            continue;
        }
        std::mem::swap(&mut m.body0, &mut m.body1);
        for p in &mut m.points {
            std::mem::swap(&mut p.local_point_a, &mut p.local_point_b);
            std::mem::swap(&mut p.pos_world_on_a, &mut p.pos_world_on_b);
            p.normal_world_on_b = -p.normal_world_on_b;
        }
    }
    arena.clear_persistent_manifolds();
    ours.clear_persistent_manifolds(i)?;
    set_manifolds_both("reversed manifolds", arena, ours, i, &manifolds)
}

struct ControlState {
    current: CarControls,
    hold: u32,
}

#[derive(Default)]
pub struct Coverage {
    pub goals: u64,
    pub ball_touches: u64,
    pub bumps: u64,
    pub demos: u64,
    pub pickups: u64,
    pub landings: u64,
}

impl Coverage {
    fn add(&mut self, c: &ffi::EventCounts) {
        self.goals += c.goal_scored as u64;
        for car in &c.cars {
            self.ball_touches += car.hit_ball as u64;
            self.bumps += car.bumps_dealt as u64;
            self.demos += car.demos_dealt as u64;
            self.pickups += car.boost_pickups as u64;
            self.landings += car.landed as u64;
        }
    }
}

pub struct Outcome {
    pub ticks: u64,
    pub comparisons: u64,
    pub coverage: Coverage,
}

fn respawn_height_uu(car_index: usize) -> Option<f32> {
    (car_index % 2 == 1).then_some(40.0 + 7.5 * car_index as f32)
}

fn custom_hitbox_growth_uu(car_index: usize) -> Option<f32> {
    (car_index % 4 == 2).then_some(1.5)
}

fn batch_desc(
    scenario: &Scenario,
    backend: &Backend,
    seeds: &[u64],
) -> Result<ffi::BatchDesc, String> {
    let mut mutators = MutatorConfig::new(scenario.game_mode);
    mutators.demo_mode = scenario.demo_mode;
    let mut cars = Vec::new();
    for (index, &(team, body)) in scenario.cars.iter().enumerate() {
        let mut config = ffi::car_body_config(body as u8)?;
        if let Some(height_uu) = respawn_height_uu(index) {
            config.has_respawn_height = true;
            config.respawn_height_uu = height_uu;
        }
        if let Some(growth_uu) = custom_hitbox_growth_uu(index) {
            config.hitbox_size.x += growth_uu;
        }
        if scenario.body_steering == BodySteering::StoredCurves {
            let (steer, powerslide) = stored_steering(index);
            config.steer_angle_curve = steer.map(|(x, y)| ffi::CurvePoint { x, y });
            config.powerslide_steer_angle_curve = powerslide.map(|(x, y)| ffi::CurvePoint { x, y });
        }
        cars.push(ffi::CarSpec {
            team: team as u8,
            config,
        });
    }
    Ok(ffi::BatchDesc {
        backend: backend.code(),
        game_mode: mode_code(scenario.game_mode),
        no_ball_rot: scenario.no_ball_rot,
        ball_rotation: scenario.ball_rotation as u8,
        mutators: to_ffi_mutators(&mutators),
        cars,
        rng_seeds: seeds.to_vec(),
        cpu_threads: 0,
        hybrid_cpu_arenas: match backend {
            Backend::Hybrid => seeds.len().div_ceil(2) as u32,
            Backend::Cpu | Backend::Cuda => 0,
        },
        layout: ffi::ArenaLayout::default(),
    })
}

fn config_cases() -> Vec<(&'static str, ArenaConfig)> {
    let soccar = |edit: fn(&mut ArenaConfig)| {
        let mut config = ArenaConfig::new(GameMode::Soccar);
        edit(&mut config);
        config
    };
    fn heavy(config: &mut ArenaConfig, max_aabb_len: f32) {
        config.mem_weight_mode = ArenaMemWeightMode::Heavy;
        config.max_aabb_len = max_aabb_len;
    }
    fn pad(pos: Vec3A) -> Option<Vec<BoostPadConfig>> {
        Some(vec![BoostPadConfig { pos, is_big: true }])
    }
    let mut void = ArenaConfig::new(GameMode::TheVoid);
    void.custom_boost_pads = Some(Vec::new());
    vec![
        ("default", soccar(|_| {})),
        ("nan_min_pos", soccar(|c| c.min_pos.x = f32::NAN)),
        ("infinite_max_pos", soccar(|c| c.max_pos.z = f32::INFINITY)),
        ("flat_bounds", soccar(|c| c.max_pos.y = c.min_pos.y)),
        ("zero_cell_size", soccar(|c| heavy(c, 0.0))),
        ("cells_below_limit", soccar(|c| heavy(c, 70.0))),
        ("cells_above_limit", soccar(|c| heavy(c, 60.0))),
        (
            "light_layout",
            soccar(|c| c.mem_weight_mode = ArenaMemWeightMode::Light),
        ),
        ("nan_gravity", soccar(|c| c.mutators.gravity.x = f32::NAN)),
        ("zero_car_mass", soccar(|c| c.mutators.car_mass = 0.0)),
        (
            "infinite_car_mass",
            soccar(|c| c.mutators.car_mass = f32::INFINITY),
        ),
        (
            "negative_ball_mass",
            soccar(|c| c.mutators.ball_mass = -30.0),
        ),
        (
            "nan_ball_radius",
            soccar(|c| c.mutators.ball_radius = f32::NAN),
        ),
        ("zero_ball_radius", soccar(|c| c.mutators.ball_radius = 0.0)),
        (
            "empty_custom_pads",
            soccar(|c| c.custom_boost_pads = Some(Vec::new())),
        ),
        (
            "nan_custom_pad",
            soccar(|c| c.custom_boost_pads = pad(Vec3A::new(0.0, f32::NAN, 70.0))),
        ),
        (
            "one_custom_pad",
            soccar(|c| c.custom_boost_pads = pad(Vec3A::new(0.0, 1000.0, 70.0))),
        ),
        ("void_empty_custom_pads", void),
    ]
}

fn check_config_errors(meshes: &ffi::MeshSet, backend: &Backend) -> Result<(), String> {
    for (name, config) in config_cases() {
        let desc = ffi::BatchDesc {
            backend: backend.code(),
            game_mode: mode_code(config.game_mode),
            no_ball_rot: false,
            ball_rotation: 0,
            mutators: to_ffi_mutators(&config.mutators),
            cars: Vec::new(),
            rng_seeds: vec![1],
            cpu_threads: 0,
            hybrid_cpu_arenas: match backend {
                Backend::Hybrid => 1,
                Backend::Cpu | Backend::Cuda => 0,
            },
            layout: ffi::ArenaLayout {
                mem_weight_mode: config.mem_weight_mode as u8,
                min_pos: to_ffi_vec(config.min_pos),
                max_pos: to_ffi_vec(config.max_pos),
                max_aabb_len: config.max_aabb_len,
                custom_pads: config.custom_boost_pads.as_ref().map(|pads| {
                    pads.iter()
                        .map(|pad| ffi::BoostPadConfig {
                            pos: to_ffi_vec(pad.pos),
                            is_big: pad.is_big,
                        })
                        .collect()
                }),
            },
        };
        let upstream = Arena::try_new_with_config(config).map(|_| ());
        let ours = ffi::Batch::new(meshes, &desc).map(|_| ());
        if upstream.is_ok() != ours.is_ok() {
            return Err(format!(
                "config case {name}: upstream {upstream:?}, ours {ours:?}"
            ));
        }
    }
    Ok(())
}

pub fn run(
    scenario: &Scenario,
    backend: &Backend,
    meshes: &ffi::MeshSet,
) -> Result<Outcome, String> {
    let mode = scenario.game_mode;
    let mut mutators = MutatorConfig::new(mode);
    mutators.demo_mode = scenario.demo_mode;
    let seeds: Vec<u64> = (0..scenario.arenas as u64)
        .map(|i| scenario.seed.wrapping_mul(0x1000_0000_01b3).wrapping_add(i))
        .collect();

    let mut upstream: Vec<Arena> = seeds
        .iter()
        .map(|&seed| {
            let config = ArenaConfig::new(mode)
                .with_mutators(mutators)
                .with_no_ball_rot(scenario.no_ball_rot)
                .with_ball_rotation(scenario.ball_rotation)
                .with_rng_seed(seed);
            let mut arena = Arena::new_with_config(config);
            for (index, &(team, body)) in scenario.cars.iter().enumerate() {
                let mut config = BODIES[body];
                if let Some(height_uu) = respawn_height_uu(index) {
                    config = config.with_respawn_height_uu(height_uu);
                }
                if let Some(growth_uu) = custom_hitbox_growth_uu(index) {
                    let mut size = config.hitbox_size();
                    size.x += growth_uu;
                    config = config.with_hitbox_size(size);
                }
                if scenario.body_steering == BodySteering::StoredCurves {
                    let (steer, powerslide) = stored_steering(index);
                    config = config
                        .with_steer_angle_curve(LinearPieceCurve::new(steer))
                        .with_powerslide_steer_angle_curve(LinearPieceCurve::new(powerslide));
                }
                arena.add_car(team, config);
            }
            arena
        })
        .collect();

    let mut ours = ffi::Batch::new(meshes, &batch_desc(scenario, backend, &seeds)?)?;

    let num_cars = scenario.cars.len();
    let num_pads = upstream[0].num_boost_pads();
    let has_tiles = mode == GameMode::Dropshot;
    let mut exported = ffi::Exported::new(scenario.arenas, num_cars, num_pads, has_tiles);
    let device_export = if backend.has_device_io() {
        Some(ffi::DeviceExport::new(scenario.arenas, num_cars, num_pads)?)
    } else {
        None
    };
    let mut device_controls = if backend.has_device_io() {
        Some(ffi::DeviceBuffer::new(
            scenario.arenas * num_cars.max(1) * std::mem::size_of::<ffi::CarControls>(),
        )?)
    } else {
        None
    };
    let mut check_exports = |upstream: &[Arena],
                             ours: &mut ffi::Batch,
                             tick: u32,
                             counts: Option<&[ffi::EventCounts]>|
     -> Result<(), String> {
        ours.export_host(&mut exported)?;
        check_export(upstream, &exported, num_cars, num_pads, counts)
            .map_err(|e| format!("host export after tick {tick}: {e}"))?;
        if let Some(device) = &device_export {
            ours.export_device(device, &mut exported)?;
            check_export(upstream, &exported, num_cars, num_pads, counts)
                .map_err(|e| format!("device export after tick {tick}: {e}"))?;
        }
        Ok(())
    };
    let mut rng = SplitMix::new(scenario.seed ^ 0x5eed_0fc0_ffee);
    let mut control_states: Vec<ControlState> = (0..scenario.arenas * num_cars)
        .map(|_| ControlState {
            current: CarControls::DEFAULT,
            hold: 0,
        })
        .collect();
    let mut comparisons = 0u64;

    let compare = |upstream: &[Arena],
                   ours: &mut ffi::Batch,
                   tick: u32,
                   label: &str,
                   counts: Option<&[ffi::EventCounts]>|
     -> Result<u64, String> {
        for (i, arena) in upstream.iter().enumerate() {
            if let Some(counts) = counts {
                check_counts(&counts[i], &ours.event_counts(i as u32)?).map_err(|e| {
                    format!("{label}: arena {i} after tick {tick}: event counts {e}")
                })?;
            }
            let expected = upstream_flat(arena);
            let snap = ours.snapshot(i as u32)?;
            if snap.scalars.error_flags != 0 {
                return Err(format!(
                    "{label}: arena {i} tick {tick}: capacity error flags 0x{:x}",
                    snap.scalars.error_flags
                ));
            }
            check_getters(ours, i as u32, &snap).map_err(|e| {
                format!("{label}: arena {i} tick {tick}: single getter mismatch {e}")
            })?;
            let actual = flatten(&mirror::snapshot(mode_code(mode), &snap));
            if let Some(diff) = first_difference(&expected, &actual) {
                return Err(format!(
                    "{label}: arena {i} after tick {tick}: first difference {diff}"
                ));
            }
            if scenario.physics_access {
                let expected = flatten(&upstream_physics_view(arena, num_cars)?);
                let actual = flatten(&mirror::physics_view(ours, i as u32, num_cars)?);
                if let Some(diff) = first_difference(&expected, &actual) {
                    return Err(format!(
                        "{label}: arena {i} after tick {tick}: physics access first difference {diff}"
                    ));
                }
            }
        }
        Ok(upstream.len() as u64)
    };

    for (i, arena) in upstream.iter_mut().enumerate() {
        arena.reset_to_random_kickoff(Some(seeds[i]));
        ours.reset_kickoff(i as u32, Some(seeds[i]))?;
    }
    comparisons += compare(&upstream, &mut ours, 0, "initial kickoff", None)?;
    check_exports(&upstream, &mut ours, 0, None)?;

    let mut coverage = Coverage::default();
    let mut step_compares = 0u64;
    let mut tick = 0u32;
    while tick < scenario.ticks {
        for &(at, action) in &scenario.actions {
            if at == tick {
                apply_action(
                    action,
                    scenario,
                    &mut Ctx {
                        upstream: &mut upstream,
                        ours: &mut ours,
                        rng: &mut rng,
                        seeds: &seeds,
                        meshes,
                        backend,
                    },
                    tick,
                )?;
                comparisons += compare(&upstream, &mut ours, tick, "after action", None)?;
                check_exports(&upstream, &mut ours, tick, None)?;
            }
        }
        let bulk_controls = scenario.ticks_per_step > 1;
        let mut all_controls = Vec::with_capacity(scenario.arenas * num_cars);
        for a in 0..scenario.arenas {
            for c in 0..num_cars {
                let controls = match &scenario.controls {
                    ControlSource::Idle => CarControls::DEFAULT,
                    ControlSource::BoostHeld => CarControls::DEFAULT.with_boost(true),
                    ControlSource::SupersonicJumps => {
                        let st = &mut control_states[a * num_cars + c];
                        if st.hold == 0 {
                            st.current = CarControls {
                                throttle: 1.0,
                                steer: rng.axis(1.0),
                                jump: rng.below(2) == 0,
                                boost: true,
                                ..CarControls::DEFAULT
                            };
                            st.hold = 1 + rng.below(8) as u32;
                        }
                        st.hold -= 1;
                        st.current
                    }
                    ControlSource::Random | ControlSource::Overdriven => {
                        let limit = match scenario.controls {
                            ControlSource::Overdriven => 3.0,
                            _ => 1.0,
                        };
                        let st = &mut control_states[a * num_cars + c];
                        if st.hold == 0 {
                            st.current = CarControls {
                                throttle: rng.axis(limit),
                                steer: rng.axis(limit),
                                pitch: rng.axis(limit),
                                yaw: rng.axis(limit),
                                roll: rng.axis(limit),
                                jump: rng.below(5) == 0,
                                boost: rng.below(3) == 0,
                                handbrake: rng.below(8) == 0,
                            };
                            st.hold = 1 + rng.below(40) as u32;
                        }
                        st.hold -= 1;
                        st.current
                    }
                    ControlSource::Recording(rec) => {
                        let row = &rec[(tick as usize + a * 977) % rec.len()];
                        row[c % row.len()]
                    }
                };
                upstream[a].set_car_controls(c, controls);
                if bulk_controls {
                    all_controls.push(to_ffi_controls(&controls));
                } else {
                    ours.set_controls(a as u32, c as u32, &to_ffi_controls(&controls))?;
                }
            }
        }
        if bulk_controls {
            match device_controls.as_mut() {
                Some(buffer) => {
                    buffer.upload(&all_controls)?;
                    ours.set_all_controls_device(buffer)?;
                }
                None => ours.set_all_controls(&all_controls)?,
            }
        }
        let next_action = scenario
            .actions
            .iter()
            .map(|&(at, _)| at)
            .filter(|&at| at > tick)
            .min()
            .unwrap_or(u32::MAX);
        let span = scenario
            .ticks_per_step
            .min(scenario.ticks - tick)
            .min(next_action - tick);
        let mut expected_counts = vec![ffi::EventCounts::default(); upstream.len()];
        for (arena, counts) in upstream.iter_mut().zip(expected_counts.iter_mut()) {
            for _ in 0..span {
                arena.step_tick();
                accumulate_counts(arena, counts);
            }
        }
        if scenario.ticks_per_step > 1 {
            ours.step_async(span)?;
            if backend.has_device_io() || (tick / scenario.ticks_per_step).is_multiple_of(2) {
                ours.sync()?;
            }
        } else {
            ours.step(span)?;
        }
        for counts in &expected_counts {
            coverage.add(counts);
        }
        let before = tick;
        tick += span;
        if tick / scenario.compare_every != before / scenario.compare_every
            || tick == scenario.ticks
        {
            comparisons += compare(&upstream, &mut ours, tick, "step", Some(&expected_counts))?;
            step_compares += 1;
            if step_compares.is_multiple_of(4) || tick == scenario.ticks {
                check_exports(&upstream, &mut ours, tick, Some(&expected_counts))?;
            }
        }
    }
    Ok(Outcome {
        ticks: scenario.ticks as u64 * scenario.arenas as u64,
        comparisons,
        coverage,
    })
}

fn check_export(
    upstream: &[Arena],
    ex: &ffi::Exported,
    num_cars: usize,
    num_pads: usize,
    counts: Option<&[ffi::EventCounts]>,
) -> Result<(), String> {
    for (i, arena) in upstream.iter().enumerate() {
        let info = &ex.infos[i];
        if info.tick_count != arena.tick_count()
            || info.rng_state != arena.rng.get_seed()
            || info.error_flags != 0
            || info.ball_scored != arena.is_ball_scored()
            || info.num_events as usize != arena.get_last_step_events().len()
        {
            return Err(format!("arena {i} info {info:?}"));
        }
        if flatten(arena.get_ball_state()) != mirror::ball_flat(&ex.balls[i]) {
            return Err(format!("arena {i} ball state"));
        }
        for c in 0..num_cars {
            if flatten(arena.get_car_state(c)) != mirror::car_flat(&ex.cars[i * num_cars + c]) {
                return Err(format!("arena {i} car {c} state"));
            }
        }
        for p in 0..num_pads {
            let up = arena.get_boost_pad_state(p);
            let pad = &ex.pads[i * num_pads + p];
            let touching: Vec<usize> = pad.touching[..pad.num_touching as usize]
                .iter()
                .map(|&t| t as usize)
                .collect();
            if up.cooldown.to_bits() != pad.cooldown.to_bits() || up.touching_car_idxs != touching {
                return Err(format!("arena {i} pad {p} state"));
            }
        }
        if !ex.tiles.is_empty() {
            let up = arena.get_tile_states();
            for team in 0..2 {
                for t in 0..70 {
                    if up.states[team][t] as u8 != ex.tiles[i].states[team][t] {
                        return Err(format!("arena {i} tile {team}/{t}"));
                    }
                }
            }
        }
        if let Some(counts) = counts {
            check_counts(&counts[i], &ex.counts[i])
                .map_err(|e| format!("arena {i} event counts {e}"))?;
        }
    }
    Ok(())
}

fn check_getters(
    ours: &mut ffi::Batch,
    arena: u32,
    snap: &ffi::ArenaSnapshot,
) -> Result<(), String> {
    if mirror::ball_flat(&ours.ball_state(arena)?) != mirror::ball_flat(&snap.ball) {
        return Err("ball state".into());
    }
    for (c, car) in snap.cars.iter().enumerate() {
        if mirror::car_flat(&ours.car_state(arena, c as u32)?) != mirror::car_flat(car) {
            return Err(format!("car {c} state"));
        }
    }
    let spot = if snap.pads.is_empty() {
        None
    } else {
        Some((snap.scalars.tick_count as usize + arena as usize) % snap.pads.len())
    };
    for (p, pad) in snap
        .pads
        .iter()
        .enumerate()
        .filter(|&(p, _)| Some(p) == spot)
    {
        let (cooldown, touching) = ours.pad_state(arena, p as u32)?;
        if cooldown.to_bits() != pad.cooldown.to_bits()
            || touching[..] != pad.touching[..pad.num_touching as usize]
        {
            return Err(format!("pad {p} state"));
        }
    }
    if snap.scalars.has_tiles && ours.tile_states(arena)?.states != snap.tiles.states {
        return Err("tile states".into());
    }
    Ok(())
}

fn accumulate_counts(arena: &Arena, expected: &mut ffi::EventCounts) {
    for event in arena.get_last_step_events() {
        match event {
            ArenaEvent::BallHitWorld(_) => expected.ball_hit_world += 1,
            ArenaEvent::CarHitBall(e) => {
                let car = &mut expected.cars[e.car_idx];
                car.hit_ball += 1;
                car.last_hit_ball_tick = arena.tick_count() - 1;
            }
            ArenaEvent::CarHitCar(e) => {
                if e.is_demo {
                    expected.cars[e.bumper_car_idx].demos_dealt += 1;
                    expected.cars[e.victim_car_idx].demos_received += 1;
                } else {
                    expected.cars[e.bumper_car_idx].bumps_dealt += 1;
                    expected.cars[e.victim_car_idx].bumps_received += 1;
                }
            }
            ArenaEvent::CarHitWorld(e) => expected.cars[e.car_idx].hit_world += 1,
            ArenaEvent::CarPickupBoost(e) => expected.cars[e.car_idx].boost_pickups += 1,
            ArenaEvent::CarLanded(e) => expected.cars[e.car_idx].landed += 1,
        }
    }
    if !expected.goal_scored && arena.is_ball_scored() {
        expected.goal_scored = true;
        expected.goal_tick = arena.tick_count();
    }
}

fn check_counts(expected: &ffi::EventCounts, got: &ffi::EventCounts) -> Result<(), String> {
    let same_cars = (0..8).all(|c| {
        let (a, b) = (&expected.cars[c], &got.cars[c]);
        a.hit_ball == b.hit_ball
            && a.hit_world == b.hit_world
            && a.bumps_dealt == b.bumps_dealt
            && a.demos_dealt == b.demos_dealt
            && a.bumps_received == b.bumps_received
            && a.demos_received == b.demos_received
            && a.boost_pickups == b.boost_pickups
            && a.landed == b.landed
            && a.last_hit_ball_tick == b.last_hit_ball_tick
    });
    let goal_ok = expected.goal_scored == got.goal_scored
        && (!expected.goal_scored || expected.goal_tick == got.goal_tick);
    if expected.ball_hit_world != got.ball_hit_world || !same_cars || !goal_ok {
        return Err(format!("expected {expected:?}, got {got:?}"));
    }
    Ok(())
}

fn ffi_core(core: &CarCore) -> ffi::CarCore {
    ffi::CarCore {
        phys: to_ffi_phys(&core.phys),
        controls: to_ffi_controls(&core.controls),
        has_jumped: core.has_jumped,
        has_double_jumped: core.has_double_jumped,
        has_flipped: core.has_flipped,
        flip_rel_torque: to_ffi_vec(core.flip_rel_torque),
        jump_ticks: core.jump_ticks,
        flip_time: core.flip_time,
        is_flipping: core.is_flipping,
        is_jumping: core.is_jumping,
        jump_hold_broken: core.jump_hold_broken,
        air_time_since_jump: core.air_time_since_jump,
        boost: core.boost,
        is_auto_flipping: core.is_auto_flipping,
        auto_flip_timer: core.auto_flip_timer,
        auto_flip_torque_scale: core.auto_flip_torque_scale,
        bump_cooldown_timer: core.bump_cooldown_timer,
        has_bump_cooldown_victim: core.bump_cooldown_victim.is_some(),
        bump_cooldown_victim: core.bump_cooldown_victim.unwrap_or(0) as u32,
        has_last_extra_hit_tick: core.last_extra_hit_tick.is_some(),
        last_extra_hit_tick: core.last_extra_hit_tick.unwrap_or(0),
        is_demoed: core.is_demoed,
        demo_respawn_timer: core.demo_respawn_timer,
    }
}

struct Ctx<'a> {
    upstream: &'a mut [Arena],
    ours: &'a mut ffi::Batch,
    rng: &'a mut SplitMix,
    seeds: &'a [u64],
    meshes: &'a ffi::MeshSet,
    backend: &'a Backend,
}

fn apply_action(
    action: Action,
    scenario: &Scenario,
    ctx: &mut Ctx,
    tick: u32,
) -> Result<(), String> {
    let mode = scenario.game_mode;
    let upstream = &mut *ctx.upstream;
    let ours = &mut *ctx.ours;
    let rng = &mut *ctx.rng;
    let seeds = ctx.seeds;
    let n = upstream.len();
    match action {
        Action::KickoffSeeded => {
            for i in 0..n {
                let seed = seeds[i] ^ tick as u64;
                upstream[i].reset_to_random_kickoff(Some(seed));
                ours.reset_kickoff(i as u32, Some(seed))?;
            }
        }
        Action::KickoffUnseeded => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                arena.reset_to_random_kickoff(None);
                ours.reset_kickoff(i as u32, None)?;
            }
        }
        Action::RandomBall
        | Action::BallIntoFloor
        | Action::BallIntoWalls
        | Action::BallOverGoalFloorEdge
        | Action::HeatseekerBall => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let mut ball = BallState::DEFAULT;
                ball.phys = match action {
                    Action::BallIntoFloor => ball_into_floor(rng),
                    Action::BallIntoWalls => ball_into_walls(rng),
                    Action::BallOverGoalFloorEdge => ball_over_goal_floor_edge(rng),
                    Action::HeatseekerBall => heatseeker_ball(rng, &mut ball),
                    _ => random_phys(rng, mode),
                };
                arena.set_ball_state(ball);
                let mut ours_ball = ours.snapshot(i as u32)?.ball;
                ours_ball.phys = to_ffi_phys(&ball.phys);
                ours_ball.hs_info = ffi::HeatseekerInfo {
                    y_target_dir: ball.hs_info.y_target_dir,
                    cur_target_speed: ball.hs_info.cur_target_speed,
                    time_since_hit: ball.hs_info.time_since_hit,
                };
                ours_ball.ds_info = ffi::DropshotInfo {
                    charge_level: ball.ds_info.charge_level,
                    accumulated_hit_force: ball.ds_info.accumulated_hit_force,
                    y_target_dir: ball.ds_info.y_target_dir,
                    has_last_damage_tick: ball.ds_info.last_damage_tick.is_some(),
                    last_damage_tick: ball.ds_info.last_damage_tick.unwrap_or(0),
                };
                ours_ball.tick_count_since_kickoff = ball.tick_count_since_kickoff;
                ours_ball.activation_state = ball.activation_state as u8;
                ours_ball.deactivation_time = ball.deactivation_time;
                ours.set_ball_state(i as u32, &ours_ball)?;
            }
        }
        Action::RandomCars => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                for c in 0..scenario.cars.len() {
                    let phys = random_phys(rng, mode);
                    let boost = rng.range(0.0, 100.0);
                    let core = CarCore {
                        phys,
                        boost,
                        ..CarCore::DEFAULT
                    };
                    arena.place_car(c, core);
                    ours.set_car_state(i as u32, c as u32, &ffi_core(&core))?;
                }
            }
        }
        Action::TransplantCars => {
            let up_states: Vec<Vec<rocketsim::CarState>> = upstream
                .iter()
                .map(|a| {
                    (0..scenario.cars.len())
                        .map(|c| *a.get_car_state(c))
                        .collect()
                })
                .collect();
            let mut our_states = Vec::new();
            for i in 0..n {
                our_states.push(ours.snapshot(i as u32)?.cars);
            }
            for (i, arena) in upstream.iter_mut().enumerate() {
                let src = (i + 1) % n;
                for c in 0..scenario.cars.len() {
                    arena.seed_car_state(c, up_states[src][c]);
                    ours.set_car_state_full(i as u32, c as u32, &our_states[src][c])?;
                }
            }
        }
        Action::CloneArena => {
            if n >= 2 {
                for i in (0..n).step_by(2) {
                    let dst = (i + 1) % n;
                    upstream[dst] = upstream[i].clone();
                    ours.copy_from(None, &[i as u32], &[dst as u32])?;
                }
            }
        }
        Action::Mutators(change) => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let mut m = *arena.mutator_config();
                match change {
                    MutatorChange::Gravity => {
                        m.gravity =
                            Vec3A::new(rng.range(-200.0, 200.0), 0.0, rng.range(-1300.0, -200.0))
                    }
                    MutatorChange::CarMass => m.car_mass = rng.range(120.0, 260.0),
                    MutatorChange::BallGeometry => {
                        m.ball_radius = rng.range(80.0, 160.0);
                        m.ball_mass = rng.range(20.0, 60.0);
                        m.ball_drag = rng.range(0.0, 0.1);
                    }
                    MutatorChange::BoostAndPads => {
                        m.boost_pad_amount_small = rng.range(5.0, 40.0);
                        m.boost_pad_cooldown_big = rng.range(2.0, 12.0);
                        m.boost_used_per_second = rng.range(10.0, 60.0);
                        m.boost_accel_air = rng.range(500.0, 1500.0);
                    }
                    MutatorChange::RespawnDelay => m.respawn_delay = rng.range(0.02, 0.25),
                    MutatorChange::Mixed => {
                        m.jump_accel = rng.range(1000.0, 2000.0);
                        m.bump_force_scale = rng.range(0.5, 3.0);
                        m.ball_hit_extra_force_scale = rng.range(0.5, 2.0);
                        m.unlimited_flips = rng.below(2) == 0;
                        m.unlimited_double_jumps = rng.below(2) == 0;
                        m.recharge_boost_enabled = rng.below(2) == 0;
                        m.respawn_delay = rng.range(0.5, 4.0);
                    }
                }
                arena.set_mutator_config(m);
                ours.set_mutators(i as u32, &to_ffi_mutators(&m))?;
            }
        }
        Action::PadStates => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let num_pads = arena.num_boost_pads();
                for p in 0..num_pads {
                    let cooldown = if rng.below(3) == 0 {
                        0.0
                    } else {
                        rng.range(0.0, 10.0)
                    };
                    let touching: Vec<usize> = (0..scenario.cars.len())
                        .filter(|_| rng.below(6) == 0)
                        .collect();
                    arena.set_boost_pad_state(
                        p,
                        BoostPadState {
                            touching_car_idxs: touching.clone(),
                            cooldown,
                        },
                    );
                    let t32: Vec<u32> = touching.iter().map(|&t| t as u32).collect();
                    ours.set_pad_state(i as u32, p as u32, cooldown, &t32)?;
                }
            }
        }
        Action::CarsCollide => {
            let num_cars = scenario.cars.len();
            let half = num_cars.div_ceil(2);
            for (i, arena) in upstream.iter_mut().enumerate() {
                for c in 0..num_cars {
                    let (pair, side) = if c < half { (c, 0) } else { (c - half, 1) };
                    let dir = if side == 0 { 1.0 } else { -1.0 };
                    let yaw = if side == 0 {
                        std::f32::consts::FRAC_PI_2
                    } else {
                        -std::f32::consts::FRAC_PI_2
                    };
                    let airborne = (i + pair) % 3 == 2;
                    let phys = PhysState {
                        pos: Vec3A::new(
                            -1600.0 + pair as f32 * 800.0 + rng.range(-40.0, 40.0),
                            -dir * rng.range(250.0, 500.0),
                            if airborne { 300.0 } else { 17.0 },
                        ),
                        rot_mat: Mat3A::from_rotation_z(yaw),
                        vel: Vec3A::new(0.0, dir * rng.range(1400.0, 2290.0), 0.0),
                        ang_vel: Vec3A::ZERO,
                    };
                    let core = CarCore {
                        phys,
                        boost: 100.0,
                        controls: CarControls {
                            throttle: 1.0,
                            boost: true,
                            ..CarControls::DEFAULT
                        },
                        ..CarCore::DEFAULT
                    };
                    arena.place_car(c, core);
                    ours.set_car_state(i as u32, c as u32, &ffi_core(&core))?;
                }
            }
        }
        Action::JumpFlags(path) => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let our_cars = ours.snapshot(i as u32)?.cars;
                for (c, &our_state) in our_cars.iter().enumerate().take(scenario.cars.len()) {
                    let (has_jumped, has_double_jumped, has_flipped) = match rng.below(3) {
                        0 => (true, false, false),
                        1 => (false, false, true),
                        _ => (false, true, false),
                    };
                    let up = *arena.get_car_state(c);
                    match path {
                        CarStatePath::Core => {
                            let core = CarCore {
                                phys: up.phys,
                                boost: up.boost,
                                has_jumped,
                                has_double_jumped,
                                has_flipped,
                                is_jumping: false,
                                jump_ticks: rng.below(4) as u32,
                                ..CarCore::DEFAULT
                            };
                            arena.place_car(c, core);
                            ours.set_car_state(i as u32, c as u32, &ffi_core(&core))?;
                            arena.refresh_car_contacts(c);
                            ours.refresh_car_contacts(i as u32, c as u32)?;
                        }
                        CarStatePath::Full => {
                            let jump_ticks = rng.below(16) as u32;
                            let mut up = up;
                            up.has_jumped = has_jumped;
                            up.has_double_jumped = has_double_jumped;
                            up.has_flipped = has_flipped;
                            up.is_jumping = false;
                            up.jump_ticks = jump_ticks;
                            let mut our = our_state;
                            our.has_jumped = has_jumped;
                            our.has_double_jumped = has_double_jumped;
                            our.has_flipped = has_flipped;
                            our.is_jumping = false;
                            our.jump_ticks = jump_ticks;
                            arena.seed_car_state(c, up);
                            ours.set_car_state_full(i as u32, c as u32, &our)?;
                        }
                    }
                }
            }
        }
        Action::ReseedCars => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let our_cars = ours.snapshot(i as u32)?.cars;
                for (c, our_state) in our_cars.iter().enumerate().take(scenario.cars.len()) {
                    let up = *arena.get_car_state(c);
                    arena.seed_car_state(c, up);
                    ours.set_car_state_full(i as u32, c as u32, our_state)?;
                }
            }
        }
        Action::PadApproach => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let small: Vec<Vec3A> = (0..arena.num_boost_pads())
                    .map(|p| *arena.get_boost_pad_config(p))
                    .filter(|cfg| !cfg.is_big)
                    .map(|cfg| cfg.pos)
                    .collect();
                let first = rng.below(small.len() as u64) as usize;
                let second = (first + 1 + rng.below(small.len() as u64 - 1) as usize) % small.len();
                let placements = [
                    (small[first], CYL_RAD_SMALL - 40.0, -150.0),
                    (small[second], CYL_RAD_SMALL + 3.0, 0.0),
                ];
                for (c, (pad, offset, speed)) in placements.into_iter().enumerate() {
                    let rot_mat = Mat3A::from_rotation_z(
                        rng.range(-std::f32::consts::PI, std::f32::consts::PI),
                    );
                    let out = rot_mat.x_axis;
                    let phys = PhysState {
                        pos: Vec3A::new(pad.x + out.x * offset, pad.y + out.y * offset, 17.0),
                        rot_mat,
                        vel: out * speed,
                        ang_vel: Vec3A::ZERO,
                    };
                    let core = CarCore::grounded(phys, 0.0);
                    arena.place_car(c, core);
                    ours.set_car_state(i as u32, c as u32, &ffi_core(&core))?;
                }
            }
        }
        Action::PadKick => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let mut up = *arena.get_car_state(1);
                let mut our = ours.snapshot(i as u32)?.cars[1];
                let vel = up.phys.rot_mat.x_axis * 1200.0;
                up.phys.vel = vel;
                our.phys.vel = to_ffi_vec(vel);
                arena.seed_car_state(1, up);
                ours.set_car_state_full(i as u32, 1, &our)?;
            }
        }
        Action::PadDue(step) => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                pad_due_step(arena, ours, i, step, rng)?;
            }
        }
        Action::CarSlidesOnRoof => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                car_slides_on_roof(arena, ours, i, rng)?;
            }
        }
        Action::ReverseManifolds(reversal) => {
            for (i, arena) in upstream.iter_mut().enumerate().filter(|(i, _)| i % 2 == 1) {
                reverse_manifolds(arena, ours, i as u32, reversal)?;
            }
        }
        Action::EditManifoldCache(edit) => {
            for (i, arena) in upstream.iter_mut().enumerate().filter(|(i, _)| i % 2 == 1) {
                edit_manifold_cache(arena, ours, i as u32, edit)?;
            }
        }
        Action::CarOnCarInertiaImport => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                car_on_car_inertia_import(arena, ours, i as u32, rng)
                    .map_err(|e| format!("car on car, arena {i} at tick {tick}: {e}"))?;
            }
        }
        Action::BallOnFloor => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let mut ball = *arena.get_ball_state();
                ball.phys = PhysState {
                    pos: Vec3A::new(rng.range(-3000.0, 3000.0), rng.range(-4000.0, 4000.0), 92.0),
                    rot_mat: Mat3A::IDENTITY,
                    vel: Vec3A::ZERO,
                    ang_vel: Vec3A::ZERO,
                };
                arena.set_ball_state(ball);
                let mut ours_ball = ours.snapshot(i as u32)?.ball;
                ours_ball.phys = to_ffi_phys(&ball.phys);
                ours.set_ball_state(i as u32, &ours_ball)?;
            }
        }
        Action::BallOnRoof => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let rot_mat =
                    Mat3A::from_rotation_z(rng.range(-std::f32::consts::PI, std::f32::consts::PI));
                let ground =
                    Vec3A::new(rng.range(-2000.0, 2000.0), rng.range(-3000.0, 3000.0), 17.0);
                let phys = PhysState {
                    pos: ground,
                    rot_mat,
                    vel: Vec3A::ZERO,
                    ang_vel: Vec3A::ZERO,
                };
                let core = CarCore::grounded(phys, 0.0);
                arena.place_car(0, core);
                ours.set_car_state(i as u32, 0, &ffi_core(&core))?;
                let mut ball = *arena.get_ball_state();
                ball.phys = PhysState {
                    pos: ground
                        + Vec3A::new(
                            rng.range(-12.0, 12.0),
                            rng.range(-12.0, 12.0),
                            rng.range(142.0, 160.0),
                        ),
                    rot_mat: Mat3A::IDENTITY,
                    vel: Vec3A::new(0.0, 0.0, -rng.range(0.0, 120.0)),
                    ang_vel: Vec3A::ZERO,
                };
                arena.set_ball_state(ball);
                let mut ours_ball = ours.snapshot(i as u32)?.ball;
                ours_ball.phys = to_ffi_phys(&ball.phys);
                ours.set_ball_state(i as u32, &ours_ball)?;
                arena.wake_ball();
                ours.wake_ball(i as u32)?;
            }
        }
        Action::CarUnderCeiling => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let phys = PhysState {
                    pos: Vec3A::new(
                        rng.range(-3000.0, 3000.0),
                        rng.range(-4000.0, 4000.0),
                        2048.0 - rng.range(18.0, 28.0),
                    ),
                    rot_mat: Mat3A::from_rotation_z(
                        rng.range(-std::f32::consts::PI, std::f32::consts::PI),
                    ) * Mat3A::from_rotation_x(std::f32::consts::PI),
                    vel: Vec3A::new(0.0, 0.0, rng.range(0.0, 300.0)),
                    ang_vel: Vec3A::ZERO,
                };
                let core = CarCore {
                    phys,
                    ..CarCore::DEFAULT
                };
                arena.place_car(0, core);
                ours.set_car_state(i as u32, 0, &ffi_core(&core))?;
            }
        }
        Action::LiftBallAndReseed => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                lift_ball_and_reseed(arena, ours, i as u32)?;
            }
        }
        Action::ConfigErrors => check_config_errors(ctx.meshes, ctx.backend)?,
        Action::HeatseekerCarOnBall => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let side: i8 = if rng.below(2) == 0 { 1 } else { -1 };
                let mut ball = *arena.get_ball_state();
                ball.hs_info.y_target_dir = side;
                ball.hs_info.cur_target_speed = rng.range(2900.0, 4600.0);
                ball.hs_info.time_since_hit = rng.range(0.0, 2.0);
                let ball_pos = Vec3A::new(
                    rng.range(-2500.0, 2500.0),
                    rng.range(-3000.0, 3000.0),
                    rng.range(300.0, 900.0),
                );
                let ball_vel = Vec3A::new(
                    rng.range(-400.0, 400.0),
                    rng.range(-400.0, 400.0),
                    rng.range(-50.0, 50.0),
                );
                ball.phys = PhysState {
                    pos: ball_pos,
                    rot_mat: Mat3A::IDENTITY,
                    vel: ball_vel,
                    ang_vel: Vec3A::ZERO,
                };
                arena.set_ball_state(ball);
                let mut ours_ball = ours.snapshot(i as u32)?.ball;
                ours_ball.phys = to_ffi_phys(&ball.phys);
                ours_ball.hs_info = ffi::HeatseekerInfo {
                    y_target_dir: ball.hs_info.y_target_dir,
                    cur_target_speed: ball.hs_info.cur_target_speed,
                    time_since_hit: ball.hs_info.time_since_hit,
                };
                ours.set_ball_state(i as u32, &ours_ball)?;
                let phys = PhysState {
                    pos: ball_pos
                        + Vec3A::new(
                            rng.range(-25.0, 25.0),
                            rng.range(-25.0, 25.0),
                            rng.range(91.0, 103.0),
                        ),
                    rot_mat: Mat3A::from_rotation_z(
                        rng.range(-std::f32::consts::PI, std::f32::consts::PI),
                    ),
                    vel: ball_vel,
                    ang_vel: Vec3A::ZERO,
                };
                let core = CarCore {
                    phys,
                    ..CarCore::DEFAULT
                };
                arena.place_car(0, core);
                ours.set_car_state(i as u32, 0, &ffi_core(&core))?;
            }
        }
        Action::FlipClockImports => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let a = i as u32;
                for c in 0..scenario.cars.len() {
                    let (is_flipping, has_flipped) = match rng.below(3) {
                        0 => (true, false),
                        1 => (false, true),
                        _ => continue,
                    };
                    let mut up = *arena.get_car_state(c);
                    up.is_flipping = is_flipping;
                    up.has_flipped = has_flipped;
                    up.flip_time = 0.0;
                    let mut our = ours.snapshot(a)?.cars[c];
                    our.is_flipping = is_flipping;
                    our.has_flipped = has_flipped;
                    our.flip_time = 0.0;
                    arena.seed_car_state(c, up);
                    ours.set_car_state_full(a, c as u32, &our)?;
                }
            }
        }
        Action::ExtraHitSeeds => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let a = i as u32;
                match rng.below(4) {
                    0 => {
                        arena.seed_car_previous_extra_hit(0);
                        ours.seed_car_previous_extra_hit(a, 0)?;
                    }
                    1 => {
                        arena.seed_car_previous_extra_hit(0);
                        ours.seed_car_previous_extra_hit(a, 0)?;
                        let up = *arena.get_car_state(0);
                        arena.seed_car_state(0, up);
                        let our = ours.snapshot(a)?.cars[0];
                        ours.set_car_state_full(a, 0, &our)?;
                    }
                    2 => {
                        let ahead = arena.tick_count() + 1 + rng.below(4);
                        let mut up = *arena.get_car_state(0);
                        up.last_extra_hit_tick = Some(ahead);
                        let mut our = ours.snapshot(a)?.cars[0];
                        our.has_last_extra_hit_tick = true;
                        our.last_extra_hit_tick = ahead;
                        arena.seed_car_state(0, up);
                        ours.set_car_state_full(a, 0, &our)?;
                    }
                    _ => {}
                }
            }
        }
        Action::WheelSeeds => {
            let mut non_finite = ffi_wheel_normals(&[None; 4]);
            non_finite.has_normal[0] = true;
            non_finite.normal[0].x = f32::NAN;
            if ours.seed_car_world_wheel_normals(0, 0, &non_finite).is_ok() {
                return Err("a non-finite world wheel normal was accepted".into());
            }
            for (i, arena) in upstream.iter_mut().enumerate() {
                let a = i as u32;
                for c in 0..scenario.cars.len() {
                    let car = c as u32;
                    let choice = rng.below(12);
                    let normals = match choice {
                        2 => [None; 4],
                        3 => [Some(Vec3A::X), Some(-Vec3A::X), None, None],
                        _ => random_wheel_normals(rng),
                    };
                    if choice == 4 {
                        arena.respawn_car(c);
                        ours.respawn_car(a, car)?;
                        arena.refresh_car_sticky_gate(c);
                        ours.refresh_car_sticky_gate(a, car)?;
                        continue;
                    }
                    if choice == 10 {
                        arena.respawn_car(c);
                        ours.respawn_car(a, car)?;
                        let mut up = *arena.get_car_state(c);
                        up.phys.pos.z = 17.0;
                        arena.seed_car_state(c, up);
                        let mut our = ours.snapshot(a)?.cars[c];
                        our.phys.pos.z = 17.0;
                        ours.set_car_state_full(a, car, &our)?;
                    }
                    arena.seed_car_world_wheel_normals(c, normals);
                    ours.seed_car_world_wheel_normals(a, car, &ffi_wheel_normals(&normals))?;
                    match choice {
                        5 => {
                            let up = *arena.get_car_state(c);
                            arena.seed_car_state(c, up);
                            let our = ours.snapshot(a)?.cars[c];
                            ours.set_car_state_full(a, car, &our)?;
                        }
                        6 => {
                            arena.refresh_car_contact_state(c);
                            ours.refresh_car_contact_state(a, car)?;
                        }
                        7 => {
                            arena.refresh_car_contacts(c);
                            ours.refresh_car_contacts(a, car)?;
                        }
                        8 => {
                            arena.reset_car_transient_contacts(c);
                            ours.reset_car_transient_contacts(a, car)?;
                        }
                        9 => {
                            arena.demolish_car(c);
                            ours.demolish_car(a, car)?;
                        }
                        11 => {
                            arena.refresh_car_sticky_gate(c);
                            ours.refresh_car_sticky_gate(a, car)?;
                        }
                        _ => {}
                    }
                }
            }
        }
        Action::CarsOnRoof => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                for c in 0..scenario.cars.len() {
                    let yaw = rng.range(-std::f32::consts::PI, std::f32::consts::PI);
                    let roll = std::f32::consts::PI + rng.range(-0.2, 0.2);
                    let phys = PhysState {
                        pos: Vec3A::new(
                            -1500.0 + c as f32 * 400.0 + rng.range(-40.0, 40.0),
                            rng.range(-2000.0, 2000.0),
                            40.0,
                        ),
                        rot_mat: Mat3A::from_rotation_z(yaw) * Mat3A::from_rotation_x(roll),
                        vel: Vec3A::ZERO,
                        ang_vel: Vec3A::ZERO,
                    };
                    let core = CarCore {
                        phys,
                        boost: 30.0,
                        ..CarCore::DEFAULT
                    };
                    arena.place_car(c, core);
                    ours.set_car_state(i as u32, c as u32, &ffi_core(&core))?;
                }
            }
        }
        Action::CarsOnSideWalls => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                for c in 0..scenario.cars.len() {
                    let side = if (c + i) % 2 == 0 { 1.0 } else { -1.0 };
                    let yaw = rng.range(-std::f32::consts::PI, std::f32::consts::PI);
                    let rot_mat = Mat3A::from_rotation_y(-side * std::f32::consts::FRAC_PI_2)
                        * Mat3A::from_rotation_z(yaw);
                    let phys = PhysState {
                        pos: Vec3A::new(
                            side * rng.range(4070.0, 4080.0),
                            rng.range(-2500.0, 2500.0),
                            rng.range(300.0, 1600.0),
                        ),
                        rot_mat,
                        vel: rot_mat * Vec3A::new(rng.range(400.0, 1400.0), 0.0, -100.0),
                        ang_vel: Vec3A::ZERO,
                    };
                    let core = CarCore {
                        phys,
                        boost: 50.0,
                        ..CarCore::DEFAULT
                    };
                    arena.place_car(c, core);
                    ours.set_car_state(i as u32, c as u32, &ffi_core(&core))?;
                }
            }
        }
        Action::CarsIntoGoalBacks => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                for c in 0..scenario.cars.len() {
                    let side = if (c + i) % 2 == 0 { 1.0 } else { -1.0 };
                    let yaw = side * std::f32::consts::FRAC_PI_2 + rng.range(-0.8, 0.8);
                    let rot_mat =
                        Mat3A::from_rotation_z(yaw) * Mat3A::from_rotation_x(rng.range(-0.3, 0.3));
                    let phys = PhysState {
                        pos: Vec3A::new(
                            rng.range(-80.0, 80.0),
                            side * rng.range(5650.0, 5900.0),
                            rng.range(20.0, 500.0),
                        ),
                        rot_mat,
                        vel: rot_mat * Vec3A::new(rng.range(300.0, 1800.0), 0.0, 0.0),
                        ang_vel: Vec3A::ZERO,
                    };
                    let core = CarCore {
                        phys,
                        boost: 50.0,
                        ..CarCore::DEFAULT
                    };
                    arena.place_car(c, core);
                    ours.set_car_state(i as u32, c as u32, &ffi_core(&core))?;
                }
            }
        }
        Action::RestoreBroadphaseBounds => {
            for (i, arena) in upstream.iter_mut().enumerate().filter(|(i, _)| i % 2 == 1) {
                restore_padded_bounds(arena, ours, i as u32, rng)?;
            }
        }
        Action::CarsAtMaxSpeed => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                for c in 0..scenario.cars.len() {
                    let rot_mat = Mat3A::from_rotation_z(
                        rng.range(-std::f32::consts::PI, std::f32::consts::PI),
                    );
                    let phys = PhysState {
                        pos: Vec3A::new(
                            rng.range(-2500.0, 2500.0),
                            rng.range(-3500.0, 3500.0),
                            17.0,
                        ),
                        rot_mat,
                        vel: rot_mat * Vec3A::new(rng.range(2250.0, 2300.0), 0.0, 0.0),
                        ang_vel: Vec3A::ZERO,
                    };
                    let core = CarCore::grounded(phys, 100.0);
                    arena.place_car(c, core);
                    ours.set_car_state(i as u32, c as u32, &ffi_core(&core))?;
                }
            }
        }
        Action::SeedHeldJumps => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let our_cars = ours.snapshot(i as u32)?.cars;
                for (c, &our_state) in our_cars.iter().enumerate().take(scenario.cars.len()) {
                    let jump_ticks = rng.below(24) as u32;
                    let mut up = *arena.get_car_state(c);
                    up.has_jumped = true;
                    up.is_jumping = true;
                    up.jump_hold_broken = false;
                    up.jump_ticks = jump_ticks;
                    let mut our = our_state;
                    our.has_jumped = true;
                    our.is_jumping = true;
                    our.jump_hold_broken = false;
                    our.jump_ticks = jump_ticks;
                    arena.seed_car_state(c, up);
                    ours.set_car_state_full(i as u32, c as u32, &our)?;
                }
            }
        }
        Action::CarsOverGoalFloorEdge => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                for c in 0..scenario.cars.len() {
                    let rot_mat = Mat3A::from_rotation_z(
                        rng.range(-std::f32::consts::PI, std::f32::consts::PI),
                    );
                    let phys = PhysState {
                        pos: Vec3A::new(
                            rng.range(-650.0, 650.0),
                            goal_floor_edge_y(rng),
                            rng.range(17.0, 19.0),
                        ),
                        rot_mat,
                        vel: rot_mat * Vec3A::new(rng.range(-1000.0, 1000.0), 0.0, 0.0),
                        ang_vel: Vec3A::ZERO,
                    };
                    let core = CarCore {
                        phys,
                        boost: 50.0,
                        ..CarCore::DEFAULT
                    };
                    arena.place_car(c, core);
                    ours.set_car_state(i as u32, c as u32, &ffi_core(&core))?;
                }
            }
        }
        Action::CarOps => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let a = i as u32;
                for c in 0..scenario.cars.len() {
                    let car = c as u32;
                    match rng.below(7) {
                        0 => {
                            arena.refresh_car_contacts(c);
                            ours.refresh_car_contacts(a, car)?;
                        }
                        1 => {
                            arena.refresh_car_sticky_gate(c);
                            ours.refresh_car_sticky_gate(a, car)?;
                        }
                        2 => {
                            arena.refresh_car_contact_state(c);
                            ours.refresh_car_contact_state(a, car)?;
                        }
                        3 => {
                            arena.reset_car_transient_contacts(c);
                            ours.reset_car_transient_contacts(a, car)?;
                        }
                        4 => {
                            arena.demolish_car(c);
                            ours.demolish_car(a, car)?;
                        }
                        5 => {
                            arena.demolish_car(c);
                            ours.demolish_car(a, car)?;
                            arena.respawn_car(c);
                            ours.respawn_car(a, car)?;
                        }
                        _ => {
                            arena.respawn_car(c);
                            ours.respawn_car(a, car)?;
                        }
                    }
                }
                if rng.below(2) == 0 {
                    arena.clear_persistent_manifolds();
                    ours.clear_persistent_manifolds(a)?;
                }
            }
        }
        Action::KickoffMaskedSeeded | Action::KickoffMaskedRng => {
            let mask: Vec<u8> = (0..n)
                .map(|i| ((i + tick as usize) % 3 != 1) as u8)
                .collect();
            let reset_seeds: Vec<u64> = (0..n)
                .map(|i| seeds[i] ^ (tick as u64).wrapping_mul(7919))
                .collect();
            let seeded = matches!(action, Action::KickoffMaskedSeeded);
            for i in 0..n {
                if mask[i] != 0 {
                    upstream[i].reset_to_random_kickoff(seeded.then_some(reset_seeds[i]));
                }
            }
            let use_device = match ctx.backend {
                Backend::Cpu => false,
                Backend::Cuda => true,
                Backend::Hybrid => seeded,
            };
            if use_device {
                let mut mask_buffer = ffi::DeviceBuffer::new(n)?;
                mask_buffer.upload(&mask)?;
                let mut seed_buffer = ffi::DeviceBuffer::new(n * 8)?;
                seed_buffer.upload(&reset_seeds)?;
                ours.reset_kickoff_masked_device(&mask_buffer, seeded.then_some(&seed_buffer))?;
            } else {
                ours.reset_kickoff_masked_host(&mask, seeded.then_some(&reset_seeds[..]))?;
            }
        }
        Action::SnapshotRoundTrip => {
            if n >= 2 {
                let snapshots = (0..n)
                    .map(|i| ours.save(i as u32))
                    .collect::<Result<Vec<_>, _>>()?;
                let clones: Vec<Arena> = upstream.to_vec();
                for (i, arena) in upstream.iter_mut().enumerate() {
                    let src = (i + n - 1) % n;
                    *arena = clones[src].clone();
                    ours.load(i as u32, &snapshots[src])?;
                }
            }
        }
        Action::CrossBatchCopy | Action::CrossBackendCopy => {
            if n >= 2 {
                let other = match (action, ctx.backend) {
                    (Action::CrossBatchCopy, b) => *b,
                    (_, Backend::Cpu) => Backend::Cuda,
                    (_, Backend::Cuda) => Backend::Cpu,
                    (_, Backend::Hybrid) => Backend::Cuda,
                };
                let mut temp =
                    ffi::Batch::new(ctx.meshes, &batch_desc(scenario, &other, &seeds[..2])?)?;
                let clone = upstream[0].clone();
                temp.copy_from(Some(ours), &[0], &[1])?;
                ours.copy_from(Some(&temp), &[1], &[n as u32 - 1])?;
                upstream[n - 1] = clone;
            }
        }
        Action::PermuteCopy => {
            let mut srcs: Vec<u32> = (0..n as u32).rev().collect();
            let mut dsts: Vec<u32> = (0..n as u32).collect();
            srcs.push(0);
            dsts.push(0);
            let snapshot: Vec<_> = srcs.iter().map(|&s| upstream[s as usize].clone()).collect();
            for (k, &d) in dsts.iter().enumerate() {
                upstream[d as usize] = snapshot[k].clone();
            }
            ours.copy_from(None, &srcs, &dsts)?;
        }
        Action::BallNudge => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let mut ball = *arena.get_ball_state();
                ball.phys.pos.z += 40.0;
                arena.set_ball_state(ball);
                let mut ours_ball = ours.snapshot(i as u32)?.ball;
                ours_ball.phys = to_ffi_phys(&ball.phys);
                ours.set_ball_state(i as u32, &ours_ball)?;
            }
        }
        Action::BallWake => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                arena.wake_ball();
                ours.wake_ball(i as u32)?;
            }
        }
        Action::BallSleep => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                arena.sleep_ball();
                ours.sleep_ball(i as u32)?;
            }
        }
        Action::SleepingBallNearMiss => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let mut ball = *arena.get_ball_state();
                ball.phys = PhysState {
                    pos: Vec3A::new(0.0, 0.0, 600.0),
                    rot_mat: Mat3A::IDENTITY,
                    vel: Vec3A::ZERO,
                    ang_vel: Vec3A::ZERO,
                };
                arena.set_ball_state(ball);
                let mut ours_ball = ours.snapshot(i as u32)?.ball;
                ours_ball.phys = to_ffi_phys(&ball.phys);
                ours.set_ball_state(i as u32, &ours_ball)?;
                arena.sleep_ball();
                ours.sleep_ball(i as u32)?;
                let side = 140.0 + rng.range(0.0, 8.0);
                let phys = PhysState {
                    pos: Vec3A::new(side, side, 750.0),
                    rot_mat: Mat3A::from_rotation_z(std::f32::consts::FRAC_PI_4),
                    vel: Vec3A::new(0.0, 0.0, -200.0),
                    ang_vel: Vec3A::ZERO,
                };
                let core = CarCore {
                    phys,
                    ..CarCore::DEFAULT
                };
                arena.place_car(0, core);
                ours.set_car_state(i as u32, 0, &ffi_core(&core))?;
            }
        }
        Action::RestoreProxyOrder => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                restore_proxy_orders(arena, ours, i as u32, scenario.cars.len(), rng)?;
            }
        }
        Action::RestoreCarOrder(which) => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                restore_car_orders(arena, ours, i as u32, which, scenario.cars.len(), rng)?;
            }
        }
        Action::RestorePairOrder => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                restore_pair_orders(arena, ours, i as u32, rng)?;
            }
        }
        Action::CarsDropTogether => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                cars_drop_together(arena, ours, i, rng)?;
            }
        }
        Action::CarsIntoSleepingBall(count) => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let ball_pos = Vec3A::new(
                    rng.range(-3000.0, 3000.0),
                    rng.range(-4000.0, 4000.0),
                    rng.range(91.3, 92.0),
                );
                let mut ball = *arena.get_ball_state();
                ball.phys = PhysState {
                    pos: ball_pos,
                    rot_mat: Mat3A::IDENTITY,
                    vel: Vec3A::ZERO,
                    ang_vel: Vec3A::ZERO,
                };
                arena.set_ball_state(ball);
                let mut ours_ball = ours.snapshot(i as u32)?.ball;
                ours_ball.phys = to_ffi_phys(&ball.phys);
                ours.set_ball_state(i as u32, &ours_ball)?;
                arena.sleep_ball();
                ours.sleep_ball(i as u32)?;
                let heading = rng.range(-std::f32::consts::PI, std::f32::consts::PI);
                let mut approach = None;
                for car in 0..count {
                    let car_heading = heading + car as f32 * std::f32::consts::TAU / count as f32;
                    let toward_ball = Vec3A::new(car_heading.cos(), car_heading.sin(), 0.0);
                    let rot_mat = Mat3A::from_rotation_z(car_heading + rng.range(-0.6, 0.6));
                    let (distance, speed): (f32, f32) = *approach
                        .get_or_insert_with(|| (rng.range(160.0, 220.0), rng.range(300.0, 1200.0)));
                    let phys = PhysState {
                        pos: ball_pos.with_z(17.0) - toward_ball * distance,
                        rot_mat,
                        vel: toward_ball * speed,
                        ang_vel: Vec3A::ZERO,
                    };
                    let core = CarCore {
                        phys,
                        ..CarCore::DEFAULT
                    };
                    arena.place_car(car, core);
                    ours.set_car_state(i as u32, car as u32, &ffi_core(&core))?;
                }
            }
        }
        Action::NegativeZeroVelocities => {
            let negative_zero = Vec3A::new(-0.0, -0.0, -0.0);
            for (i, arena) in upstream.iter_mut().enumerate() {
                arena.wake_ball();
                ours.wake_ball(i as u32)?;
                let mut ball = *arena.get_ball_state();
                ball.phys = PhysState {
                    pos: Vec3A::new(rng.range(-500.0, 500.0), rng.range(-500.0, 500.0), 900.0),
                    rot_mat: Mat3A::IDENTITY,
                    vel: negative_zero,
                    ang_vel: negative_zero,
                };
                arena.set_ball_state(ball);
                let mut ours_ball = ours.snapshot(i as u32)?.ball;
                ours_ball.phys = to_ffi_phys(&ball.phys);
                ours.set_ball_state(i as u32, &ours_ball)?;
                for c in 0..scenario.cars.len() {
                    let phys = PhysState {
                        pos: Vec3A::new(
                            -1500.0 + c as f32 * 600.0,
                            rng.range(-1000.0, 1000.0),
                            500.0,
                        ),
                        rot_mat: Mat3A::from_rotation_z(rng.range(-3.0, 3.0)),
                        vel: negative_zero,
                        ang_vel: negative_zero,
                    };
                    let core = CarCore {
                        phys,
                        ..CarCore::DEFAULT
                    };
                    arena.place_car(c, core);
                    ours.set_car_state(i as u32, c as u32, &ffi_core(&core))?;
                }
            }
        }
        Action::PhysicsEdit => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                physics_edit(arena, ours, i as u32, rng)
                    .map_err(|e| format!("physics edit, arena {i} at tick {tick}: {e}"))?;
            }
        }
        Action::FullContactTable => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                full_contact_table(arena, ours, i as u32)
                    .map_err(|e| format!("full contact table, arena {i} at tick {tick}: {e}"))?;
            }
        }
        Action::BallIntoGoal => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let side = if (i + tick as usize).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                let mut ball = BallState::DEFAULT;
                ball.phys.pos = match mode {
                    GameMode::Hoops => Vec3A::new(rng.range(-150.0, 150.0), side * 2900.0, 650.0),
                    _ => Vec3A::new(
                        rng.range(-600.0, 600.0),
                        side * 4300.0,
                        rng.range(100.0, 500.0),
                    ),
                };
                ball.phys.vel = match mode {
                    GameMode::Hoops => Vec3A::new(0.0, side * 150.0, -600.0),
                    _ => Vec3A::new(
                        rng.range(-200.0, 200.0),
                        side * rng.range(1500.0, 3000.0),
                        0.0,
                    ),
                };
                ball.phys.ang_vel = random_vec(rng, Vec3A::splat(-3.0), Vec3A::splat(3.0));
                arena.set_ball_state(ball);
                let mut ours_ball = ours.snapshot(i as u32)?.ball;
                ours_ball.phys = to_ffi_phys(&ball.phys);
                ours_ball.hs_info = ffi::HeatseekerInfo {
                    y_target_dir: ball.hs_info.y_target_dir,
                    cur_target_speed: ball.hs_info.cur_target_speed,
                    time_since_hit: ball.hs_info.time_since_hit,
                };
                ours_ball.ds_info = ffi::DropshotInfo {
                    charge_level: ball.ds_info.charge_level,
                    accumulated_hit_force: ball.ds_info.accumulated_hit_force,
                    y_target_dir: ball.ds_info.y_target_dir,
                    has_last_damage_tick: ball.ds_info.last_damage_tick.is_some(),
                    last_damage_tick: ball.ds_info.last_damage_tick.unwrap_or(0),
                };
                ours_ball.tick_count_since_kickoff = ball.tick_count_since_kickoff;
                ours_ball.activation_state = ball.activation_state as u8;
                ours_ball.deactivation_time = ball.deactivation_time;
                ours.set_ball_state(i as u32, &ours_ball)?;
            }
        }
        Action::Tiles => {
            for (i, arena) in upstream.iter_mut().enumerate() {
                let mut tiles = TileStates::DEFAULT;
                let mut ffi_tiles = ffi::TileStates::default();
                for team in 0..2 {
                    for t in 0..70 {
                        let s = rng.below(3);
                        tiles.states[team][t] = match s {
                            0 => TileDamageState::Full,
                            1 => TileDamageState::Damaged,
                            _ => TileDamageState::Broken,
                        };
                        ffi_tiles.states[team][t] = s as u8;
                    }
                }
                arena.set_tile_states(tiles);
                ours.set_tiles(i as u32, &ffi_tiles)?;
            }
        }
    }
    Ok(())
}
