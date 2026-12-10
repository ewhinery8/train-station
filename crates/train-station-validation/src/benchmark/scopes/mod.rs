//! Named benchmark schedule. Chosen before any timed result.

mod arithmetic;
mod grids;

mod select;

mod convolution;
mod div_floor_half;
mod div_floor_integer;
mod div_trunc;
mod div_trunc_backward;
mod families;
pub(super) mod floor_remainder_half;
mod fmod_f64;
mod forward_warm;
mod integer;
mod projection;
use families::FAMILIES;
mod training;
mod wide;
mod work_item;

use train_station::HardwareProfile;

use crate::worker::{CandidateRegistry, TimingScope};
use crate::{ValidationError, ValidationErrorKind};
use grids::{copy_size_grid, fmod_grid, power_grid};

pub(super) use work_item::WorkItem;

/// One shipped operation family on the timing schedule.
struct Family {
    name: &'static str,
    /// Case id prefix when it differs from the operation name (an attribute variant of the same op).
    case_name: Option<&'static str>,
    kind: Kind,
    attributes: &'static [u8],
    flops_per_element: Option<u32>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Kind {
    Unary,
    Binary,
    Reduce,
    Matmul,
}

/// Parses the comma-separated `--scopes` list.
pub fn parse_scopes(text: &str) -> Result<Vec<TimingScope>, ValidationError> {
    let mut scopes = Vec::new();

    for name in text.split(',') {
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        let scope = match name {
            "process_cold" => TimingScope::ProcessCold,
            "forward_cold" => TimingScope::ForwardCold,
            "forward_warm" => TimingScope::ForwardWarm,
            "forward_backward" => TimingScope::ForwardBackward,
            "backward_only" => TimingScope::BackwardOnly,
            "retained_backward" => TimingScope::RetainedBackward,
            _ => {
                return Err(ValidationError::new(
                    ValidationErrorKind::Parse,
                    format!("unknown timing scope {name}"),
                ));
            }
        };

        if !scopes.contains(&scope) {
            scopes.push(scope);
        }
    }

    if scopes.is_empty() {
        return Err(ValidationError::new(
            ValidationErrorKind::Parse,
            "benchmark requires at least one scope",
        ));
    }

    Ok(scopes)
}

/// The frozen forward-warm literal `div_trunc` rows (96) in schedule order.
pub(super) fn div_trunc_items() -> Vec<WorkItem> {
    div_trunc::grid(&[TimingScope::ForwardWarm])
}

/// Prepared native-only backward rows; excluded from the ordinary schedule until the candidate
/// has the capability.
pub(super) fn div_trunc_backward_items() -> Vec<WorkItem> {
    div_trunc_backward::grid()
}

/// The frozen F64 literal `fmod` rows (forward then finite backward) in schedule order.
pub(super) fn fmod_items() -> Vec<WorkItem> {
    fmod_f64::grid(&[TimingScope::ForwardWarm, TimingScope::ForwardBackward])
}

/// The frozen F32 and F64 literal floor `remainder` rows (forward then finite backward). They are
/// outside `schedule` until the candidate has the operation, so a full run never requests them.
pub(super) fn remainder_items() -> Vec<WorkItem> {
    fmod_f64::remainder_grid(&[TimingScope::ForwardWarm, TimingScope::ForwardBackward])
}

/// The frozen F32 and F64 literal `div_floor` rows (forward then finite backward). Like the
/// `remainder` rows they are outside `schedule` until the candidate has the operation.
pub(super) fn div_floor_items() -> Vec<WorkItem> {
    fmod_f64::div_floor_grid(&[TimingScope::ForwardWarm, TimingScope::ForwardBackward])
}

/// The frozen forward-only integer literal `remainder` rows (I8, U8, I16, I32, I64). Like the
/// floating rows they are outside `schedule` until the candidate has the capability.
pub(super) fn remainder_integer_items() -> Vec<WorkItem> {
    fmod_f64::remainder_integer_grid(&[TimingScope::ForwardWarm])
}

/// The forward-only integer/mixed floor-division rows, outside the full schedule.
pub(super) fn div_floor_integer_items() -> Vec<WorkItem> {
    div_floor_integer::grid(&[TimingScope::ForwardWarm])
}

pub(super) fn mixed_div_floor_backward_items() -> Vec<WorkItem> {
    div_floor_integer::backward_grid()
}

/// The finite F16/BF16 `div_floor` request census (forward and plain backward), native-only and
/// outside the full schedule.
pub(super) fn div_floor_half_items() -> Vec<WorkItem> {
    div_floor_half::grid()
}

/// The frozen same-dtype literal `add`/`sub`/`mul`/true-`div` rows (forward, then finite backward).
pub(super) fn arithmetic_items() -> Vec<WorkItem> {
    arithmetic::grid(&[TimingScope::ForwardWarm, TimingScope::ForwardBackward])
}

/// The unchanged generated F32 `fmod` and `fmod_int` rows up to 65,537 elements.
pub(super) fn fmod_control_items() -> Vec<WorkItem> {
    let scopes = [TimingScope::ForwardWarm, TimingScope::ForwardBackward];
    let mut items = fmod_grid(&scopes);
    items.extend(integer::grid(&scopes));

    items.retain(|item| {
        matches!(item.operation, "fmod" | "fmod_int")
            && item.literal.is_none()
            && item
                .dims_a
                .iter()
                .map(|&dim| u64::from(dim))
                .product::<u64>()
                <= 65_537
            && !item.case_id.contains("large")
    });

    items
}

pub(super) fn schedule(hardware: &HardwareProfile, scopes: &[TimingScope]) -> Vec<WorkItem> {
    if std::env::var("TS_BENCH_CASES").is_ok_and(|filter| {
        filter
            .split(',')
            .all(|prefix| prefix.trim().starts_with("promotion-"))
    }) {
        let mut items = crate::benchmark::promotions::schedule(scopes)
            .expect("the frozen promotion manifest has executable typed fixtures");
        retain_requested_cases(&mut items);
        return items;
    }

    let mut items = preflight_groups(hardware, scopes)
        .into_iter()
        .flat_map(|(_, items)| items)
        .collect();

    retain_requested_cases(&mut items);
    items
}

/// The same ordered producers used by the real controller, retaining their frozen origins.
pub(super) fn preflight_groups(
    hardware: &HardwareProfile,
    scopes: &[TimingScope],
) -> Vec<(&'static str, Vec<WorkItem>)> {
    let mut groups = vec![
        (
            "family-class",
            family_class_rows(last_level_bytes(hardware), scopes),
        ),
        ("panel-copy-grid", copy_size_grid(scopes)),
        ("panel-power-grid", power_grid(scopes)),
        ("panel-fmod-grid", fmod_grid(scopes)),
        ("panel-select-grid", select::select_grid(scopes)),
        ("panel-f64-grid", wide::f64_grid(scopes)),
    ];

    if scopes.contains(&TimingScope::ForwardWarm) {
        groups.push(("warm-special", forward_warm::forward_warm_rows()));
    }

    groups.extend([
        ("panel-training", training::grid(scopes)),
        ("integer", integer::grid(scopes)),
        ("literal-div-trunc", div_trunc::grid(scopes)),
        ("literal-fmod", fmod_f64::grid(scopes)),
        ("literal-arithmetic", arithmetic::grid(scopes)),
        ("panel-convolution", convolution::convolution_bench(scopes)),
    ]);

    groups
}

/// Every family on every size class, per scope and worker grant, plus the one-sided derivative
/// requests of the binary operations.
fn family_class_rows(llc: u64, scopes: &[TimingScope]) -> Vec<WorkItem> {
    let registry = CandidateRegistry::seed().ok();
    let contract = |name: &str| {
        registry
            .as_ref()
            .and_then(|registry| registry.contracts().find(|item| item.name() == name))
    };
    let mut items = Vec::new();

    for class in classes(llc) {
        for family in &FAMILIES {
            if class.name == "skinny"
                && !matches!(
                    family.name,
                    "add" | "sum" | "matmul" | "add_f64" | "sum_f64" | "matmul_f64"
                )
            {
                continue;
            }

            let Some(contract) = contract(family.name) else {
                continue;
            };
            let boolean = contract.dtype_names() == ["bool"];

            for scope in scopes {
                if backward(*scope)
                    && (family.name == "fill"
                        || contract.derivative_order_value() == 0
                        || (class.large_matmul && family.kind == Kind::Matmul))
                {
                    continue;
                }

                for workers in [1u32, 0] {
                    items.push(item((family, *scope, workers), (&class, boolean)));
                    if *scope == TimingScope::ForwardBackward
                        && has_one_sided_derivative_rows(family.name)
                    {
                        for (side, tracking) in [("left-only", 1), ("right-only", 2)] {
                            let mut requested = item((family, *scope, workers), (&class, boolean));
                            requested.case_id = format!("{}-{side}", requested.case_id);
                            requested.tracking = tracking;
                            items.push(requested);
                        }
                    }
                }
            }
        }
    }

    items
}

/// Families whose forward-backward rows also time a left-only and a right-only derivative request.
fn has_one_sided_derivative_rows(family_name: &str) -> bool {
    matches!(
        family_name,
        "add"
            | "sub"
            | "mul"
            | "div"
            | "add_f64"
            | "sub_f64"
            | "mul_f64"
            | "div_f64"
            | "matmul_f64"
            | "matmul"
            | "logaddexp"
            | "maximum"
            | "minimum"
    )
}

/// Keeps only the cases whose id starts with a comma-separated `TS_BENCH_CASES` prefix.
fn retain_requested_cases(items: &mut Vec<WorkItem>) {
    if let Ok(filter) = std::env::var("TS_BENCH_CASES") {
        items.retain(|item| {
            filter
                .split(',')
                .map(str::trim)
                .filter(|prefix| !prefix.is_empty())
                .any(|prefix| item.case_id.starts_with(prefix))
        });
    }
}

struct Class {
    name: &'static str,
    add: [u32; 3],
    add_rank: u8,
    sum: [u32; 3],
    sum_rank: u8,
    left: [u32; 3],
    right: [u32; 3],
    large_matmul: bool,
}

fn classes(llc: u64) -> [Class; 3] {
    let add_large =
        u32::try_from((llc / 12).saturating_add(65_536).min(4_000_000)).unwrap_or(4_000_000);
    let sum_large =
        u32::try_from((llc / 4).saturating_add(65_536).min(16_000_000)).unwrap_or(16_000_000);

    [
        Class {
            name: "tiny",
            add: [8, 1, 1],
            add_rank: 1,
            sum: [8, 1, 1],
            sum_rank: 1,
            left: [8, 8, 1],
            right: [8, 8, 1],
            large_matmul: false,
        },
        Class {
            name: "skinny",
            add: [1, 8192, 1],
            add_rank: 2,
            sum: [8192, 1, 1],
            sum_rank: 2,
            left: [4, 4096, 1],
            right: [4096, 4, 1],
            large_matmul: false,
        },
        Class {
            name: "large",
            add: [add_large, 1, 1],
            add_rank: 1,
            sum: [sum_large, 1, 1],
            sum_rank: 1,
            left: [4096, 64, 1],
            right: [64, 4096, 1],
            large_matmul: true,
        },
    ]
}

fn item(spec: (&Family, TimingScope, u32), class: (&Class, bool)) -> WorkItem {
    let (family, scope, workers) = spec;
    let (class, boolean) = class;
    let grant = if workers == 1 { "serial" } else { "pooled" };
    let (rank_a, dims_a, rank_b, dims_b) = match family.kind {
        Kind::Reduce => (class.sum_rank, class.sum, 0, [1, 1, 1]),
        Kind::Matmul => (2, class.left, 2, class.right),
        Kind::Binary => (class.add_rank, class.add, class.add_rank, class.add),
        Kind::Unary => (class.add_rank, class.add, 0, [1, 1, 1]),
    };

    WorkItem {
        scope,
        workers,
        rank_a,
        dims_a,
        rank_b,
        dims_b,
        attributes: family.attributes,
        boolean,
        flops_per_element: family.flops_per_element,
        tracking: if crate::worker::is_exact_literal_binary(family.name)
            && scope == TimingScope::ForwardWarm
        {
            0
        } else {
            3
        },
        ..WorkItem::base(
            format!(
                "{}-{}-{grant}",
                family.case_name.unwrap_or(family.name),
                class.name
            ),
            family.name,
            class.name,
        )
    }
}

fn owner_item(case_id: &str, fanout: u32, class_name: &'static str) -> WorkItem {
    WorkItem {
        rank_b: 1,
        dims_b: [8, 1, 1],
        fanout,
        ..WorkItem::base(case_id.to_string(), "add", class_name)
    }
}

fn backward(scope: TimingScope) -> bool {
    matches!(
        scope,
        TimingScope::ForwardBackward | TimingScope::BackwardOnly | TimingScope::RetainedBackward
    )
}

fn last_level_bytes(hardware: &HardwareProfile) -> u64 {
    hardware
        .cache_groups()
        .iter()
        .filter_map(|group| group.size_bytes())
        .max()
        .unwrap_or(32 * 1024 * 1024)
}

pub(super) fn included(scope: TimingScope) -> &'static [&'static str] {
    match scope {
        TimingScope::ProcessCold => &["spawn", "handshake", "first completed result"],
        TimingScope::ForwardCold => &[
            "fresh runtime",
            "planning",
            "first execution",
            "completion fence",
        ],
        TimingScope::ForwardWarm => &[
            "fresh invocation",
            "dispatch",
            "execution",
            "completion fence",
        ],
        // A training step: persistent tracked leaves, a fresh graph per call.
        // Leaves and the output-sized seed are built once before the block,
        // matching `forward_warm` and the roofline byte model.
        TimingScope::ForwardBackward => &[
            "fresh recorded graph",
            "gradient reset",
            "forward",
            "backward",
            "completion fence on outputs and gradients",
        ],
        TimingScope::BackwardOnly => &["backward", "completion fence on gradients"],
        TimingScope::RetainedBackward => &[
            "gradient reset",
            "retained backward",
            "completion fence on gradients",
        ],
    }
}

pub(super) fn excluded(scope: TimingScope) -> &'static [&'static str] {
    match scope {
        TimingScope::ProcessCold => &["later blocks"],
        TimingScope::ForwardCold => &["process spawn"],
        TimingScope::ForwardWarm => &["import", "prepare", "warmup", "path capture"],
        TimingScope::ForwardBackward => &[
            "process spawn",
            "retained graph",
            "import",
            "host leaf construction",
            "output-sized seed",
            "path capture",
        ],
        TimingScope::BackwardOnly => &["forward graph preparation", "seed", "path capture"],
        TimingScope::RetainedBackward => &[
            "initial forward",
            "seed",
            "ordinary consumed backward",
            "path capture",
        ],
    }
}

/// The frozen new-family panel, independent of whole-catalog CLI scheduling.
pub(super) fn training_items(scopes: &[TimingScope]) -> Vec<WorkItem> {
    training::grid(scopes)
}
