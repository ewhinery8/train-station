//! Frozen half `remainder` request census: manifest, independent facts, candidate state,
//! exclusions, controls and planted census faults.

use std::collections::{BTreeSet, HashMap};

use super::grid;
use crate::benchmark::timing::literal_half::Fault;
use crate::benchmark::timing::literal_half::fnv;
use crate::benchmark::timing::literal_half_remainder::{Census, Divisor, census};
use crate::correctness::half_floor_remainder::pin::{Candidate, candidate_state};
use crate::worker::{CaseRequest, TimingScope};
use crate::{Fixture, StorageBase};

fn requests() -> Vec<CaseRequest> {
    crate::benchmark::floor_remainder_half_literal_requests(3, 1)
}

fn censuses(fault: Fault, keep: impl Fn(&CaseRequest) -> bool) -> Vec<Census> {
    let mut memo = HashMap::new();
    requests()
        .iter()
        .filter(|request| keep(request))
        .map(|request| {
            census(request, fault, &mut memo)
                .unwrap_or_else(|error| panic!("{}: {error}", request.case_id()))
        })
        .collect()
}

fn manifest_hash(rows: &[Census]) -> u64 {
    fnv(rows.iter().flat_map(|row| {
        let mut line = row.line().into_bytes();
        line.push(b'\n');
        line
    }))
}

#[test]
fn half_remainder_manifest_is_finite_unique_native_only_and_opt_in() {
    let rows = requests();
    // Each pair has 9 layouts x 2 counts x 2 workers forward rows, and 7 plain layouts x 2 counts x
    // 2 workers per backward mask. A pair tracks every non-empty subset of its floating operands:
    // 3 masks with two floating operands (7 pairs for F16, 5 for BF16), 1 with an integer or Bool.
    let forward = 9 * 2 * 2;
    let backward = 7 * 2 * 2;
    let f16 = 11 * forward + backward * (7 * 3 + 4);
    let bf16 = 9 * forward + backward * (5 * 3 + 4);
    assert_eq!(rows.len(), f16 + bf16);
    assert_eq!(rows.len(), 1_952);

    let names: BTreeSet<_> = rows.iter().map(|row| row.case_id()).collect();
    assert_eq!(names.len(), rows.len());
    for row in &rows {
        let ticket = row.timing().unwrap();
        assert_eq!(row.operation_name(), "remainder");
        assert_eq!((ticket.iterations(), ticket.warmup()), (3, 1));
        assert!([1, 4].contains(&ticket.workers()), "{}", row.case_id());
        assert!(
            [17, 65_537]
                .iter()
                .any(|count| row.case_id().contains(&format!("-n{count}-")))
        );
        assert_eq!(
            ticket.scope(),
            if ticket.tracking() == 0 {
                TimingScope::ForwardWarm
            } else {
                TimingScope::ForwardBackward
            },
            "{}",
            row.case_id()
        );
    }

    // Opt-in and native-only: outside the schedule, the regression set and every other family.
    let schedule = crate::benchmark::scopes::schedule(
        &train_station::runtime::HardwareProfile::detect(),
        &[TimingScope::ForwardWarm, TimingScope::ForwardBackward],
    );
    assert!(
        schedule
            .iter()
            .all(|row| !names.contains(row.case_id.as_str()))
    );
    assert!(
        crate::benchmark::regression_requests()
            .iter()
            .all(|row| !names.contains(row.case_id()))
    );
    for others in [
        crate::benchmark::remainder_literal_requests(3, 1),
        crate::benchmark::remainder_integer_literal_requests(3, 1),
        crate::benchmark::div_floor_half_literal_requests(3, 1),
        crate::benchmark::div_floor_literal_requests(3, 1),
        crate::benchmark::mixed_div_floor_backward_requests(3, 1),
    ] {
        assert!(others.iter().all(|row| !names.contains(row.case_id())));
    }
}

#[test]
fn half_remainder_census_leaves_the_remainder_and_floor_controls_untouched() {
    let counts = |requests: Vec<CaseRequest>| requests.len();
    assert_eq!(
        counts(crate::benchmark::remainder_literal_requests(3, 1)),
        84
    );
    assert_eq!(
        counts(crate::benchmark::remainder_integer_literal_requests(3, 1)),
        5 * 32
    );
    assert_eq!(
        counts(crate::benchmark::div_floor_half_literal_requests(3, 1)),
        1_952
    );
    assert_eq!(
        counts(crate::benchmark::div_floor_literal_requests(3, 1)),
        84
    );
    assert_eq!(
        counts(crate::benchmark::div_floor_integer_literal_requests(3, 1)),
        352
    );
}

#[test]
fn half_remainder_census_names_its_backward_view_exclusions() {
    let rows = grid();
    let views: Vec<_> = rows
        .iter()
        .filter(|row| row.case_id.contains("-offset-") || row.case_id.contains("-transposed-"))
        .collect();
    // Two views x two counts x two workers x 20 pairs, every one forward-only.
    assert_eq!(views.len(), 2 * 2 * 2 * 20);
    assert!(views.iter().all(|row| row.tracking == 0));
    assert!(
        rows.iter()
            .filter(|row| row.tracking != 0)
            .all(|row| row.scope == TimingScope::ForwardBackward)
    );
    // Integer and Bool operands are never tracked.
    for row in rows.iter().filter(|row| row.tracking != 0) {
        let literal_dtypes: Vec<_> = row.case_id.split('-').skip(2).take(2).collect();
        for (role, dtype) in literal_dtypes.iter().enumerate() {
            if matches!(*dtype, "i32" | "bool") {
                assert_eq!(row.tracking >> role & 1, 0, "{}", row.case_id);
            }
        }
    }
}

/// The complete independent census, frozen: row counts, promoted results, candidate states, byte
/// totals and the manifest hash that binds every id, dtype, class, ticket, byte and expectation.
#[test]
fn half_remainder_independent_census_is_frozen() {
    let rows = censuses(Fault::None, |_| true);
    let count = |keep: &dyn Fn(&Census) -> bool| rows.iter().filter(|row| keep(row)).count();
    let total = |field: &dyn Fn(&Census) -> u64| rows.iter().map(field).sum::<u64>();

    assert_eq!(rows.len(), 1_952);
    assert_eq!(count(&|row| row.result == "f16"), FROZEN.f16_results);
    assert_eq!(count(&|row| row.result == "bf16"), FROZEN.bf16_results);
    assert_eq!(count(&|row| row.result == "f32"), FROZEN.f32_results);
    assert_eq!(count(&|row| row.result == "f64"), FROZEN.f64_results);
    // 20 operand pairs have 36 forward rows each.
    assert_eq!(count(&|row| row.tracking == 0), 20 * 36, "forward rows");
    assert_eq!(count(&|row| row.tracking != 0), 1_232, "backward rows");
    // The candidate produces every row's result dtype.
    let produced = count(&|row| row.candidate == Candidate::Produced(row.result.to_string()));
    assert_eq!(produced, rows.len());
    assert_eq!(
        count(&|row| row.divisor == Divisor::RankZero),
        FROZEN.rank_zero
    );
    assert_eq!(
        count(&|row| row.narrowed_first.contains(&true)),
        FROZEN.narrowed
    );
    let hash = manifest_hash(&rows);
    assert_eq!(total(&|row| row.fixture_bytes), FROZEN.fixture_bytes);
    assert_eq!(total(&|row| row.output_bytes), FROZEN.output_bytes);
    assert_eq!(total(&|row| row.seed_bytes), FROZEN.seed_bytes);
    assert_eq!(total(&|row| row.gradient_bytes), FROZEN.gradient_bytes);
    assert_eq!(hash, FROZEN.manifest, "manifest FNV-1a64: {hash:016x}");
}

struct Frozen {
    f16_results: usize,
    bf16_results: usize,
    f32_results: usize,
    f64_results: usize,
    rank_zero: usize,
    narrowed: usize,
    fixture_bytes: u64,
    output_bytes: u64,
    seed_bytes: u64,
    gradient_bytes: u64,
    manifest: u64,
}

const FROZEN: Frozen = Frozen {
    f16_results: 472,
    bf16_results: 472,
    f32_results: 592,
    f64_results: 416,
    rank_zero: 256,
    narrowed: 256,
    fixture_bytes: 266_419_760,
    output_bytes: 411_154_688,
    seed_bytes: 266_935_888,
    gradient_bytes: 92_303_552,
    manifest: 0x6d64_a16c_47a2_e781,
};

/// The pinned candidate state is what the public `remainder` does for every 17-element row
/// under its own tracking mask, not only the pin's rule.
#[test]
fn half_remainder_candidate_state_is_observed_for_every_small_row() {
    let mut observed = 0;
    for (request, row) in requests().iter().zip(censuses(Fault::None, |_| true)) {
        if !request.case_id().contains("-n17-") {
            continue;
        }
        let fixture = Fixture::decode_with(
            request.fixture(),
            crate::worker::LITERAL_BINARY_TIMING_LIMITS,
        )
        .unwrap();
        assert_eq!(
            candidate_state(&fixture, row.tracking),
            row.candidate,
            "{}",
            row.id
        );
        observed += 1;
    }
    // Half of the 1,952 rows have 17 elements.
    assert_eq!(observed, 976);
}

/// Every planted fault changes the manifest of the 17-element rows, so the frozen hash would
/// reject it; the full-size rows add no new derivation.
#[test]
fn half_remainder_census_faults_change_the_manifest() {
    let small = |request: &CaseRequest| request.case_id().contains("-n17-");
    let honest = manifest_hash(&censuses(Fault::None, small));
    for fault in [
        Fault::HalfWidthSeed,
        Fault::ResultWidthGradient,
        Fault::ForwardOnly,
        Fault::UnpaddedOffset,
        Fault::OriginalScalarDivisor,
    ] {
        assert_ne!(manifest_hash(&censuses(fault, small)), honest, "{fault:?}");
    }
}

fn row(id: &str) -> CaseRequest {
    requests()
        .into_iter()
        .find(|request| request.case_id() == id)
        .unwrap_or_else(|| panic!("no row {id}"))
}

/// The row with `edit` applied to its decoded fixture, under its original ticket.
fn edited(id: &str, edit: impl FnOnce(&mut Vec<StorageBase>)) -> CaseRequest {
    let original = row(id);
    let fixture = Fixture::decode_with(
        original.fixture(),
        crate::worker::LITERAL_BINARY_TIMING_LIMITS,
    )
    .unwrap();
    let mut bases = fixture.bases().to_vec();
    edit(&mut bases);
    let rebuilt = Fixture::new(bases, fixture.tensors().to_vec());

    CaseRequest::new(
        original.case_id(),
        (original.operation_name(), "1.0.0"),
        (
            vec![],
            rebuilt
                .encode_with(crate::worker::LITERAL_BINARY_TIMING_LIMITS)
                .unwrap(),
        ),
    )
    .with_timing(original.timing().unwrap())
}

fn rejected(request: &CaseRequest) -> bool {
    census(request, Fault::None, &mut HashMap::new()).is_err()
}

#[test]
fn half_remainder_census_rejects_malformed_requests() {
    let id = "remainder-half-f16-f32-fw-vz-n17-t0-serial";
    assert!(!rejected(&row(id)));

    // The rank-zero wider divisor keeps its original identity in the fixture; a converted half
    // value under the same id is another row.
    let half_divisor = edited(id, |bases| {
        let value = train_station::F16::from_f64(0.3).0.to_le_bytes().to_vec();
        bases[1] = StorageBase::typed("right", "f16", (vec![], value));
    });
    assert!(rejected(&half_divisor));

    // A zero divisor is never timed.
    let zero_divisor = edited(id, |bases| {
        bases[1] = StorageBase::typed("right", "f32", (vec![], 0.0f32.to_le_bytes().to_vec()));
    });
    assert!(rejected(&zero_divisor));

    // A `[1]` divisor starts at panel element zero (no single-element phase).
    let phased = edited("remainder-half-f16-f16-fw-v1-n17-t0-serial", |bases| {
        let value = train_station::F16::from_f64(-5.0).0.to_le_bytes().to_vec();
        bases[1] = StorageBase::typed("right", "f16", (vec![1], value));
    });
    assert!(rejected(&phased));

    // A swapped or foreign operand value is not the panel value.
    let shifted = edited(id, |bases| {
        let mut bytes = bases[0].bytes().to_vec();
        bytes.swap(0, 2);
        bases[0] = StorageBase::typed("left", "f16", (vec![17], bytes));
    });
    assert!(rejected(&shifted));

    // An integer operand cannot be tracked.
    let integer = row("remainder-half-i32-f16-fb-vv-n17-t2-serial");
    assert!(!rejected(&integer));
    let tracked = CaseRequest::new(
        integer.case_id(),
        (integer.operation_name(), "1.0.0"),
        (vec![], integer.fixture().to_vec()),
    )
    .with_timing(integer.timing().unwrap().with_tracking(1));
    assert!(rejected(&tracked));

    // Another operation's request is not a remainder census row.
    let foreign = CaseRequest::new(
        id,
        ("div_floor", "1.0.0"),
        (vec![], row(id).fixture().to_vec()),
    )
    .with_timing(row(id).timing().unwrap());
    assert!(rejected(&foreign));

    // A ticket shape that disagrees with the fixture is refused.
    let reshaped = CaseRequest::new(
        id,
        ("remainder", "1.0.0"),
        (vec![], row(id).fixture().to_vec()),
    )
    .with_timing(
        row(id)
            .timing()
            .unwrap()
            .with_shape((1, [18, 1, 1]), (0, [1; 3])),
    );
    assert!(rejected(&reshaped));
}
