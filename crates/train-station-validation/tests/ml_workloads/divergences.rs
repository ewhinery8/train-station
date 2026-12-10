//! Declared divergences pinned on both sides (two-sided rows) and degenerate agreement rows. The
//! examples give a fully masked attention row a zero output where LibTorch's softmax over all
//! `-inf` is NaN. A parity row never contains these cases: masks leave every query a key. The
//! default `ignore_index` of `-100` and the NaN (or infinite) mean at a zero total weight are no
//! divergences any more: the class-loss mean divides as LibTorch does, and the degenerate rows
//! below agree with LibTorch in every value's class (NaN, infinity, bits of the rest).
use train_station_examples::layers::Activation;
use train_station_validation::ml_workload::{Group, MaskKind, Workload, WorkloadSpec};

use super::budget::{A_PRIORI_C, Packs, judge};
use super::data::{LabelPlan, Values, generate, update_inputs};
use super::rows::{IGNORED, Kind, SEEDS, class, mlp, transformer, workload};
use super::{Harness, Prepared, execute, reference_runs, values32};

/// LibTorch's own default of `ignore_index` (`aten::cross_entropy_loss`).
const LIBTORCH_DEFAULT_IGNORE: i64 = -100;

struct Mean {
    name: &'static str,
    smoothing: f32,
    zero_weights: bool,
}

const MEANS: [Mean; 4] = [
    Mean {
        name: "agreement_all_ignored",
        smoothing: 0.0,
        zero_weights: false,
    },
    Mean {
        name: "agreement_all_ignored_smoothing",
        smoothing: 0.1,
        zero_weights: false,
    },
    Mean {
        name: "agreement_zero_total_weight",
        smoothing: 0.0,
        zero_weights: true,
    },
    Mean {
        name: "agreement_zero_total_weight_smoothing",
        smoothing: 0.1,
        zero_weights: true,
    },
];

/// The comparison class of one value: NaN, an infinity with its sign, or the finite bits.
fn same_class(candidate: f32, reference: f32) -> bool {
    if candidate.is_nan() || reference.is_nan() {
        return candidate.is_nan() && reference.is_nan();
    }
    candidate.to_bits() == reference.to_bits()
}

/// The values of every segment of `group`, update after update.
fn group_values(spec: &WorkloadSpec, pack: &[f32], group: Group) -> Vec<f32> {
    let mut offset = 0;
    let mut found = Vec::new();
    for segment in spec.layout() {
        if segment.group == group {
            found.extend_from_slice(&pack[offset..offset + segment.len]);
        }
        offset += segment.len;
    }

    found
}

fn pinned_mean(harness: &mut Harness, case: &Mean) -> Vec<String> {
    let mut body = class(case.smoothing, case.zero_weights);
    if case.zero_weights {
        body.ignore_index = None;
    }

    let spec = workload(Workload::ClassLoss(body));
    let plan = LabelPlan {
        ignored: (!case.zero_weights).then_some(IGNORED),
        all_ignored: !case.zero_weights,
    };

    let mut data = generate(&spec, SEEDS[0], plan);
    if case.zero_weights {
        data.values[1] = Values::F32(vec![0.0; 4]);
    }

    let length = spec.pack_len();
    let candidate = values32(
        execute(&mut harness.candidate, case.name, (&spec, &data)),
        length,
    );
    let reference = values32(
        execute(&mut harness.reference, case.name, (&spec, &data)),
        length,
    );

    let mut failures = Vec::new();
    let mut summary = Vec::new();
    for group in [Group::Loss, Group::Gradient] {
        let ours = group_values(&spec, &candidate, group);
        let theirs = group_values(&spec, &reference, group);
        let unequal = ours
            .iter()
            .zip(&theirs)
            .filter(|(ours, theirs)| !same_class(**ours, **theirs))
            .count();

        if ours.len() != theirs.len() || unequal != 0 {
            failures.push(format!(
                "{}: {group:?} differs from LibTorch in {unequal} of {} values (candidate {ours:?}, LibTorch {theirs:?})",
                case.name,
                theirs.len()
            ));
        }

        summary.push(format!(
            "{group:?} NaN {}/{} inf {}",
            theirs.iter().filter(|value| value.is_nan()).count(),
            theirs.len(),
            theirs.iter().filter(|value| value.is_infinite()).count(),
        ));
    }

    let loss = group_values(&spec, &reference, Group::Loss);
    println!("{}: LibTorch {}", case.name, summary.join(", "));

    // The row must exercise the degenerate mean: LibTorch's first loss is NaN or infinite.
    if !loss.first().is_some_and(|value| !value.is_finite()) {
        failures.push(format!(
            "{}: LibTorch's first loss {:?} is finite, the row is not degenerate",
            case.name,
            loss.first()
        ));
    }

    failures
}

/// A spec without `ignore_index` ignores LibTorch's default `-100` on both sides: the candidate
/// equals its explicit `-100` run bitwise, LibTorch equals its own explicit run bitwise, and the
/// two agree inside the a priori budget. A candidate that rejected `-100` fails inside `execute`.
fn default_ignore_index(harness: &mut Harness) -> Vec<String> {
    let name = "agreement_default_ignore_index";
    let spec = workload(Workload::ClassLoss(class(0.0, false)));
    let mut spec_none = spec.clone();
    let mut explicit = spec;

    for (target, ignore) in [
        (&mut spec_none, None),
        (&mut explicit, Some(LIBTORCH_DEFAULT_IGNORE)),
    ] {
        let Workload::ClassLoss(body) = &mut target.workload else {
            unreachable!()
        };
        body.ignore_index = ignore;
    }

    let plan = LabelPlan {
        ignored: Some(LIBTORCH_DEFAULT_IGNORE),
        all_ignored: false,
    };
    let data = generate(&spec_none, SEEDS[0], plan);
    let length = spec_none.pack_len();

    let bitwise_equal = |left: &[f32], right: &[f32]| {
        left.iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits())
    };

    let candidate_default = values32(
        execute(&mut harness.candidate, name, (&spec_none, &data)),
        length,
    );
    let candidate_named = values32(
        execute(&mut harness.candidate, name, (&explicit, &data)),
        length,
    );
    let (reference_default, shadow) = reference_runs(harness, name, (&spec_none, &data));
    let reference_named = values32(
        execute(&mut harness.reference, name, (&explicit, &data)),
        length,
    );

    let candidate_identical = bitwise_equal(&candidate_default, &candidate_named);
    let reference_identical = bitwise_equal(&reference_default, &reference_named);

    let verdict = judge(
        &spec_none.layout(),
        Packs {
            candidate: &candidate_default,
            reference: &reference_default,
            shadow: &shadow,
        },
        A_PRIORI_C,
    );

    println!(
        "{name}: default == explicit -100 bitwise: candidate {candidate_identical}, LibTorch {reference_identical}; cells={} parity_fail={} candidate_shadow_fail={} reference_shadow_fail={} worst_parity={:.3}",
        verdict.cells.len(),
        verdict.parity_failures(),
        verdict.candidate_failures(),
        verdict.reference_failures(),
        verdict.worst(|cell| cell.parity)
    );

    let mut failures = Vec::new();
    if !candidate_identical || !reference_identical {
        failures.push(format!(
            "{name}: the default does not equal an explicit ignore_index = -100"
        ));
    }

    if verdict.parity_failures() + verdict.candidate_failures() + verdict.reference_failures() != 0
    {
        failures.push(format!(
            "{name}: candidate and LibTorch disagree with the default ignore_index"
        ));
    }

    failures
}

/// Agreement control: skipped resets accumulate through four updates on both workers.
/// The reset control and reference-only skipped-reset plant remain distinct.
fn step_preserves_gradient(harness: &mut Harness) -> Vec<String> {
    [vec![5], vec![2, 3]]
        .into_iter()
        .flat_map(|batches| preserved_step_agrees(harness, batches))
        .collect()
}

fn preserved_step_agrees(harness: &mut Harness, batches: Vec<usize>) -> Vec<String> {
    let name = if batches.len() == 1 {
        "agreement_step_preserves_gradient"
    } else {
        "agreement_step_preserves_gradient_unequal"
    };
    let clear = workload(Workload::Mlp(mlp(Activation::Gelu, batches)));
    let mut skip = clear.clone();
    let Workload::Mlp(body) = &mut skip.workload else {
        unreachable!()
    };
    body.skip_zero_grad = true;

    let data = generate(
        &clear,
        SEEDS[0],
        LabelPlan {
            ignored: None,
            all_ignored: false,
        },
    );

    let length = clear.pack_len();
    let candidate_clear = values32(
        execute(&mut harness.candidate, name, (&clear, &data)),
        length,
    );
    let candidate_skip = values32(
        execute(&mut harness.candidate, name, (&skip, &data)),
        length,
    );

    let unchanged = candidate_clear
        .iter()
        .zip(&candidate_skip)
        .all(|(left, right)| left.to_bits() == right.to_bits());

    let (reference_skip, shadow) = reference_runs(harness, name, (&skip, &data));
    let layout = clear.layout();
    let verdict = judge(
        &layout,
        Packs {
            candidate: &candidate_skip,
            reference: &reference_skip,
            shadow: &shadow,
        },
        A_PRIORI_C,
    );

    println!(
        "{name}: candidate skip == clear bitwise: {unchanged}; four-update cells={} parity_fail={} candidate_shadow_fail={} reference_shadow_fail={} worst_parity={:.3}",
        verdict.cells.len(),
        verdict.parity_failures(),
        verdict.candidate_failures(),
        verdict.reference_failures(),
        verdict.worst(|cell| cell.parity)
    );

    let mut failures = Vec::new();
    if unchanged {
        failures.push(format!(
            "{name}: omitted reset did not change the candidate trajectory"
        ));
    }

    if verdict.parity_failures() + verdict.candidate_failures() + verdict.reference_failures() != 0
    {
        failures.push(format!(
            "{name}: skipped-reset outputs/gradients/parameters/state disagree"
        ));
    }

    let mut wide = super::spawn(&super::candidate_path(), super::WorkerRole::Candidate, 4);
    for (spec, expected) in [(&clear, &candidate_clear), (&skip, &candidate_skip)] {
        let actual = values32(execute(&mut wide, name, (spec, &data)), length);
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(left, right)| left.to_bits() == right.to_bits()),
            "reset and skip-reset ordinary-runtime repeats must agree bitwise"
        );
    }

    wide.shutdown().unwrap();
    failures
}

/// The values of the segment `name` of `group` at `step`.
fn segment_values(spec: &WorkloadSpec, pack: &[f32], at: (usize, Group, &str)) -> Vec<f32> {
    let mut offset = 0;
    for segment in spec.layout() {
        if (segment.step, segment.group, segment.name.as_str()) == at {
            return pack[offset..offset + segment.len].to_vec();
        }
        offset += segment.len;
    }

    panic!("segment {} of update {}", at.2, at.0);
}

/// One query (sample 0, query 1) with every key masked. The examples' attention gives it a zero
/// attention output before the output projection, so the row equals the output bias and
/// nothing is NaN; LibTorch's softmax over a row of `-inf` is NaN, which reaches the loss and
/// every gradient. Declared policy: zero (matrix row 7), pinned here on both sides.
fn fully_masked_row(harness: &mut Harness, tied: bool) -> Vec<String> {
    let name = if tied {
        "divergence_tied_fully_masked_row"
    } else {
        "divergence_fully_masked_row"
    };

    let spec = if tied {
        super::transformer::rows().pop().unwrap().spec
    } else {
        workload(Workload::Transformer(transformer(MaskKind::Explicit)))
    };

    let Workload::Transformer(body) = &spec.workload else {
        unreachable!()
    };

    let mut data = generate(
        &spec,
        SEEDS[0],
        LabelPlan {
            ignored: None,
            all_ignored: false,
        },
    );

    let (parameters, per_update) = update_inputs(&spec);
    for step in 0..spec.steps {
        let Values::Bool(mask) = &mut data.values[parameters + step * per_update + 2] else {
            unreachable!("the third input of an explicit-mask update is the Bool mask")
        };
        mask[body.keys..2 * body.keys].fill(0); // sample 0, query 1
    }

    let length = spec.pack_len();

    let candidate = values32(
        execute(&mut harness.candidate, name, (&spec, &data)),
        length,
    );
    let reference = values32(
        execute(&mut harness.reference, name, (&spec, &data)),
        length,
    );

    let mut failures = Vec::new();
    if candidate.iter().any(|value| !value.is_finite()) {
        failures.push(format!(
            "{name}: the candidate pack contains a non-finite value"
        ));
    }

    let bias_index = body
        .parameter_shapes()
        .iter()
        .position(|(parameter, _)| parameter == "attn.output.bias")
        .unwrap();

    let Values::F32(bias) = &data.values[bias_index] else {
        unreachable!()
    };

    let width = body.width;
    let row = |pack: &[f32], query: usize| {
        let attention = segment_values(&spec, pack, (0, Group::Activation, "attention"));
        attention[query * width..(query + 1) * width].to_vec()
    };

    let equals_bias = row(&candidate, 1)
        .iter()
        .zip(bias)
        .all(|(left, right)| left.to_bits() == right.to_bits());
    let reference_nan = row(&reference, 1).iter().all(|value| value.is_nan());
    let reference_other_finite = row(&reference, 0).iter().all(|value| value.is_finite());
    let loss = group_values(&spec, &reference, Group::Loss);

    println!(
        "{name}: candidate finite, blocked row equals the output bias bitwise: {equals_bias}; LibTorch blocked row NaN: {reference_nan} (other row finite: {reference_other_finite}), loss {loss:?}"
    );

    if !equals_bias {
        failures.push(format!(
            "{name}: the candidate's blocked row is not the output bias"
        ));
    }

    if !reference_nan || !reference_other_finite || !loss.iter().all(|value| value.is_nan()) {
        failures.push(format!(
            "{name}: LibTorch does not give a NaN row and a NaN loss at every update"
        ));
    }

    failures
}

/// Runs the degenerate class-loss mean agreement rows, the fully masked attention divergence
/// row, the default `ignore_index` agreement control and the gradient-preservation
/// agreement control.
pub fn run(harness: &mut Harness, prepared: &[Prepared]) -> Vec<String> {
    let mut failures = Vec::new();
    let selected = |kind| prepared.iter().any(|item| item.row.kind() == kind);

    if selected(Kind::ClassLoss) {
        for case in &MEANS {
            failures.extend(pinned_mean(harness, case));
        }
        failures.extend(default_ignore_index(harness));
    }

    if selected(Kind::Mlp) {
        failures.extend(step_preserves_gradient(harness));
    }

    if selected(Kind::Transformer) {
        failures.extend(fully_masked_row(harness, false));
        if prepared.iter().any(|item| matches!(&item.row.spec.workload, Workload::Transformer(body) if body.tied_output)) {
            failures.extend(fully_masked_row(harness, true));
        }
    }

    failures
}
