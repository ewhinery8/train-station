//! Application-owned train and eval transitions of the normalization rows: the trailing
//! inference pass changes no running statistic, and the training updates did change them.
use std::collections::HashMap;

use train_station_validation::ml_workload::{Segment, Workload};

use super::Prepared;

/// The values of the segment `name` of update `step`.
fn segment<'a>((layout, pack): (&[Segment], &'a [f32]), step: usize, name: &str) -> &'a [f32] {
    let mut offset = 0;

    for candidate in layout {
        if candidate.step == step && candidate.name == name {
            return &pack[offset..offset + candidate.len];
        }
        offset += candidate.len;
    }

    panic!("segment {name} of update {step}");
}

/// Failures of one side of one row. `steps` is the number of training updates; the inference
/// pass is reported as update `steps`.
pub fn check((row, side): (&str, &str), found: (&[Segment], &[f32]), steps: usize) -> Vec<String> {
    let last = steps - 1;
    let same = |trained: &str, evaluated: &str| {
        segment(found, last, trained)
            .iter()
            .zip(segment(found, steps, evaluated))
            .all(|(left, right)| left.to_bits() == right.to_bits())
    };

    let unchanged = same("running_mean", "eval_running_mean")
        && same("running_variance", "eval_running_variance");

    let moved = |name: &str| segment(found, 0, name) != segment(found, last, name);
    let moved = moved("running_mean") && moved("running_variance");

    println!(
        "transition {row:<22} {side}: inference leaves the running statistics bitwise unchanged {unchanged}; training moved them {moved}"
    );

    if unchanged && moved {
        Vec::new()
    } else {
        vec![format!(
            "{row}: {side} train/eval transition (unchanged {unchanged}, moved {moved})"
        )]
    }
}

/// Train/eval transitions of the normalization rows, on both sides.
pub(super) fn phase(prepared: &[Prepared], packs: &HashMap<&'static str, Vec<f32>>) -> Vec<String> {
    let mut failures = Vec::new();
    for item in prepared {
        if matches!(item.row.spec.workload, Workload::Norm(_)) {
            let sides = [
                ("candidate", &packs[item.row.name]),
                ("reference", &item.reference),
            ];

            for (side, pack) in sides {
                failures.extend(check(
                    (item.row.name, side),
                    (&item.layout, pack),
                    item.row.spec.steps,
                ));
            }
        }
    }

    failures
}
