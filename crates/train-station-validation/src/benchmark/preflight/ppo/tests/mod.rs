//! W03 fixture controls and the frozen recipe's native-only conditioning check.

#[cfg(feature = "libtorch-reference")]
pub(super) mod proof;

use crate::benchmark::preflight::frozen::values_fixture;
use crate::benchmark::preflight::ppo::{fixture, specification};
use crate::correctness::oracle::F32_UNIT_ROUNDOFF;
use crate::ml_workload::budget::{conditioning_ratio, scales};
use crate::ml_workload::{Group, Scope, Segment, Workload};

#[test]
fn ppo64_definition_binds_four_update_batches_without_changing_microbatch_semantics() {
    let fixed = specification(false);
    let changing = specification(true);
    assert_eq!(fixed.steps, 4);
    let Workload::Mlp(mlp) = changing.workload.clone() else {
        unreachable!()
    };
    assert!(mlp.batches.is_empty());
    assert_eq!(mlp.update_batches, [64, 32, 64, 1]);
    let inputs = changing.input_specs();
    assert_eq!(inputs.len(), 12);
    for (step, batch) in [64, 32, 64, 1].into_iter().enumerate() {
        assert_eq!(inputs[4 + 2 * step].shape, [batch, 64]);
        assert_eq!(inputs[5 + 2 * step].shape, [batch, 64]);
    }
    for scope in [Scope::Forward, Scope::ForwardBackward, Scope::Update] {
        assert!(changing.to_scoped_words(scope).is_ok());
    }
}

#[test]
fn ppo64_recipe_changes_only_literal_values_and_preserves_the_incumbent_fixture() {
    for changing in [false, true] {
        let shapes: Vec<_> = specification(changing)
            .input_specs()
            .into_iter()
            .map(|input| input.shape)
            .collect();
        for tracking in [0, 31] {
            let incumbent = values_fixture(&shapes, ("f32", tracking), false);
            assert_eq!(
                fixture(&shapes, tracking, (101, 1024)),
                incumbent,
                "the common B5 fixture must remain byte-identical"
            );
            let changed = fixture(&shapes, tracking, (102, 1025));
            assert_eq!(changed.tensors(), incumbent.tensors());
            for (ordinal, base) in changed.bases().iter().enumerate() {
                assert_eq!(base.dtype(), "f32");
                let expected: Vec<_> = (0..shapes[ordinal].iter().product())
                    .flat_map(|index| {
                        let value =
                            (((17 * index + 13 * ordinal + 102) % 251) as f64 - 125.0) / 1025.0;
                        (value as f32).to_le_bytes()
                    })
                    .collect();
                assert_eq!(base.bytes(), expected);
            }
        }
    }
}

#[test]
fn ppo64_conditioning_checks_each_update_and_keeps_group_offsets() {
    let mut layout = Vec::new();
    let mut shadow = Vec::new();
    for step in 0..4 {
        for (group, values) in [(Group::Loss, [100.0, 100.0]), (Group::Gradient, [1.0, 1.0])] {
            layout.push(Segment {
                name: format!("{group:?}"),
                step,
                group,
                len: 2,
                depth: 1,
            });
            shadow.extend(values);
        }
    }
    let (ratios, admissible) = step_conditioning(&layout, &shadow);
    assert!(admissible);
    assert!(ratios.iter().all(|ratio| *ratio > 1024.0));
    shadow[7] = 1e-8;
    let (ratios, admissible) = step_conditioning(&layout, &shadow);
    assert!(!admissible);
    assert!(ratios[1] < 1024.0);
    assert!(ratios[0] > 1024.0 && ratios[2] > 1024.0 && ratios[3] > 1024.0);
}

fn step_conditioning(layout: &[Segment], shadow: &[f64]) -> ([f64; 4], bool) {
    assert_eq!(
        layout.iter().map(|segment| segment.len).sum::<usize>(),
        shadow.len()
    );
    assert!(shadow.iter().all(|value| value.is_finite()));
    let epsilon = f64::from(1e-6_f32);
    let scale = scales(layout, shadow);
    let mut ratios = [f64::INFINITY; 4];
    let mut offset = 0;
    for segment in layout {
        let values = &shadow[offset..offset + segment.len];
        offset += segment.len;
        if segment.group != Group::Gradient {
            continue;
        }
        let unit = F32_UNIT_ROUNDOFF * scale[&(segment.step, Group::Gradient)];
        for value in values.iter().filter(|value| **value != 0.0) {
            ratios[segment.step] = ratios[segment.step].min((value.abs() + epsilon) / unit);
        }
    }
    assert!(ratios.iter().all(|ratio| ratio.is_finite()));
    let admissible = conditioning_ratio(layout, shadow, epsilon).is_ok();
    assert_eq!(admissible, ratios.iter().all(|ratio| *ratio >= 1024.0));
    (ratios, admissible)
}
