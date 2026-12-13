#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
))]
//! Canonical NaN rule, signed zeros and subnormals in every tier and tail against an
//! independent bit-level oracle, and seeded gradients against the ordinary composition.
mod native_support;
use std::sync::Arc;

use train_station::plan::{CompileOptions, NativeProbe, SpecializationPolicy};
use train_station::{BackwardOptions, Tensor};

use native_support::*;

/// Quiet bit of an F32 NaN and the default NaN of an invalid operation.
const QUIET: u32 = 0x0040_0000;
const DEFAULT_NAN: u32 = 0xffc0_0000;

/// Every class of operand bits that selects a distinct NaN or sign path.
const SPECIALS: [u32; 14] = [
    0x0000_0000, // +0
    0x8000_0000, // -0
    0x3f80_0000, // 1
    0xbf80_0000, // -1
    0x0000_0001, // smallest subnormal
    0x8000_0001, // -smallest subnormal
    0x7f80_0000, // +Inf
    0xff80_0000, // -Inf
    0x7fc0_0001, // +qNaN payload
    0xffc0_0002, // -qNaN payload
    0x7f80_0001, // +sNaN
    0xff80_0003, // -sNaN payload
    0x7fc0_0000, // +default quiet
    0xffc0_0000, // default NaN
];

/// One strict operation from the bit patterns: a computed NaN is the first NaN operand in
/// (left, right) order with the quiet bit set, otherwise the default NaN.
fn rule(operation: fn(f32, f32) -> f32, left: u32, right: u32) -> u32 {
    let result = operation(f32::from_bits(left), f32::from_bits(right));

    if !result.is_nan() {
        result.to_bits()
    } else if f32::from_bits(left).is_nan() {
        left | QUIET
    } else if f32::from_bits(right).is_nan() {
        right | QUIET
    } else {
        DEFAULT_NAN
    }
}

fn expected(x: u32, y: u32, z: u32) -> u32 {
    let sum = rule(|left, right| left + right, x, y);
    rule(|left, right| left * right, sum, z)
}

#[test]
fn special_values_follow_the_canonical_rule_in_every_tier_and_tail() {
    let mut columns: [Vec<u32>; 3] = Default::default();
    for x in SPECIALS {
        for y in SPECIALS {
            for z in SPECIALS {
                for (column, value) in columns.iter_mut().zip([x, y, z]) {
                    column.push(value);
                }
            }
        }
    }

    let total = columns[0].len();
    assert_eq!(total, 14 * 14 * 14);

    for (features, tier) in tiers() {
        let probe = NativeProbe::new();
        let provider = rank_two().with_probe(Arc::clone(&probe));
        let runtime = runtime(&provider, features);
        runtime.enter(|| {
            let compiled = runtime
                .compile(&provider.definition(&runtime).unwrap(), everything_served())
                .unwrap();
            let disabled = runtime
                .compile(
                    &provider.definition(&runtime).unwrap(),
                    CompileOptions::new().policy(SpecializationPolicy::Disabled),
                )
                .unwrap();

            // Whole table, then every truncation that moves the NaN lanes across the
            // vector body, the single-vector step and the masked/scalar tail.
            for take in [total, total - 1, total - 3, total - 7, 1000, 17, 9, 8, 5, 1] {
                let make = |column: &Vec<u32>| {
                    Tensor::from_iter(
                        column[..take].iter().map(|&value| f32::from_bits(value)),
                        &[1, take],
                    )
                    .unwrap()
                };
                let (tx, ty, tz) = (make(&columns[0]), make(&columns[1]), make(&columns[2]));

                let want: Vec<u32> = (0..take)
                    .map(|index| expected(columns[0][index], columns[1][index], columns[2][index]))
                    .collect();

                let fused = bits(&compiled.apply(&[&tx, &ty, &tz]).unwrap()[0]);
                assert_eq!(fused, want, "{tier} take {take}: independent rule");
                let fallback = bits(&disabled.apply(&[&tx, &ty, &tz]).unwrap()[0]);
                assert_eq!(fused, fallback, "{tier} take {take}: core fallback");
            }
        });

        assert_eq!(probe.tier_runs(tier), 10, "{tier} ran every case");
    }
}

fn seed(shape: &[usize]) -> Tensor {
    let count: usize = shape.iter().product();
    Tensor::from_iter(
        (0..count).map(|index| match index % 5 {
            0 => 0.0f32,
            1 => -1.5,
            2 => 0.75,
            3 => 3.0,
            _ => -0.0625,
        }),
        shape,
    )
    .unwrap()
}

#[test]
fn seeded_gradients_equal_the_ordinary_composition_and_never_enter_emitted_code() {
    let probe = NativeProbe::new();
    let provider = rank_two().with_probe(Arc::clone(&probe));
    let runtime = runtime(&provider, host());
    runtime.enter(|| {
        let compiled = provider.compile(&runtime).unwrap();
        for shape in [[5usize, 7], [32, 64], [40, 500]] {
            for tracked in [
                [true, false, false],
                [false, true, false],
                [false, false, true],
                [true, true, true],
            ] {
                let scales = [0.25f32, -0.5, 0.125];
                let leaves = |_: ()| -> Vec<Tensor> {
                    (0..3)
                        .map(|index| {
                            ramp(&shape, scales[index])
                                .requires_grad(tracked[index])
                                .unwrap()
                        })
                        .collect()
                };

                let (fused, ordinary) = (leaves(()), leaves(()));
                let refs: Vec<_> = fused.iter().collect();
                let out = compiled.apply(&refs).unwrap().remove(0);

                let reference = ordinary[0]
                    .add(&ordinary[1])
                    .unwrap()
                    .mul(&ordinary[2])
                    .unwrap();

                assert_eq!(
                    bits(&out),
                    bits(&reference),
                    "forward {shape:?} {tracked:?}"
                );

                for result in [&out, &reference] {
                    result
                        .backward_with(
                            BackwardOptions::new()
                                .with_seed(seed(&shape))
                                .with_retain(false),
                        )
                        .unwrap();
                }

                for (index, (got, want)) in fused.iter().zip(&ordinary).enumerate() {
                    assert_eq!(
                        got.grad().map(|grad| bits(&grad)),
                        want.grad().map(|grad| bits(&grad)),
                        "gradient {index} {shape:?} {tracked:?}"
                    );
                    assert_eq!(got.grad().is_some(), tracked[index]);
                }
            }
        }

        assert_eq!(
            probe.runs(),
            0,
            "tracked applications expand to the ordinary composition"
        );

        let [x, y, z] = operands(&[9, 9]);
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(bits(&out[0]), eager(&x, &y, &z));
        assert_eq!(probe.runs(), 0, "9x9 is below the default minimum");

        let [x, y, z] = operands(&[40, 40]);
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(bits(&out[0]), eager(&x, &y, &z));
        assert_eq!(
            probe.runs(),
            1,
            "untracked inputs under grad mode run emitted code"
        );
    });
}
