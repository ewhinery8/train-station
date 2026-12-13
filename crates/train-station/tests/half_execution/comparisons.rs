//! Forced-tier half comparisons against the widened F32 oracle.

use train_station::kernel::DispatchMode;
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use crate::support::{half, tiers};

type Comparison = fn(&Tensor, &Tensor) -> Result<Tensor, train_station::TensorError>;

/// Packed, offset, tail, strided, broadcast and high-rank half equality is bitwise the F32
/// comparison of the exactly widened values, under every available forced ISA and the portable
/// lane. Observed kernel selection and forced-path rejection belong to the validation crate.
#[test]
fn half_equality_forced_tiers_layouts_and_tails_match_widened_f32() {
    forced_half_comparison_matches_widened_f32("eq", Tensor::eq);
}

/// The same forced-tier, layout and tail matrix for half inequality, including NaN and `-0`/`+0`.
#[test]
fn half_inequality_forced_tiers_layouts_and_tails_match_widened_f32() {
    forced_half_comparison_matches_widened_f32("ne", Tensor::ne);
}

/// The same forced-tier, layout and tail matrix for half less-than, including NaN and `-0`/`+0`
/// (the oracle is the directional widened F32 comparison, so operand order is observed).
#[test]
fn half_less_than_forced_tiers_layouts_and_tails_match_widened_f32() {
    forced_half_comparison_matches_widened_f32("lt", Tensor::lt);
}

/// The same forced-tier, layout and tail matrix for half less-or-equal, including NaN and
/// `-0`/`+0` (the oracle is the directional widened F32 comparison, so operand order is observed).
#[test]
fn half_less_equal_forced_tiers_layouts_and_tails_match_widened_f32() {
    forced_half_comparison_matches_widened_f32("le", Tensor::le);
}

/// The same forced-tier, layout and tail matrix for half greater-than, including NaN and
/// `-0`/`+0` (the oracle is the directional widened F32 comparison, so operand order is observed).
#[test]
fn half_greater_than_forced_tiers_layouts_and_tails_match_widened_f32() {
    forced_half_comparison_matches_widened_f32("gt", Tensor::gt);
}

/// The same forced-tier, layout and tail matrix for half greater-or-equal, including NaN and
/// `-0`/`+0` (the oracle is the directional widened F32 comparison, so operand order is observed).
#[test]
fn half_greater_equal_forced_tiers_layouts_and_tails_match_widened_f32() {
    forced_half_comparison_matches_widened_f32("ge", Tensor::ge);
}

fn forced_half_comparison_matches_widened_f32(operation: &str, compare: Comparison) {
    let names: Vec<String> = std::iter::once(format!("{operation}_cpu_scalar"))
        .chain(
            tiers()
                .into_iter()
                .skip(1)
                .map(|tier| format!("{operation}_cpu_{tier}")),
        )
        .collect();

    for brain in [false, true] {
        let pattern = |index: usize, shift: usize| match (index + shift) % 11 {
            0 => f32::NAN,
            1 => -0.0,
            2 => 0.0,
            3 => f32::INFINITY,
            4 => f32::NEG_INFINITY,
            fmod => (fmod % 4) as f32 - 1.5,
        };

        let left: Vec<_> = (0..8 * 67).map(|index| pattern(index, 0)).collect();
        let right: Vec<_> = (0..8 * 67).map(|index| pattern(index * 3, 1)).collect();
        let widened = |tensor: &Tensor| tensor.cast(&train_station::F32_DTYPE).unwrap();
        let views = |left: &Tensor, right: &Tensor| {
            let count = |length: usize| train_station::SliceRange::new(1, length + 1);
            let mut cases = Vec::new();

            for length in [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 67] {
                let first = left
                    .reshape(&[8 * 67])
                    .unwrap()
                    .slice(0, count(length))
                    .unwrap();
                let second = right
                    .reshape(&[8 * 67])
                    .unwrap()
                    .slice(0, count(length))
                    .unwrap();
                cases.push((format!("packed/{length}/offset=1"), first, second));
            }

            let first = left.reshape(&[8, 67]).unwrap();
            let second = right.reshape(&[8, 67]).unwrap();
            cases.push((
                "transposed".into(),
                first.transpose(0, 1).unwrap(),
                second.transpose(0, 1).unwrap(),
            ));
            cases.push((
                "transposed/plain".into(),
                first.transpose(0, 1).unwrap(),
                second.reshape(&[67, 8]).unwrap(),
            ));
            cases.push((
                "row broadcast".into(),
                first.clone(),
                second
                    .slice(0, train_station::SliceRange::new(0, 1))
                    .unwrap(),
            ));
            cases.push((
                "column broadcast".into(),
                first
                    .slice(1, train_station::SliceRange::new(0, 1))
                    .unwrap(),
                second.clone(),
            ));

            let high = [2usize; 9];
            let first = left
                .reshape(&[8 * 67])
                .unwrap()
                .slice(0, train_station::SliceRange::new(0, 512))
                .unwrap()
                .reshape(&high)
                .unwrap();
            let second = right
                .reshape(&[8 * 67])
                .unwrap()
                .slice(0, train_station::SliceRange::new(0, 512))
                .unwrap()
                .reshape(&high)
                .unwrap();

            let order: Vec<isize> = (0..9).rev().collect();
            cases.push((
                "rank9 permuted".into(),
                first.permute(&order).unwrap(),
                second,
            ));

            cases
        };

        let (left, right) = (half(&left, &[8, 67], brain), half(&right, &[8, 67], brain));
        let probe = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        let expected: Vec<_> = probe.enter(|| {
            views(&left, &right)
                .into_iter()
                .map(|(name, first, second)| {
                    let oracle = compare(&widened(&first), &widened(&second)).unwrap();
                    (
                        name,
                        first,
                        second,
                        oracle.to_vec::<train_station::Bool>().unwrap(),
                        oracle.shape().to_vec(),
                    )
                })
                .collect()
        });

        for name in &names {
            let runtime = Runtime::builder()
                .install(BuiltinCpuProvider)
                .unwrap()
                .dispatch_mode(DispatchMode::force(name, "1.0.0"))
                .build()
                .unwrap();
            for (case, first, second, oracle, shape) in &expected {
                let actual = runtime.enter(|| compare(first, second).unwrap());
                assert_eq!(actual.shape(), shape.as_slice(), "{name}/{case}");
                assert_eq!(
                    &actual.to_vec::<train_station::Bool>().unwrap(),
                    oracle,
                    "{name}/{case}"
                );
            }
        }
    }
}
