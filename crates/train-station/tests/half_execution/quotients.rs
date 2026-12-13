//! Forced-tier half `div_trunc` and `fmod` against the staged F32 oracle.

use train_station::kernel::DispatchMode;
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use crate::support::{half, tiers};

/// Packed, offset, tail, strided, broadcast and high-rank half `div_trunc`, with both of ATen's
/// truncation classes (a single-element divisor truncates in F32 before the half rounding, any
/// other divisor rounds the quotient to the half first), is bitwise the staged F32 oracle under
/// every available forced ISA and the portable lane. The oracle uses only F32 `div`, `div_trunc`
/// and casts, never a half `div_trunc` kernel.
#[test]
fn half_div_trunc_forced_tiers_layouts_tails_and_classes_match_staged_f32() {
    let names: Vec<String> = std::iter::once("div_trunc_cpu_scalar".to_string())
        .chain(
            tiers()
                .into_iter()
                .skip(1)
                .map(|tier| format!("div_trunc_cpu_{tier}")),
        )
        .collect();

    let mut contrast = 0;
    for brain in [false, true] {
        let dividend = |index: usize| match index % 13 {
            0 => f32::NAN,
            1 => -0.0,
            2 => f32::INFINITY,
            3 => f32::NEG_INFINITY,
            _ => ((index * 37) % 401) as f32 * 0.37 - 60.0,
        };
        let divisor = |index: usize| match index % 17 {
            0 => 0.0,
            1 => -0.0,
            2 => f32::INFINITY,
            3 => f32::NAN,
            fmod => [1.7f32, 3.0, -0.7, 5.5, 0.3, -9.1][fmod % 6],
        };

        let left: Vec<_> = (0..8 * 67).map(dividend).collect();
        let right: Vec<_> = (0..8 * 67).map(divisor).collect();
        let (left, right) = (half(&left, &[8, 67], brain), half(&right, &[8, 67], brain));

        let target = if brain {
            &train_station::BF16_DTYPE
        } else {
            &train_station::F16_DTYPE
        };

        let widened = |tensor: &Tensor| tensor.cast(&train_station::F32_DTYPE).unwrap();
        let one = Tensor::scalar(1.0f32).unwrap();
        let general = |first: &Tensor, second: &Tensor| {
            let quotient = widened(first).div(&widened(second)).unwrap();
            let rounded = widened(&quotient.cast(target).unwrap());
            rounded.div_trunc(&one).unwrap().cast(target).unwrap()
        };
        let single = |first: &Tensor, second: &Tensor| {
            widened(first)
                .div_trunc(&widened(second))
                .unwrap()
                .cast(target)
                .unwrap()
        };
        let canonical = |tensor: &Tensor| -> Vec<u32> {
            widened(tensor)
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| {
                    if value.is_nan() {
                        f32::NAN.to_bits()
                    } else {
                        value.to_bits()
                    }
                })
                .collect()
        };

        let count = |length: usize| train_station::SliceRange::new(1, length + 1);
        let flat = |tensor: &Tensor, length: usize| {
            tensor
                .reshape(&[8 * 67])
                .unwrap()
                .slice(0, count(length))
                .unwrap()
        };

        let mut cases: Vec<(String, Tensor, Tensor, bool)> = Vec::new();
        for length in [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 67] {
            cases.push((
                format!("packed/{length}/offset=1"),
                flat(&left, length),
                flat(&right, length),
                false,
            ));
        }

        let (first, second) = (
            left.reshape(&[8, 67]).unwrap(),
            right.reshape(&[8, 67]).unwrap(),
        );
        cases.push((
            "transposed".into(),
            first.transpose(0, 1).unwrap(),
            second.transpose(0, 1).unwrap(),
            false,
        ));
        cases.push((
            "transposed/plain".into(),
            first.transpose(0, 1).unwrap(),
            second.reshape(&[67, 8]).unwrap(),
            false,
        ));
        cases.push((
            "row broadcast".into(),
            first.clone(),
            second
                .slice(0, train_station::SliceRange::new(0, 1))
                .unwrap(),
            false,
        ));
        cases.push((
            "column broadcast".into(),
            first.clone(),
            second
                .slice(1, train_station::SliceRange::new(0, 1))
                .unwrap(),
            false,
        ));

        let element = second
            .reshape(&[8 * 67])
            .unwrap()
            .slice(0, train_station::SliceRange::new(5, 6))
            .unwrap();
        cases.push((
            "one-element divisor".into(),
            first.clone(),
            element.clone(),
            true,
        ));
        cases.push((
            "rank-zero divisor".into(),
            first.clone(),
            element.reshape(&[]).unwrap(),
            true,
        ));
        cases.push((
            "unit-extent divisor".into(),
            first.clone(),
            element.reshape(&[1, 1]).unwrap(),
            true,
        ));
        cases.push((
            "expanded divisor".into(),
            flat(&left, 33),
            element.expand(&[33]).unwrap(),
            true,
        ));

        let high = [2usize; 9];
        let first_high = flat(&left, 512).reshape(&high).unwrap();
        let second_high = right
            .reshape(&[8 * 67])
            .unwrap()
            .slice(0, train_station::SliceRange::new(0, 512))
            .unwrap()
            .reshape(&high)
            .unwrap();
        let order: Vec<isize> = (0..9).rev().collect();
        cases.push((
            "rank9 permuted".into(),
            first_high.permute(&order).unwrap(),
            second_high,
            false,
        ));

        let probe = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        let expected: Vec<_> = probe.enter(|| {
            cases
                .iter()
                .map(|(name, first, second, is_single)| {
                    let oracle = if *is_single {
                        single(first, second)
                    } else {
                        general(first, second)
                    };
                    if !*is_single && canonical(&oracle) != canonical(&single(first, second)) {
                        contrast += 1;
                    }
                    (name.clone(), canonical(&oracle), oracle.shape().to_vec())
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
            for ((case, first, second, _), (_, oracle, shape)) in cases.iter().zip(&expected) {
                let actual = runtime.enter(|| first.div_trunc(second).unwrap());
                assert_eq!(
                    actual.dtype().identity(),
                    target.identity(),
                    "{name}/{case}"
                );
                assert_eq!(actual.shape(), shape.as_slice(), "{name}/{case}");
                assert_eq!(&canonical(&actual), oracle, "{name}/{case}");
            }
        }
    }

    // The classes must differ somewhere, or the matrix could not tell them apart.
    assert!(contrast > 0, "no case separates the two truncation classes");
}

/// Packed, offset, tail, strided, broadcast and high-rank half `fmod` (widen, F32 `fmod`,
/// exact narrow) is bitwise the staged F32 oracle under every available forced ISA and the portable
/// lane. The oracle widens, takes the F32 `fmod` kernel and casts back, never a half kernel.
#[test]
fn half_fmod_forced_tiers_layouts_and_tails_match_staged_f32() {
    let names: Vec<(String, &str)> = tiers()
        .into_iter()
        .map(|tier| {
            if tier == "scalar" {
                ("fmod_cpu_scalar".to_string(), "1.0.0")
            } else {
                (format!("fmod_cpu_{tier}"), "1.0.0")
            }
        })
        .collect();

    for brain in [false, true] {
        let dividend = |index: usize| match index % 13 {
            0 => f32::NAN,
            1 => -0.0,
            2 => f32::INFINITY,
            3 => f32::NEG_INFINITY,
            _ => ((index * 37) % 401) as f32 * 0.37 - 60.0,
        };
        let divisor = |index: usize| match index % 17 {
            0 => 0.0,
            1 => -0.0,
            2 => f32::INFINITY,
            3 => f32::NAN,
            fmod => [1.7f32, 3.0, -0.7, 5.5, 0.3, -9.1][fmod % 6],
        };

        let left: Vec<_> = (0..8 * 67).map(dividend).collect();
        let right: Vec<_> = (0..8 * 67).map(divisor).collect();
        let (left, right) = (half(&left, &[8, 67], brain), half(&right, &[8, 67], brain));

        let target = if brain {
            &train_station::BF16_DTYPE
        } else {
            &train_station::F16_DTYPE
        };

        let widened = |tensor: &Tensor| tensor.cast(&train_station::F32_DTYPE).unwrap();
        let staged = |first: &Tensor, second: &Tensor| {
            widened(first)
                .fmod(&widened(second))
                .unwrap()
                .cast(target)
                .unwrap()
        };
        let canonical = |tensor: &Tensor| -> Vec<u32> {
            widened(tensor)
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| {
                    if value.is_nan() {
                        f32::NAN.to_bits()
                    } else {
                        value.to_bits()
                    }
                })
                .collect()
        };

        let count = |length: usize| train_station::SliceRange::new(1, length + 1);
        let flat = |tensor: &Tensor, length: usize| {
            tensor
                .reshape(&[8 * 67])
                .unwrap()
                .slice(0, count(length))
                .unwrap()
        };

        let mut cases: Vec<(String, Tensor, Tensor)> = Vec::new();
        for length in [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 67] {
            cases.push((
                format!("packed/{length}/offset=1"),
                flat(&left, length),
                flat(&right, length),
            ));
        }

        let (first, second) = (
            left.reshape(&[8, 67]).unwrap(),
            right.reshape(&[8, 67]).unwrap(),
        );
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
            first.clone(),
            second
                .slice(1, train_station::SliceRange::new(0, 1))
                .unwrap(),
        ));

        let element = second
            .reshape(&[8 * 67])
            .unwrap()
            .slice(0, train_station::SliceRange::new(5, 6))
            .unwrap();
        cases.push(("one-element divisor".into(), first.clone(), element.clone()));
        cases.push((
            "rank-zero divisor".into(),
            first.clone(),
            element.reshape(&[]).unwrap(),
        ));
        cases.push((
            "expanded divisor".into(),
            flat(&left, 33),
            element.expand(&[33]).unwrap(),
        ));

        let high = [2usize; 9];
        let first_high = flat(&left, 512).reshape(&high).unwrap();
        let second_high = right
            .reshape(&[8 * 67])
            .unwrap()
            .slice(0, train_station::SliceRange::new(0, 512))
            .unwrap()
            .reshape(&high)
            .unwrap();
        let order: Vec<isize> = (0..9).rev().collect();
        cases.push((
            "rank9 permuted".into(),
            first_high.permute(&order).unwrap(),
            second_high,
        ));

        let probe = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        let expected: Vec<_> = probe.enter(|| {
            cases
                .iter()
                .map(|(_, first, second)| {
                    let oracle = staged(first, second);
                    (canonical(&oracle), oracle.shape().to_vec())
                })
                .collect()
        });

        for (name, version) in &names {
            let runtime = Runtime::builder()
                .install(BuiltinCpuProvider)
                .unwrap()
                .dispatch_mode(DispatchMode::force(name.as_str(), *version))
                .build()
                .unwrap();
            for ((case, first, second), (oracle, shape)) in cases.iter().zip(&expected) {
                let actual = runtime.enter(|| first.fmod(second).unwrap());
                assert_eq!(
                    actual.dtype().identity(),
                    target.identity(),
                    "{name}/{case}"
                );
                assert_eq!(actual.shape(), shape.as_slice(), "{name}/{case}");
                assert_eq!(&canonical(&actual), oracle, "{name}/{case}");
            }

            let paths = runtime.selected_paths();
            assert!(
                paths.iter().all(|path| path.name == name.as_str()),
                "{name}: a half call ran another kernel"
            );
        }
    }
}
