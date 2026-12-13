//! Native integer ordering, first indices, layouts and empty-domain contracts.

use std::fmt::Debug;

use crate::dtype::{Bool, Element};
use crate::error::ErrorKind;
use crate::kernel::DispatchMode;
use crate::layout::{Layout, SliceRange};
use crate::ops::shared::reduction::ReduceOptions;
use crate::ops::shared::simd::Isa;
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

#[test]
fn all_ten_integer_encodings_preserve_extremes_and_first_indices() {
    macro_rules! check {
        ($($element:ty),*) => { $(
            values::<$element>(<$element>::MIN, <$element>::MAX);
            empty::<$element>();
        )* };
    }
    check!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);
}

fn values<E: Element + Ord + Debug>(least: E, greatest: E) {
    let input =
        Tensor::from_iter([greatest, least, least, greatest, greatest, least], &[2, 3]).unwrap();
    let options = ReduceOptions::new([-1], false);
    assert_eq!(
        input.min_dims(&options).unwrap().to_vec::<E>().unwrap(),
        [least; 2]
    );
    assert_eq!(
        input.max_dims(&options).unwrap().to_vec::<E>().unwrap(),
        [greatest; 2]
    );
    assert_eq!(
        input
            .argmin(Some(-1), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [1, 2]
    );
    assert_eq!(
        input
            .argmax(Some(-1), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0, 0]
    );

    let (low, indices) = input.min_dim(-1, true).unwrap();
    assert_eq!(low.shape(), &[2, 1]);
    assert_eq!(indices.shape(), &[2, 1]);
    assert_eq!(low.to_vec::<E>().unwrap(), [least; 2]);
    assert_eq!(indices.to_vec::<i64>().unwrap(), [1, 2]);
    let (high, indices) = input.max_dim(-1, false).unwrap();
    assert_eq!(high.to_vec::<E>().unwrap(), [greatest; 2]);
    assert_eq!(indices.to_vec::<i64>().unwrap(), [0, 0]);
    assert!(input.min().unwrap().shape().is_empty());
    assert_eq!(input.min().unwrap().to_vec::<E>().unwrap(), [least]);
    assert_eq!(input.max().unwrap().to_vec::<E>().unwrap(), [greatest]);

    let transposed = input.transpose(0, 1).unwrap();
    assert_eq!(
        transposed
            .argmin(None, false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [2]
    );
    assert_eq!(transposed.argmax(None, true).unwrap().shape(), &[1, 1]);
    assert_eq!(
        transposed
            .argmin(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [1, 2]
    );
    assert_eq!(
        transposed
            .min_dim(0, false)
            .unwrap()
            .0
            .to_vec::<E>()
            .unwrap(),
        [least; 2]
    );

    let column = input.slice(1, SliceRange::new(1, 2)).unwrap();
    assert_eq!(column.min().unwrap().to_vec::<E>().unwrap(), [least]);
    assert_eq!(column.max().unwrap().to_vec::<E>().unwrap(), [greatest]);

    let scalar = Tensor::from_iter([greatest], &[]).unwrap();
    assert!(scalar.argmin(None, true).unwrap().shape().is_empty());
    assert_eq!(
        scalar
            .argmax(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0]
    );
    assert_eq!(
        scalar.min_dim(-1, true).unwrap().1.to_vec::<i64>().unwrap(),
        [0]
    );

    let equal = Tensor::from_iter([least; 33], &[3, 11]).unwrap();
    assert_eq!(
        equal
            .argmin(Some(-1), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0; 3]
    );
    assert_eq!(
        equal
            .argmax(Some(-1), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0; 3]
    );
    assert_eq!(
        equal.min_dim(-1, false).unwrap().1.to_vec::<i64>().unwrap(),
        [0; 3]
    );
}

fn empty<E: Element>() {
    let input = Tensor::from_iter(std::iter::empty::<E>(), &[0, 0]).unwrap();

    for result in [
        input.min_dims(&ReduceOptions::new([0], false)),
        input.max_dims(&ReduceOptions::new([1], false)),
        input.min(),
        input.max(),
        input.argmin(None, false),
        input.argmax(Some(0), true),
        input.min_dim(0, false).map(|pair| pair.0),
        input.max_dim(1, true).map(|pair| pair.0),
    ] {
        assert_eq!(result.err().unwrap().kind(), ErrorKind::Execution);
    }

    let input = Tensor::from_iter(std::iter::empty::<E>(), &[3, 0]).unwrap();
    assert_eq!(input.argmin(Some(0), false).unwrap().shape(), &[0]);
    let (values, indices) = input.min_dim(0, true).unwrap();
    assert_eq!(values.shape(), &[1, 0]);
    assert_eq!(indices.shape(), &[1, 0]);
    assert!(values.to_vec::<E>().unwrap().is_empty());
    assert!(indices.to_vec::<i64>().unwrap().is_empty());
}

#[test]
fn bool_values_keep_encoding_and_arg_indices_are_a_documented_superset() {
    let input = Tensor::from_iter([Bool(1), Bool(0), Bool(0), Bool(1)], &[2, 2]).unwrap();
    assert_eq!(input.min().unwrap().to_vec::<Bool>().unwrap(), [Bool(0)]);
    assert_eq!(input.max().unwrap().to_vec::<Bool>().unwrap(), [Bool(1)]);

    for (minimum, expected) in [(true, [1, 0]), (false, [0, 1])] {
        let (values, indices) = if minimum {
            input.min_dim(1, false)
        } else {
            input.max_dim(1, false)
        }
        .unwrap();
        assert_eq!(
            values.to_vec::<Bool>().unwrap(),
            [Bool(u8::from(!minimum)); 2]
        );
        assert_eq!(indices.to_vec::<i64>().unwrap(), expected);
    }

    assert_eq!(
        input.argmin(None, false).unwrap().to_vec::<i64>().unwrap(),
        [1]
    );
    assert_eq!(
        input.argmax(None, false).unwrap().to_vec::<i64>().unwrap(),
        [0]
    );

    empty::<Bool>();
}

#[test]
fn adjacent_large_integers_never_round_through_a_float() {
    let input = Tensor::from_slice(&[u128::MAX, u128::MAX - 1, u128::MAX - 2]).unwrap();
    assert_eq!(
        input.argmin(None, false).unwrap().to_vec::<i64>().unwrap(),
        [2]
    );
    assert_eq!(
        input.min().unwrap().to_vec::<u128>().unwrap(),
        [u128::MAX - 2]
    );

    let input = Tensor::from_slice(&[i128::MIN + 2, i128::MIN + 1, i128::MIN]).unwrap();
    assert_eq!(
        input.argmin(None, false).unwrap().to_vec::<i64>().unwrap(),
        [2]
    );
    assert_eq!(
        input.max().unwrap().to_vec::<i128>().unwrap(),
        [i128::MIN + 2]
    );

    let input = Tensor::from_slice(&[i64::MAX - 1, i64::MAX]).unwrap();
    assert_eq!(
        input.argmax(None, false).unwrap().to_vec::<i64>().unwrap(),
        [1]
    );
    assert_eq!(
        input.max_dim(0, false).unwrap().0.to_vec::<i64>().unwrap(),
        [i64::MAX]
    );
}

#[test]
fn packed_offsets_and_tails_agree_with_a_stable_sort_oracle() {
    for extent in 1..=33 {
        for offset in 0..4 {
            let storage: Vec<i64> = (0..extent + offset)
                .map(|index| ((index * 13) % 7) as i64 - 3)
                .collect();

            let mut ordered: Vec<_> = storage[offset..].iter().copied().enumerate().collect();
            ordered.sort_by_key(|entry| entry.1);
            let expected_min = ordered[0].0 as i64;
            let expected_max = ordered
                .iter()
                .find(|entry| entry.1 == ordered.last().unwrap().1)
                .unwrap()
                .0 as i64;

            let input = Tensor::from_slice(&storage)
                .unwrap()
                .slice(0, SliceRange::new(offset, offset + extent))
                .unwrap();

            assert_eq!(
                input.argmin(None, false).unwrap().to_vec::<i64>().unwrap(),
                [expected_min]
            );
            assert_eq!(
                input.argmax(None, false).unwrap().to_vec::<i64>().unwrap(),
                [expected_max]
            );
        }
    }
}

#[test]
fn portable_integer_bodies_preserve_results_under_forced_isa_names_and_teams() {
    let probe = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let granted = probe.cpu_executor().client_worker_limit(probe.cpu_client());
    let cores = probe
        .cpu_executor()
        .hardware()
        .physical_core_count()
        .map(|count| count as usize)
        .unwrap_or(granted);
    let limit = granted.min(cores);

    for (isa, suffix) in [
        (None, "scalar"),
        (Some(Isa::Sse), "sse"),
        (Some(Isa::Avx2), "avx2"),
    ] {
        if !Isa::optional_available(isa) {
            continue;
        }
        for operation in ["min", "max", "argmin", "argmax"] {
            for (schedule, workers) in [
                ("serial-reduction-tree", 1),
                ("team2-reduction-tree", 2),
                ("team4-reduction-tree", 4),
            ] {
                if workers as usize > limit {
                    continue;
                }

                let name = format!("{operation}_cpu_{suffix}");
                let runtime = Runtime::builder()
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .dispatch_mode(DispatchMode::force_schedule(
                        (name.as_str(), "1.0.0"),
                        (schedule, workers),
                    ))
                    .build()
                    .unwrap();

                runtime.enter(|| {
                    let input =
                        Tensor::from_iter((0..4 * 32769).map(|index| index as i64), &[4, 32769])
                            .unwrap();
                    let options = ReduceOptions::new([1], false);
                    let result = match operation {
                        "min" => input.min_dims(&options),
                        "max" => input.max_dims(&options),
                        "argmin" => input.argmin(Some(1), false),
                        _ => input.argmax(Some(1), false),
                    }
                    .unwrap()
                    .to_vec::<i64>()
                    .unwrap();

                    let expected: Vec<_> = (0..4)
                        .map(|row| match operation {
                            "min" => row * 32769,
                            "max" => (row + 1) * 32769 - 1,
                            "argmin" => 0,
                            _ => 32768,
                        })
                        .collect();

                    assert_eq!(result, expected);
                });
            }
        }
    }
}

#[test]
fn integer_comparison_metadata_keeps_native_widths_and_force_only_candidates() {
    use crate::kernel::{ConfigurationQuery, IsaLane, KernelSignature};
    use crate::operation::{Numerics, TensorSpec};
    use crate::runtime::CPU_DEVICE;

    macro_rules! check {
        ($($element:ty),*) => {$(
            let input = Tensor::from_iter([<$element>::MIN; 65], &[65]).unwrap();
            let output = Tensor::from_iter([<$element>::MIN], &[]).unwrap();
            let inputs = [TensorSpec::new(<$element>::descriptor().identity(), input.layout(), CPU_DEVICE)];
            let outputs = [TensorSpec::new(<$element>::descriptor().identity(), output.layout(), CPU_DEVICE)];
            let query = ConfigurationQuery::new(KernelSignature {
                inputs: &inputs, outputs: &outputs, numerics: Numerics::STRICT,
            }, None, 4);

            for isa in [IsaLane::Scalar, IsaLane::Sse, IsaLane::Avx2, IsaLane::Avx512] {
                let configurations = crate::ops::min::extreme_configurations(&ReduceOptions::all(), query, isa);
                assert!(!configurations.is_empty());
                let selected = if cfg!(target_arch = "x86_64") && size_of::<$element>() <= 8 && isa != IsaLane::Avx512 {
                    isa
                } else {
                    IsaLane::Scalar
                };

                for configuration in configurations.as_slice() {
                    assert_eq!(configuration.isa(), selected);
                    assert_eq!(configuration.tile_n() as usize, selected.lanes(size_of::<$element>()));
                    assert_eq!(configuration.work().lane_width(), configuration.tile_n());
                    assert_eq!(configuration.force_only(), isa != IsaLane::Scalar);
                }
            }
        )*};
    }
    check!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);
}

#[test]
fn integer_comparison_metadata_reports_scalar_for_short_and_strided_rows() {
    use crate::kernel::{ConfigurationQuery, IsaLane, KernelSignature};
    use crate::operation::{Numerics, TensorSpec};
    use crate::runtime::CPU_DEVICE;

    let packed = Layout::from_shape(&[2, 3], 8).unwrap();
    let transposed = packed.transpose(0, 1).unwrap();

    for input in [&packed, &transposed] {
        let output = Layout::from_shape(if input.is_contiguous() { &[2] } else { &[] }, 8).unwrap();
        let inputs = [TensorSpec::new(
            crate::I64_DTYPE.identity(),
            input,
            CPU_DEVICE,
        )];
        let outputs = [TensorSpec::new(
            crate::I64_DTYPE.identity(),
            &output,
            CPU_DEVICE,
        )];

        let query = ConfigurationQuery::new(
            KernelSignature {
                inputs: &inputs,
                outputs: &outputs,
                numerics: Numerics::STRICT,
            },
            None,
            1,
        );

        let options = if input.is_contiguous() {
            ReduceOptions::new([1], false)
        } else {
            ReduceOptions::all()
        };
        let configurations =
            crate::ops::min::extreme_configurations(&options, query, IsaLane::Avx2);

        for configuration in configurations.as_slice() {
            assert_eq!(configuration.isa(), IsaLane::Scalar);
            assert_eq!(configuration.tile_n(), 1);
            assert!(configuration.force_only());
        }
    }
}
