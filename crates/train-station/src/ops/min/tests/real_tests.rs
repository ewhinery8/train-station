//! Real extrema exercise stored bits, independent expected indices and seeded tie gradients.

use crate::dtype::{Bf16, F16};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::BackwardOptions;
use crate::kernel::DispatchMode;
use crate::layout::SliceRange;
use crate::ops::min::tiles::{Real, scan_packed};
use crate::ops::shared::reduction::ReduceOptions;
use crate::ops::shared::simd::Isa;
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

trait Encoding: Real + std::fmt::Debug {
    fn bits(self) -> u64;
    fn nan(payload: u16) -> Self;
}

impl Encoding for f64 {
    fn bits(self) -> u64 {
        self.to_bits()
    }
    fn nan(payload: u16) -> Self {
        Self::from_bits(0x7ff0_0000_0000_0000 | u64::from(payload))
    }
}

macro_rules! half_encoding {
    ($element:ty, $exponent:expr) => {
        impl Encoding for $element {
            fn bits(self) -> u64 {
                u64::from(self.0)
            }
            fn nan(payload: u16) -> Self {
                Self($exponent | payload)
            }
        }
    };
}
half_encoding!(F16, 0x7c00);
half_encoding!(Bf16, 0x7f80);

#[test]
fn packed_float_tiles_keep_first_indices_across_offsets_tails_and_special_values() {
    tile_boundaries::<f64>();
    tile_boundaries::<F16>();
    tile_boundaries::<Bf16>();
}

fn tile_boundaries<E: Encoding>() {
    for isa in [None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)] {
        if !Isa::optional_available(isa) {
            continue;
        }
        for extent in 1..=33 {
            for offset in 0..4 {
                for minimum in [true, false] {
                    let mut storage = vec![E::from_number(3.0); offset + extent];
                    let values = &mut storage[offset..];
                    let first = extent / 3;
                    let last = extent - 1;
                    values[last] = E::from_number(if minimum { -9.0 } else { 9.0 });
                    values[first] = values[last];
                    assert_eq!(scan_packed(values, (minimum, isa)), first);

                    values.fill(E::from_number(0.0));
                    values[0] = E::from_number(-0.0);
                    assert_eq!(scan_packed(values, (minimum, isa)), 0);

                    values.fill(E::nan(2));
                    values[first] = E::nan(1);
                    assert_eq!(scan_packed(values, (minimum, isa)), 0);

                    values.fill(E::from_number(3.0));
                    values[last] = E::nan(2);
                    values[first] = E::nan(1);
                    assert_eq!(scan_packed(values, (minimum, isa)), first);
                }
            }
        }
    }
}

#[test]
fn all_real_cells_keep_dtype_bits_and_native_i64_indices() {
    values::<f64>();
    values::<F16>();
    values::<Bf16>();
}

fn values<E: Encoding>() {
    let source = [
        E::nan(1),
        E::nan(2),
        E::from_number(-0.0),
        E::from_number(0.0),
        E::from_number(7.0),
        E::from_number(-4.0),
    ];
    let input = Tensor::from_iter(source, &[3, 2]).unwrap();
    let options = ReduceOptions::new([-1], true);

    for (reduce, expected) in [
        (
            Tensor::min_dims as fn(&Tensor, &ReduceOptions) -> Result<Tensor, TensorError>,
            -4.0,
        ),
        (
            Tensor::max_dims as fn(&Tensor, &ReduceOptions) -> Result<Tensor, TensorError>,
            7.0,
        ),
    ] {
        let result = reduce(&input, &options).unwrap();
        assert_eq!(result.dtype().identity(), E::descriptor().identity());
        assert_eq!(result.shape(), &[3, 1]);
        let found = result.to_vec::<E>().unwrap();
        assert_eq!(found[0].bits(), source[0].bits());
        assert_eq!(found[1].bits(), source[2].bits());
        assert_eq!(found[2].number(), expected);
    }

    assert_eq!(
        input
            .argmin(Some(-1), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0, 0, 1]
    );
    assert_eq!(
        input
            .argmax(Some(-1), true)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0, 0, 0]
    );

    let transposed = input.transpose(0, 1).unwrap();
    assert_eq!(
        transposed
            .argmin(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0, 0, 1]
    );
    assert_eq!(
        transposed
            .argmax(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0, 0, 0]
    );

    let tracked = Tensor::from_slice(&[E::from_number(1.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    assert!(tracked.argmin(Some(0), false).unwrap().track().is_none());
    assert!(tracked.argmax(Some(0), false).unwrap().track().is_none());
}

#[test]
fn f64_comparisons_do_not_narrow_and_half_subnormals_are_ordered() {
    let input = Tensor::from_slice(&[1.0f64 + f64::EPSILON, 1.0]).unwrap();
    assert_eq!(
        input
            .argmin(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [1]
    );
    assert_eq!(
        input
            .max_dims(&ReduceOptions::all())
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        [1.0 + f64::EPSILON]
    );

    let input = Tensor::from_slice(&[F16(1), F16(0), F16(0x8001)]).unwrap();
    assert_eq!(
        input
            .argmin(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [2]
    );
    assert_eq!(
        input
            .argmax(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0]
    );

    let input = Tensor::from_slice(&[Bf16(1), Bf16(0), Bf16(0x8001)]).unwrap();
    assert_eq!(
        input
            .argmin(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [2]
    );
    assert_eq!(
        input
            .argmax(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0]
    );
}

#[test]
fn empty_domains_fail_empty_outputs_and_singletons_succeed() {
    empties::<f64>();
    empties::<F16>();
    empties::<Bf16>();
}

fn empties<E: Encoding>() {
    let input = Tensor::from_iter(std::iter::empty::<E>(), &[0, 0]).unwrap();
    for result in [
        input.min_dims(&ReduceOptions::new([0], false)),
        input.max_dims(&ReduceOptions::all()),
        input.argmin(Some(0), false),
        input.argmax(Some(1), true),
    ] {
        assert_eq!(result.err().unwrap().kind(), ErrorKind::Execution);
    }

    let input = Tensor::from_iter(std::iter::empty::<E>(), &[2, 0]).unwrap();
    for result in [
        input.min_dims(&ReduceOptions::new([0], false)),
        input.max_dims(&ReduceOptions::new([0], false)),
        input.argmin(Some(0), false),
        input.argmax(Some(0), false),
    ] {
        assert_eq!(result.unwrap().shape(), &[0]);
    }

    let input = Tensor::from_slice(&[E::from_number(-0.0)]).unwrap();
    assert_eq!(
        input
            .min_dims(&ReduceOptions::all())
            .unwrap()
            .to_vec::<E>()
            .unwrap()[0]
            .bits(),
        E::from_number(-0.0).bits()
    );
    assert_eq!(
        input
            .argmax(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [0]
    );
}

#[test]
fn seeded_ties_and_strided_multi_axis_gradients_match_the_mask_formula() {
    gradient::<f64>();
    gradient::<F16>();
    gradient::<Bf16>();
}

fn gradient<E: Encoding>() {
    // Each logical [2, 3] row has two equal minima and two equal maxima.
    let data: Vec<E> = [1.0, 1.0, 5.0, 7.0, 7.0, 3.0, 2.0, 2.0, 9.0, 8.0, 8.0, 4.0]
        .into_iter()
        .flat_map(|value| [E::from_number(value), E::from_number(100.0)])
        .collect();

    let input = Tensor::from_iter(data, &[2, 2, 3, 2])
        .unwrap()
        .slice(3, SliceRange::new(0, 1))
        .unwrap()
        .squeeze(Some(3))
        .unwrap()
        .requires_grad(true)
        .unwrap();

    for (reduce, expected) in [
        (
            Tensor::min_dims as fn(&Tensor, &ReduceOptions) -> Result<Tensor, TensorError>,
            [
                1.5, 1.5, 0.0, -0.0, -0.0, -2.0, 0.0, 0.0, 0.0, -0.0, -0.0, -0.0,
            ],
        ),
        (
            Tensor::max_dims as fn(&Tensor, &ReduceOptions) -> Result<Tensor, TensorError>,
            [
                0.0, 0.0, 0.0, -0.0, -0.0, -0.0, 0.0, 0.0, 3.0, -1.0, -1.0, -0.0,
            ],
        ),
    ] {
        input.zero_grad().unwrap();

        let seed = Tensor::from_iter(
            [
                E::from_number(3.0),
                E::from_number(50.0),
                E::from_number(-2.0),
                E::from_number(50.0),
            ],
            &[2, 2],
        )
        .unwrap()
        .slice(1, SliceRange::new(0, 1))
        .unwrap()
        .squeeze(Some(1))
        .unwrap();

        reduce(&input, &ReduceOptions::new([0, 2], false))
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..BackwardOptions::default()
            })
            .unwrap();

        let found = input.grad().unwrap().to_vec::<E>().unwrap();
        assert_eq!(
            found.iter().map(|value| value.bits()).collect::<Vec<_>>(),
            expected.map(|value| E::from_number(value).bits())
        );
    }
}

#[test]
fn nan_rows_and_nonfinite_seeds_follow_divide_then_mask() {
    special_gradient::<f64>();
    special_gradient::<F16>();
    special_gradient::<Bf16>();
}

fn special_gradient<E: Encoding>() {
    for reduce in [Tensor::min_dims, Tensor::max_dims] {
        for source in [[E::nan(1), E::nan(2)], [E::from_number(1.0), E::nan(1)]] {
            let input = Tensor::from_slice(&source)
                .unwrap()
                .requires_grad(true)
                .unwrap();

            reduce(&input, &ReduceOptions::all())
                .unwrap()
                .backward()
                .unwrap();

            assert!(
                input
                    .grad()
                    .unwrap()
                    .to_vec::<E>()
                    .unwrap()
                    .iter()
                    .all(|value| value.number().is_nan())
            );
        }

        let input = Tensor::from_slice(&[E::from_number(1.0), E::from_number(1.0)])
            .unwrap()
            .requires_grad(true)
            .unwrap();

        reduce(&input, &ReduceOptions::all())
            .unwrap()
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_iter([E::from_number(f64::INFINITY)], &[]).unwrap()),
                ..BackwardOptions::default()
            })
            .unwrap();

        assert!(
            input
                .grad()
                .unwrap()
                .to_vec::<E>()
                .unwrap()
                .iter()
                .all(|value| value.number() == f64::INFINITY)
        );
    }
}

#[test]
fn half_tie_shares_round_once_to_the_primal_encoding() {
    let half = Tensor::from_slice(&[F16::from_f32(1.0); 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    half.min_dims(&ReduceOptions::all())
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(
        half.grad().unwrap().to_vec::<F16>().unwrap(),
        [F16(0x3555); 3]
    );

    let half = Tensor::from_slice(&[Bf16::from_f32(1.0); 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    half.max_dims(&ReduceOptions::all())
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(
        half.grad().unwrap().to_vec::<Bf16>().unwrap(),
        [Bf16(0x3eab); 3]
    );
}

#[test]
fn forced_real_kernels_and_teams_preserve_offset_and_transposed_results() {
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

                let kernel = format!("{operation}_cpu_{suffix}");
                let runtime = Runtime::builder()
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .dispatch_mode(DispatchMode::force_schedule(
                        (kernel.as_str(), "1.0.0"),
                        (schedule, workers),
                    ))
                    .build()
                    .unwrap();

                runtime.enter(|| {
                    forced::<f64>(operation);
                    forced::<F16>(operation);
                    forced::<Bf16>(operation);
                });
            }
        }
    }
}

fn forced<E: Encoding>(operation: &str) {
    let count = 4 * 32769;
    let input = Tensor::from_slice(&vec![E::from_number(1.0); count + 1])
        .unwrap()
        .slice(0, SliceRange::new(1, count + 1))
        .unwrap()
        .reshape(&[4, 32769])
        .unwrap();
    let transposed = input.transpose(0, 1).unwrap();

    for (input, dim) in [(&input, -1), (&input, 0), (&transposed, -1)] {
        let options = ReduceOptions::new([dim], false);

        match operation {
            "min" | "max" => {
                let result = if operation == "min" {
                    input.min_dims(&options)
                } else {
                    input.max_dims(&options)
                }
                .unwrap();

                assert!(
                    result
                        .to_vec::<E>()
                        .unwrap()
                        .iter()
                        .all(|value| value.bits() == E::from_number(1.0).bits())
                );
            }
            _ => {
                let result = if operation == "argmin" {
                    input.argmin(Some(dim), false)
                } else {
                    input.argmax(Some(dim), false)
                }
                .unwrap();

                assert!(
                    result
                        .to_vec::<i64>()
                        .unwrap()
                        .iter()
                        .all(|&value| value == 0)
                );
            }
        }
    }
}
