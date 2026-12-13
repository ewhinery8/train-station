use crate::dtype::{Bf16, Bool, C64, C128, Element, F16};
use crate::ops::masked_fill::{MaskedFill, MaskedFillValue};
use crate::ops::masked_scatter::MaskedScatter;
use crate::ops::masked_select::blocks::BLOCK;
use crate::ops::shared::tests::test_support::{flags, forced, teams};
use crate::{BackwardOptions, ErrorKind, SliceRange, Tensor};

fn encoded<T: Element>(values: &[T]) -> &[u8] {
    // SAFETY: these tests pass built-in padding-free element encodings only.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn same<T: Element>(tensor: &Tensor, expected: &[T]) {
    assert_eq!(tensor.dtype().identity(), T::descriptor().identity());
    assert_eq!(encoded(&tensor.to_vec::<T>().unwrap()), encoded(expected));
}

fn forward<T: Element + Into<MaskedFillValue>>(edges: &[T], fill: T) {
    for count in [0, 1, 17, BLOCK + 1] {
        let values: Vec<T> = (0..count).map(|index| edges[index % edges.len()]).collect();
        let selected: Vec<bool> = (0..count).map(|index| index % 3 != 1).collect();
        let input = Tensor::from_slice(&values).unwrap();
        let mask = flags(&selected, &[count]);

        let picked: Vec<T> = values
            .iter()
            .zip(&selected)
            .filter_map(|(&value, &selected)| selected.then_some(value))
            .collect();
        same(&input.masked_select(&mask).unwrap(), &picked);

        let mut target = input.clone();
        target.masked_fill_(&mask, fill).unwrap();
        let expected: Vec<T> = values
            .iter()
            .zip(&selected)
            .map(|(&value, &selected)| if selected { fill } else { value })
            .collect();
        same(&target, &expected);
        same(&input.masked_fill(&mask, fill).unwrap(), &expected);

        let expanded = input
            .masked_fill(&flags(&[true, false], &[2, 1]), fill)
            .unwrap();
        assert_eq!(expanded.shape(), &[2, count]);
        let expected = vec![fill; count]
            .into_iter()
            .chain(values.iter().copied())
            .collect::<Vec<_>>();
        same(&expanded, &expected);
        same(&input, &values);

        let replacement: Vec<T> = values.iter().rev().copied().collect();
        let mut source = replacement.iter();
        let expected: Vec<T> = values
            .iter()
            .zip(&selected)
            .map(|(&value, &selected)| {
                if selected {
                    *source.next().unwrap()
                } else {
                    value
                }
            })
            .collect();
        target = input.clone();
        target
            .masked_scatter_(&mask, &Tensor::from_slice(&replacement).unwrap())
            .unwrap();
        same(&target, &expected);
    }

    let source = Tensor::from_slice(edges).unwrap();
    let mut scalar = Tensor::scalar(fill).unwrap();
    scalar.masked_fill_(&flags(&[true], &[]), fill).unwrap();
    same(&scalar, &[fill]);
    let broadcast = source.masked_select(&flags(&[true], &[])).unwrap();
    same(&broadcast, edges);
    same::<T>(&source.masked_select(&flags(&[false], &[])).unwrap(), &[]);
}

#[test]
fn every_dtype_keeps_exact_encodings_at_empty_singleton_tail_and_block_boundaries() {
    forward(
        &[0.0f32, -0.0, f32::from_bits(1), f32::INFINITY, f32::NAN],
        -0.0,
    );
    forward(
        &[0.0f64, -0.0, f64::from_bits(1), f64::INFINITY, f64::NAN],
        1.0 + f64::EPSILON,
    );
    forward(
        &[
            F16::from_bits(0x8000),
            F16::from_bits(1),
            F16::from_bits(0x7c00),
            F16::from_bits(0x7e55),
        ],
        F16::from_f32(1.5),
    );
    forward(
        &[
            Bf16::from_bits(0x8000),
            Bf16::from_bits(1),
            Bf16::from_bits(0x7f80),
            Bf16::from_bits(0x7fc5),
        ],
        Bf16::from_f32(1.5),
    );
    forward(
        &[
            C64::new(-0.0, f32::from_bits(1)),
            C64::new(f32::NAN, f32::INFINITY),
        ],
        C64::new(1.5, -0.5),
    );
    forward(
        &[
            C128::new(-0.0, f64::from_bits(1)),
            C128::new(f64::NAN, f64::INFINITY),
        ],
        C128::new(1.0 + f64::EPSILON, -0.5),
    );
    forward(&[Bool(0), Bool(1)], Bool(1));

    macro_rules! integers {
        ($($type:ty),+) => {$( forward(&[<$type>::MIN, 0, <$type>::MAX], <$type>::MAX); )+};
    }
    integers!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);
}

fn gradient<T: Element>(values: &[T; 6], zero: T, sum: T) {
    let mask = flags(&[true, false, true, false, true, false], &[6]);
    let leaf = Tensor::from_slice(values)
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let output = leaf.apply_inputs(MaskedFill::new(0.0), &[&mask]).unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(values).unwrap()),
            retain: false,
        })
        .unwrap();
    same(
        &leaf.grad().unwrap(),
        &[zero, values[1], zero, values[3], zero, values[5]],
    );

    let leaf = Tensor::scalar(values[0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let selected = leaf.masked_select(&mask).unwrap();
    selected
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&values[..3]).unwrap()),
            retain: false,
        })
        .unwrap();
    same(&leaf.grad().unwrap(), &[sum]);

    let leaf = Tensor::scalar(values[0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    leaf.masked_select(&flags(&[false; 6], &[6]))
        .unwrap()
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice::<T>(&[]).unwrap()),
            retain: false,
        })
        .unwrap();
    same(&leaf.grad().unwrap(), &[zero]);

    for (target_tracked, source_tracked) in [(true, true), (true, false), (false, true)] {
        let target = Tensor::from_slice(values)
            .unwrap()
            .requires_grad(target_tracked)
            .unwrap();
        let source = Tensor::from_slice(values)
            .unwrap()
            .requires_grad(source_tracked)
            .unwrap();

        let output = target
            .apply_inputs(MaskedScatter::new(), &[&mask, &source])
            .unwrap();
        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(values).unwrap()),
                retain: false,
            })
            .unwrap();

        if target_tracked {
            same(
                &target.grad().unwrap(),
                &[zero, values[1], zero, values[3], zero, values[5]],
            );
        }
        if source_tracked {
            same(
                &source.grad().unwrap(),
                &[values[0], values[2], values[4], zero, zero, zero],
            );
        }
    }
}

#[test]
fn seeded_adjoints_preserve_primal_dtypes_broadcast_sums_and_requested_edges() {
    let values = [0.5f32, -2.0, 1.25, 7.0, -0.5, 8.0];
    gradient(&values, 0.0, -0.25);
    gradient(&values.map(f64::from), 0.0f64, -0.25);
    gradient(
        &values.map(F16::from_f32),
        F16::from_f32(0.0),
        F16::from_f32(-0.25),
    );
    gradient(
        &values.map(Bf16::from_f32),
        Bf16::from_f32(0.0),
        Bf16::from_f32(-0.25),
    );
    gradient(
        &values.map(|value| C64::new(value, -0.5 * value)),
        C64::new(0.0, 0.0),
        C64::new(-0.25, 0.125),
    );
    gradient(
        &values.map(|value| C128::new(f64::from(value), -0.5 * f64::from(value))),
        C128::new(0.0, 0.0),
        C128::new(-0.25, 0.125),
    );
}

#[test]
fn typed_scalar_conversion_errors_leave_snapshots_unchanged() {
    let mask = flags(&[true, false], &[2]);
    let mut target = Tensor::from_slice(&[0i8, 7]).unwrap();
    target.masked_fill_(&mask, 2.75f64).unwrap();
    same(&target, &[2i8, 7]);

    for value in [128.0, -129.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            target.masked_fill_(&mask, value).unwrap_err().kind(),
            ErrorKind::Dtype
        );
        same(&target, &[2i8, 7]);
    }

    let mut unsigned = Tensor::from_slice(&[0u8, 3]).unwrap();
    unsigned.masked_fill_(&mask, -1i64).unwrap();
    same(&unsigned, &[255u8, 3]);
    assert!(unsigned.masked_fill_(&mask, -1.0f64).is_err());

    let mut half = Tensor::from_slice(&[F16::from_f32(1.0); 2]).unwrap();
    assert!(half.masked_fill_(&mask, 65505.0f64).is_err());

    let mut real = Tensor::from_slice(&[1.0f64; 2]).unwrap();
    assert!(real.masked_fill_(&mask, C128::new(1.0, 1.0)).is_err());

    let mut boolean = Tensor::from_bool_slice(&[false, false]).unwrap();
    boolean.masked_fill_(&mask, C64::new(0.0, 1.0)).unwrap();
    same(&boolean, &[Bool(1), Bool(0)]);
}

#[test]
fn wide_encodings_follow_strides_offsets_and_forced_teams() {
    for kernel in ["masked_fill_cpu", "masked_select_cpu", "masked_scatter_cpu"] {
        for (schedule, workers) in teams() {
            let runtime = forced(kernel, schedule, workers);
            runtime.enter(|| {
                let values: Vec<C128> = (0..131_080)
                    .map(|value| C128::new(value as f64, -(value as f64)))
                    .collect();

                let input = Tensor::from_slice(&values)
                    .unwrap()
                    .slice(0, SliceRange::new(1, 131_073))
                    .unwrap();
                let input = input.reshape(&[256, 512]).unwrap().transpose(0, 1).unwrap();

                let mask = flags(
                    &(0..131_072).map(|value| value % 3 == 0).collect::<Vec<_>>(),
                    &[512, 256],
                );

                let logical = input.to_vec::<C128>().unwrap();
                let picked: Vec<C128> = logical.iter().step_by(3).copied().collect();

                match kernel {
                    "masked_select_cpu" => same(&input.masked_select(&mask).unwrap(), &picked),
                    "masked_fill_cpu" => {
                        let mut target = input.clone();
                        target.masked_fill_(&mask, C128::new(0.5, -0.25)).unwrap();
                        same(
                            &target,
                            &logical
                                .iter()
                                .enumerate()
                                .map(|(i, &value)| {
                                    if i % 3 == 0 {
                                        C128::new(0.5, -0.25)
                                    } else {
                                        value
                                    }
                                })
                                .collect::<Vec<_>>(),
                        );
                    }
                    _ => {
                        let mut target = input.clone();
                        target.masked_scatter_(&mask, &input).unwrap();
                        let mut replacements = logical.iter();
                        same(
                            &target,
                            &logical
                                .iter()
                                .enumerate()
                                .map(|(i, &value)| {
                                    if i % 3 == 0 {
                                        *replacements.next().unwrap()
                                    } else {
                                        value
                                    }
                                })
                                .collect::<Vec<_>>(),
                        );
                    }
                }
            });
        }
    }
}
