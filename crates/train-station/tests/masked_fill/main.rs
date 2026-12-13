//! `masked_fill_` selection, IEEE and error contract on the public API, for the functional
//! operation and the in-place method separately; gradients are in `gradient`.
mod gradient;

use std::collections::BTreeSet;

use train_station::kernel::DispatchMode;
use train_station::ops::MaskedFill;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{
    Bool, BuiltinCpuProvider, ErrorKind, Runtime, SliceRange, Tensor, TensorError,
};

/// NaN payloads of both signs, both infinities, both zeros, a subnormal and finite values.
const SPECIAL: [u32; 10] = [
    0x7fc12345,
    0xff812345,
    0x7f800000,
    0xff800000,
    0,
    0x8000_0000,
    1,
    0x3f80_0000,
    0xc049_0fdb,
    0x7f7f_ffff,
];

const KERNEL: &str = "masked_fill_cpu";

/// One runtime per worker budget, each forcing the one masked_fill kernel, plus the automatic choice.
fn runtimes() -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut runtimes = Vec::new();
    for dispatch in [
        DispatchMode::automatic(),
        DispatchMode::force(KERNEL, "1.0.0"),
    ] {
        for workers in [1, 4] {
            runtimes.push(
                Runtime::builder()
                    .fusion(false)
                    .cpu_features(host)
                    .dispatch_mode(dispatch.clone())
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .dispatch_trace_limit(64)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap(),
            );
        }
    }

    runtimes
}

fn pattern(count: usize, offset: usize) -> Vec<f32> {
    (0..count)
        .map(|index| f32::from_bits(SPECIAL[(index * 3 + offset) % SPECIAL.len()]))
        .collect()
}

fn flags(count: usize, salt: usize) -> Vec<u8> {
    (0..count)
        .map(|index| u8::from(!(index * 5 + salt).is_multiple_of(3)))
        .collect()
}

fn float_tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn bool_tensor(values: &[u8], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied().map(Bool), shape).unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// The functional operation: a packed copy of the target with `value` where the mask is true.
fn functional(target: &Tensor, mask: &Tensor, value: f32) -> Result<Tensor, TensorError> {
    target.apply_inputs(MaskedFill::new(value), &[mask])
}

/// Row-major offset into a mask of `mask_shape` for flat index `flat` of the target `target_shape`.
fn mask_index(mask_shape: &[usize], target_shape: &[usize], flat: usize) -> usize {
    let skipped = target_shape.len() - mask_shape.len();
    let mut rest = flat;
    let mut stride = 1;
    let mut index = 0;

    for axis in (0..target_shape.len()).rev() {
        let coordinate = rest % target_shape[axis];
        rest /= target_shape[axis];

        if axis >= skipped {
            let own = mask_shape[axis - skipped];
            if own != 1 {
                index += coordinate * stride;
            }
            stride *= own;
        }
    }

    index
}

/// Fill written from the definition, not from the library's strides.
fn reference(target: (&[usize], &[f32]), mask: (&[usize], &[u8]), value: f32) -> Vec<u32> {
    (0..target.1.len())
        .map(|flat| {
            if mask.1[mask_index(mask.0, target.0, flat)] != 0 {
                value.to_bits()
            } else {
                target.1[flat].to_bits()
            }
        })
        .collect()
}

/// Both entry points against the expected bits; the target handle and its source stay intact
/// under the functional form and only this handle is rebound under the in-place form.
fn assert_fill(target: &Tensor, (mask, value): (&Tensor, f32), expected: &[u32]) {
    let before = bits(target);

    let filled = functional(target, mask, value).unwrap();
    assert_eq!(filled.shape(), target.shape());
    assert_eq!(bits(&filled), expected);
    assert_eq!(bits(target), before);

    let mut rebound = target.clone();
    rebound.masked_fill_(mask, value).unwrap();
    assert_eq!(rebound.shape(), target.shape());
    assert_eq!(bits(&rebound), expected);
    assert_eq!(bits(target), before);
}

#[test]
fn fill_matches_the_definition_for_every_shape_and_value_class() {
    let packed_lengths = [1usize, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 4099];
    let mut cases: Vec<[Vec<usize>; 2]> = packed_lengths
        .iter()
        .map(|&length| [vec![length], vec![length]])
        .collect();
    let shaped: [[&[usize]; 2]; 11] = [
        // Rank zero, a one-element mask beside vectors and empty targets.
        [&[], &[]],
        [&[4], &[1]],
        [&[0, 3], &[3]],
        [&[0], &[]],
        [&[3, 0], &[1]],
        [&[0], &[0]],
        // Broadcast on one side only: leading axes, inner axes and both.
        [&[3, 4], &[4]],
        [&[3, 4], &[3, 1]],
        [&[2, 3, 4], &[3, 1]],
        [&[2, 1, 5], &[2, 1, 1]],
        // A heap-rank shape (rank 9 > 8) with a broadcast mask.
        [&[2, 1, 2, 1, 2, 1, 2, 1, 3], &[2, 1, 1, 1, 2, 1, 1, 1, 3]],
    ];
    cases.extend(shaped.map(|shapes| shapes.map(<[usize]>::to_vec)));

    let values = SPECIAL.map(f32::from_bits);
    let mut reached = BTreeSet::new();
    for runtime in runtimes() {
        runtime.clear_selected_paths();
        runtime.enter(|| {
            for [target_shape, mask_shape] in &cases {
                let count = |shape: &[usize]| shape.iter().product::<usize>();
                let target_values = pattern(count(target_shape), 0);
                let mask_values = flags(count(mask_shape), 1);
                let target = float_tensor(&target_values, target_shape);
                let mask = bool_tensor(&mask_values, mask_shape);

                for value in values {
                    let expected = reference(
                        (target_shape, &target_values),
                        (mask_shape, &mask_values),
                        value,
                    );
                    assert_fill(&target, (&mask, value), &expected);
                }
            }
        });

        reached.extend(runtime.selected_paths().iter().map(|path| path.name));
    }

    assert!(reached.contains(KERNEL), "{KERNEL} was not selected");
}

#[test]
fn every_value_class_survives_selected_and_unselected_positions_bitwise() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let target = float_tensor(
                &[f32::from_bits(0xff81_2345), -0.0, f32::INFINITY, 1.0],
                &[4],
            );

            let none = bool_tensor(&[0; 4], &[4]);
            assert_fill(&target, (&none, f32::NAN), &bits(&target));

            let all = bool_tensor(&[1; 4], &[4]);
            for value in SPECIAL.map(f32::from_bits) {
                assert_fill(&target, (&all, value), &[value.to_bits(); 4]);
            }

            // Signed zero and a NaN payload stay distinct between the kept and the written side.
            let mixed = bool_tensor(&[0, 1, 0, 1], &[4]);
            assert_fill(
                &target,
                (&mixed, f32::from_bits(0x7fc1_2345)),
                &[0xff81_2345, 0x7fc1_2345, 0x7f80_0000, 0x7fc1_2345],
            );
        });
    }
}

#[test]
fn strided_offset_and_expanded_operands_fill_in_logical_order() {
    let target_base = pattern(6, 0);
    let mask_base = flags(9, 2);
    // target: a [3, 2] base transposed to [2, 3].
    let target_logical: Vec<f32> = (0..6)
        .map(|flat| target_base[(flat % 3) * 2 + flat / 3])
        .collect();
    // mask: row 2 of a [3, 3] base, a byte-offset [1, 3] view.
    let mask_logical = mask_base[6..9].to_vec();
    // target: rows 1..3 of a [3, 2] base, a byte-offset [2, 2] view.
    let offset_logical = target_base[2..6].to_vec();
    let mask_columns = flags(4, 0);
    let transposed_logical: Vec<u8> = (0..4)
        .map(|flat| mask_columns[(flat % 2) * 2 + flat / 2])
        .collect();

    for runtime in runtimes() {
        runtime.enter(|| {
            let transposed = float_tensor(&target_base, &[3, 2]).transpose(0, 1).unwrap();
            let offset_mask = bool_tensor(&mask_base, &[3, 3])
                .slice(0, SliceRange::new(2, 3))
                .unwrap();

            let expected = reference((&[2, 3], &target_logical), (&[1, 3], &mask_logical), -1.5);
            assert_fill(&transposed, (&offset_mask, -1.5), &expected);

            let offset_target = float_tensor(&target_base, &[3, 2])
                .slice(0, SliceRange::new(1, 3))
                .unwrap();
            let transposed_mask = bool_tensor(&mask_columns, &[2, 2]).transpose(0, 1).unwrap();

            let expected = reference(
                (&[2, 2], &offset_logical),
                (&[2, 2], &transposed_logical),
                f32::NEG_INFINITY,
            );
            assert_fill(
                &offset_target,
                (&transposed_mask, f32::NEG_INFINITY),
                &expected,
            );

            // A stride-zero expanded mask over a target with a size-one leading axis.
            let expanded = bool_tensor(&[1, 0, 1], &[3])
                .unsqueeze(0)
                .unwrap()
                .expand(&[4, 3])
                .unwrap();
            let target = float_tensor(&pattern(12, 3), &[4, 3]);
            let expected = reference((&[4, 3], &pattern(12, 3)), (&[3], &[1, 0, 1]), 0.25);
            assert_fill(&target, (&expanded, 0.25), &expected);
        });
    }
}

#[test]
fn misuse_is_refused_by_kind_in_both_entry_points() {
    let target = float_tensor(&[1.0, 2.0], &[2]);
    let kind = |result: Result<Tensor, TensorError>| result.map(|_| ()).unwrap_err().kind();
    let in_place = |target: &Tensor, mask: &Tensor| {
        let mut copy = target.clone();
        copy.masked_fill_(mask, 9.0).unwrap_err().kind()
    };

    let not_bool = float_tensor(&[1.0, 0.0], &[2]);
    let integers = Tensor::from_slice(&[1i64, 0]).unwrap();
    for mask in [&not_bool, &integers] {
        assert_eq!(kind(functional(&target, mask, 9.0)), ErrorKind::Dtype);
        assert_eq!(in_place(&target, mask), ErrorKind::Dtype);
    }

    let integer_target = Tensor::from_slice(&[1i64, 2]).unwrap();
    let mask = bool_tensor(&[1, 0], &[2]);
    assert_eq!(
        functional(&integer_target, &mask, 9.0)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [9, 2]
    );

    let mut rebound = integer_target.clone();
    rebound.masked_fill_(&mask, 9.0).unwrap();
    assert_eq!(rebound.to_vec::<i64>().unwrap(), [9, 2]);
    assert_eq!(integer_target.to_vec::<i64>().unwrap(), [1, 2]);

    // The target never expands: a mask with more elements, or a larger extent, is refused in
    // both entry points. ATen's out-of-place `masked_fill` broadcasts the target instead; this
    // library exposes only the in-place contract and its functional form (scope disposition).
    for (target_shape, mask_shape) in [
        (&[3][..], &[2, 3][..]),
        (&[3], &[4]),
        (&[2, 3], &[2, 2, 3]),
        (&[], &[1]),
        (&[2, 1], &[2, 3]),
    ] {
        let count = |shape: &[usize]| shape.iter().product::<usize>();
        let target = float_tensor(&vec![0.5; count(target_shape)], target_shape);
        let mask = bool_tensor(&vec![1; count(mask_shape)], mask_shape);
        assert_eq!(kind(functional(&target, &mask, 9.0)), ErrorKind::Shape);
        assert_eq!(in_place(&target, &mask), ErrorKind::Shape);
    }
}

#[test]
fn a_failed_in_place_fill_keeps_the_handle_its_aliases_and_a_valid_producer_retries() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let original = float_tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
            let alias = original.transpose(0, 1).unwrap();
            let mut target = original.clone();

            for (mask, kind) in [
                (bool_tensor(&[1; 8], &[2, 2, 2]), ErrorKind::Shape),
                (float_tensor(&[1.0, 0.0], &[2]), ErrorKind::Dtype),
            ] {
                assert_eq!(target.masked_fill_(&mask, 9.0).unwrap_err().kind(), kind);
                assert_eq!(bits(&target), bits(&original));
            }

            // A mask whose producer fails, even where the mask would select nothing.
            let source = float_tensor(&[1.0, 1.0], &[2]);
            let failing = source
                .gather(0, &Tensor::from_slice(&[0i64, 9]).unwrap())
                .unwrap();
            let bad_mask = failing.eq(&failing).unwrap();
            let outcome = target
                .masked_fill_(&bad_mask, 9.0)
                .and_then(|()| target.to_vec::<f32>());

            assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Index);
            assert_eq!(bits(&target), bits(&original));

            // The handle, the original and its alias still work; a good call rebinds only this handle.
            target
                .masked_fill_(&bool_tensor(&[1, 0], &[2]), 0.0)
                .unwrap();
            assert_eq!(target.to_vec::<f32>().unwrap(), [0.0, 2.0, 0.0, 4.0]);
            assert_eq!(original.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
            assert_eq!(alias.to_vec::<f32>().unwrap(), [1.0, 3.0, 2.0, 4.0]);
        });
    }
}
