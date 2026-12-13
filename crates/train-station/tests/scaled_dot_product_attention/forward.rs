//! Forward values: the default call, every extent form with each mask kind and causal mode,
//! scale and mask classes, IEEE value classes through every operand, and the empty boundary.
use train_station::AttentionOptions;

use super::{
    Call, EMPTY_FORMS, FORMS, MaskValues, SPECIAL, assert_call, bits, finite, float_tensor,
    mask_shapes, runtimes_by_kernel, special,
};

#[test]
fn the_default_call_equals_explicit_default_options_and_every_form_matches_the_definition() {
    let runtimes = runtimes_by_kernel();
    for (index, &(query, key, value)) in FORMS.iter().enumerate() {
        let seed = index as u32 * 10;
        let plain = Call::form((query, key, value), seed);
        assert_call(&runtimes, &format!("form {index}"), &plain);

        // The default method makes the same call as the explicit default options.
        let mut default = plain.clone();
        default.default = true;
        let (_, runtime) = &runtimes[0];
        let (explicit, implicit) = runtime.enter(|| (plain.run(), default.run()));
        assert_eq!(bits(&explicit), bits(&implicit), "form {index}: default");

        let causal = plain
            .clone()
            .with_options(AttentionOptions::new().with_causal(true));
        assert_call(&runtimes, &format!("form {index} causal"), &causal);

        let boolean = plain.clone().with_bool_mask(&mask_shapes(&plain)[1], seed);
        assert_call(&runtimes, &format!("form {index} bool"), &boolean);

        let float = plain
            .clone()
            .with_float_mask(&mask_shapes(&plain)[1], seed + 4);
        assert_call(&runtimes, &format!("form {index} float"), &float);

        // The causal rule composes with an explicit mask of either kind.
        let causal = AttentionOptions::new().with_causal(true);
        for (name, masked) in [("bool", boolean), ("float", float)] {
            let both = masked.with_options(causal);
            assert_call(&runtimes, &format!("form {index} causal {name}"), &both);
        }
    }
}

#[test]
fn explicit_and_negative_scales_follow_the_prescale_definition() {
    let runtimes = runtimes_by_kernel();
    let scales = [
        Some(1.0),
        Some(0.5),
        Some(-0.5),
        Some(0.0),
        Some(-0.0),
        Some(1e-40),
        Some(1e-300),
        Some(1e30),
        Some(f64::NAN),
        Some(f64::INFINITY),
        Some(f64::NEG_INFINITY),
        None,
    ];

    for (index, &(query, key, value)) in FORMS[..5].iter().enumerate() {
        for scale in scales {
            for causal in [false, true] {
                let options = AttentionOptions::new()
                    .with_scale(scale)
                    .with_causal(causal);
                let call = Call::form((query, key, value), index as u32).with_options(options);
                assert_call(
                    &runtimes,
                    &format!("form {index} {scale:?} {causal}"),
                    &call,
                );
            }
        }
    }
}

#[test]
fn bool_and_float_masks_of_every_broadcast_shape_follow_the_definition() {
    let runtimes = runtimes_by_kernel();
    for (index, &(query, key, value)) in FORMS[1..5].iter().enumerate() {
        let plain = Call::form((query, key, value), index as u32 + 40);
        for (position, shape) in mask_shapes(&plain).iter().enumerate() {
            let boolean = plain.clone().with_bool_mask(shape, position as u32);
            assert_call(&runtimes, &format!("bool {index} {shape:?}"), &boolean);
            let float = plain.clone().with_float_mask(shape, position as u32 + 9);
            assert_call(&runtimes, &format!("float {index} {shape:?}"), &float);
            let scaled = float.with_options(AttentionOptions::new().with_scale(Some(0.25)));
            assert_call(
                &runtimes,
                &format!("scaled float {index} {shape:?}"),
                &scaled,
            );
        }
    }
}

#[test]
fn mask_value_classes_exclude_add_or_propagate() {
    let runtimes = runtimes_by_kernel();
    let plain = Call::form((&[3, 5], &[7, 5], &[7, 4]), 70);
    for class in 0..SPECIAL.len() {
        for position in [0, 8, 20] {
            let mut values = vec![0.0f32; 21];
            values[position] = special(class);
            let mut call = plain.clone();
            call.mask = Some((vec![3, 7], MaskValues::Float(values)));
            assert_call(&runtimes, &format!("class {class} at {position}"), &call);
        }
    }

    // Large finite and infinite additive masks, one row fully masked and one partly.
    for fill in [-1e30f32, 1e30, f32::NEG_INFINITY, -3.0e38] {
        let mut values = finite(21, 71);
        values[..7].fill(fill);
        values[9] = f32::NEG_INFINITY;
        let mut call = plain.clone();
        call.mask = Some((vec![3, 7], MaskValues::Float(values)));
        assert_call(&runtimes, &format!("fill {fill:e}"), &call);
    }

    // Boolean masks that are all false, all true, one row false and one key false.
    for pattern in 0..4 {
        let values = (0..21)
            .map(|index| match pattern {
                0 => false,
                1 => true,
                2 => index / 7 != 1,
                _ => index % 7 != 3,
            })
            .collect();
        let mut call = plain.clone();
        call.mask = Some((vec![3, 7], MaskValues::Bool(values)));
        assert_call(&runtimes, &format!("bool pattern {pattern}"), &call);
    }

    // A value behind a false mask element is never read, whatever it holds; behind a true one
    // it takes part.
    for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let mut call = plain.clone().with_bool_mask(&[3, 7], 2);
        call.value.values[9] = value;
        assert_call(&runtimes, &format!("masked value {value}"), &call);
    }
}

#[test]
fn ieee_value_classes_through_query_key_and_value_follow_the_definition() {
    let runtimes = runtimes_by_kernel();
    for &(query, key, value) in &FORMS[1..3] {
        let plain = Call::form((query, key, value), 90);
        for operand in 0..3 {
            for class in 0..SPECIAL.len() {
                for position in [0, 6] {
                    let mut call = plain.clone();
                    let target = match operand {
                        0 => &mut call.query,
                        1 => &mut call.key,
                        _ => &mut call.value,
                    };

                    // The largest finite value overflows the F32 scores; use a large one.
                    target.values[position] = if operand < 2 && class == 9 {
                        1e18
                    } else {
                        special(class)
                    };
                    assert_call(
                        &runtimes,
                        &format!("operand {operand} class {class} at {position}"),
                        &call,
                    );
                }
            }
        }
    }
}

#[test]
fn huge_tiny_tied_and_constant_scores_keep_the_row_maximum_and_the_online_sums() {
    let runtimes = runtimes_by_kernel();
    for keys in [7usize, 1023, 1025, 2049] {
        let shapes: [&[usize]; 3] = [&[3, 4], &[keys, 4], &[keys, 3]];
        let plain = Call::form((shapes[0], shapes[1], shapes[2]), 3);
        // Large scores: a one-hot row at every magnitude up to the F32 range.
        for magnitude in [1e3f32, 1e8, 1e15] {
            let mut call = plain.clone();
            call.query
                .values
                .iter_mut()
                .for_each(|value| *value *= magnitude);
            assert_call(
                &runtimes,
                &format!("keys {keys} scaled {magnitude:e}"),
                &call,
            );
        }

        // Tiny scores: every weight is nearly equal.
        let mut tiny = plain.clone();
        tiny.query
            .values
            .iter_mut()
            .for_each(|value| *value *= 1e-30);
        assert_call(&runtimes, &format!("keys {keys} tiny"), &tiny);

        // Identical key rows tie exactly, so every weight is `1 / keys`, at any magnitude.
        for magnitude in [1.0f32, 1e15] {
            let mut tied = plain.clone();
            let row = tied.key.values[..4].to_vec();
            for chunk in tied.key.values.chunks_mut(4) {
                chunk.copy_from_slice(&row);
            }
            tied.query
                .values
                .iter_mut()
                .for_each(|value| *value *= magnitude);
            assert_call(&runtimes, &format!("keys {keys} tied {magnitude:e}"), &tied);
        }

        // Constant queries and keys of zero: every score is zero.
        let mut zero = plain.clone();
        zero.query.values.fill(0.0);
        assert_call(&runtimes, &format!("keys {keys} zero"), &zero);
    }
}

#[test]
fn empty_boundaries_are_zero_unless_an_operand_is_nonfinite_and_masks_are_unused() {
    let runtimes = runtimes_by_kernel();
    for (index, &(query, key, value)) in EMPTY_FORMS.iter().enumerate() {
        let plain = Call::form((query, key, value), index as u32);
        assert_call(&runtimes, &format!("empty {index}"), &plain);
        let mut default = plain.clone();
        default.default = true;
        assert_call(&runtimes, &format!("empty {index} default"), &default);
        let scaled = plain
            .clone()
            .with_options(AttentionOptions::new().with_scale(Some(0.5)));
        assert_call(&runtimes, &format!("empty {index} scaled"), &scaled);

        // A mask has no use here, whatever its values.
        let boolean = plain.clone().with_bool_mask(&[1], 1);
        assert_call(&runtimes, &format!("empty {index} bool"), &boolean);
        let float = plain.clone().with_float_mask(&[1], 1);
        assert_call(&runtimes, &format!("empty {index} float"), &float);

        // A nonfinite operand element makes every output element NaN.
        for operand in 0..3 {
            let mut call = plain.clone();
            let target = match operand {
                0 => &mut call.query,
                1 => &mut call.key,
                _ => &mut call.value,
            };
            if let Some(first) = target.values.first_mut() {
                *first = f32::INFINITY;
                assert_call(
                    &runtimes,
                    &format!("empty {index} infinity {operand}"),
                    &call,
                );
            }
        }
    }

    // The all-empty tensor result is a fresh tensor of the output shape.
    let query = float_tensor(&[], &[2, 0]);
    let output = query
        .scaled_dot_product_attention(&float_tensor(&[], &[0, 0]), &float_tensor(&[], &[0, 3]))
        .unwrap();
    assert_eq!(output.shape(), [2, 3]);
    assert_eq!(output.to_vec::<f32>().unwrap(), [0.0; 6]);
}
