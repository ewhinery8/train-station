//! Contract tests of the causal rule, of propagation through the pairs that take part, of
//! the softmax exponential and of the kernel choice for a single query row.

use crate::DispatchMode;
use crate::ops::scaled_dot_product_attention::tests::bits_cases::{
    Case, MaskShape, Masking, Shape,
};
use crate::ops::scaled_dot_product_attention::tests::bits_contract::{Runs, overwrite, seed};
use crate::ops::scaled_dot_product_attention::tests::bits_forward::{kernels, run, runtime};
use crate::ops::scaled_dot_product_attention::tests::bits_operands::{
    Mix, Operand, Storage, differing,
};
use crate::ops::shared::lanes::{F32x1, Lanes};
use crate::ops::shared::math::exp::{exp_lanes, exp_nonpositive};

/// The call's first `count` queries against its first `count` keys.
fn truncated(case: &Case, count: usize) -> Case {
    let (_, keys, depth, values) = case.extents();
    let rows = |operand: &Operand, width: usize| Operand {
        shape: vec![count, width],
        values: operand.values[..count * width].to_vec(),
        storage: Storage::Dense,
    };

    Case {
        prefix: Vec::new(),
        query: rows(&case.query, depth),
        key: rows(&case.key, depth),
        value: rows(&case.value, values),
        mask: case.mask.as_ref().map(|(kind, mask)| {
            let block = (0..count * count)
                .map(|pair| mask.values[pair / count * keys + pair % count])
                .collect();
            (
                *kind,
                Operand {
                    shape: vec![count, count],
                    values: block,
                    storage: Storage::Dense,
                },
            )
        }),
        causal: case.causal,
        scale: case.scale,
        grouped: false,
    }
}

/// The call with everything row `last` cannot reach poisoned: the keys and values after
/// it, and the queries after it.
fn poisoned_after(case: &Case, last: usize) -> Case {
    let (queries, keys, ..) = case.extents();
    let mut poisoned = Case {
        prefix: case.prefix.clone(),
        query: case.query.clone(),
        key: case.key.clone(),
        value: case.value.clone(),
        mask: case.mask.clone(),
        causal: case.causal,
        scale: case.scale,
        grouped: false,
    };
    for key in last + 1..keys {
        overwrite(&mut poisoned.key, (0, key), true);
        overwrite(&mut poisoned.value, (0, key), true);
    }
    for query in last + 1..queries {
        overwrite(&mut poisoned.query, (0, query), true);
    }

    poisoned
}

#[test]
fn a_causal_row_depends_on_nothing_after_it_at_every_place_in_a_group() {
    let runs = Runs::new();
    let (queries, keys, depth, values) = (48, 48, 6, 5);

    for masking in [
        Masking::Causal,
        Masking::CausalBool(MaskShape::Full),
        Masking::CausalFloat(MaskShape::Full),
    ] {
        let case = Case::new(
            Shape::plain((queries, keys, depth, values)),
            (masking, Mix::Plain, 137),
        );
        let plain = seed(&case);
        let whole = runs.check((&case, &plain), &format!("{masking:?}"));

        for last in (16..32).chain([0, 15, 47]) {
            let label = format!("{masking:?} through row {last}");
            let rows = last + 1;

            // Poison after the row, in the operands and in the output gradient.
            let mut seed_rows = Operand {
                shape: vec![queries, values],
                values: plain.clone(),
                storage: Storage::Dense,
            };
            for query in rows..queries {
                overwrite(&mut seed_rows, (0, query), true);
            }
            let poisoned = runs.check((&poisoned_after(&case, last), &seed_rows.values), &label);
            let kept = [
                (&poisoned.output, &whole.output, values),
                (&poisoned.statistics, &whole.statistics, 2),
                (
                    poisoned.gradients[0].as_ref().unwrap(),
                    whole.gradients[0].as_ref().unwrap(),
                    depth,
                ),
            ];
            for (got, want, width) in kept {
                assert_eq!(
                    differing(&got[..rows * width], &want[..rows * width]),
                    0,
                    "{label}"
                );
            }

            // The same rows with the later keys and queries cut away.
            let short = runs.forward((&truncated(&case, rows), false), &label);
            assert_eq!(
                differing(&short.output, &whole.output[..rows * values]),
                0,
                "{label}"
            );
            assert_eq!(
                differing(&short.statistics, &whole.statistics[..rows * 2]),
                0
            );
        }
    }
}

#[test]
fn a_causal_row_depends_on_nothing_after_it_across_a_key_leaf() {
    let runs = Runs::new();
    let (queries, keys, depth, values) = (1030, 1030, 2, 2);
    let case = Case::new(
        Shape::plain((queries, keys, depth, values)),
        (Masking::Causal, Mix::Plain, 139),
    );
    let whole = runs.forward((&case, true), "across a leaf");

    for last in [1022, 1023, 1024, 1025] {
        let label = format!("through row {last}");
        let rows = last + 1;

        let poisoned = runs.forward((&poisoned_after(&case, last), true), &label);
        let short = runs.forward((&truncated(&case, rows), true), &label);
        for result in [&poisoned, &short] {
            let (output, statistics) = (&result.output[..rows * values], &result.statistics);
            assert_eq!(
                differing(output, &whole.output[..rows * values]),
                0,
                "{label}"
            );
            assert_eq!(
                differing(&statistics[..rows * 2], &whole.statistics[..rows * 2]),
                0
            );
        }
    }

    // The query gradients of the rows before the cut, a key leaf and more behind them.
    let plain = seed(&case);
    let whole = runs.check((&case, &plain), "across a leaf");
    for last in [1023, 1024] {
        let label = format!("gradients through row {last}");
        let rows = last + 1;
        let mut seed_rows = Operand {
            shape: vec![queries, values],
            values: plain.clone(),
            storage: Storage::Dense,
        };
        for query in rows..queries {
            overwrite(&mut seed_rows, (0, query), true);
        }

        let poisoned = runs.check((&poisoned_after(&case, last), &seed_rows.values), &label);
        let (got, want) = (
            poisoned.gradients[0].as_ref().unwrap(),
            whole.gradients[0].as_ref().unwrap(),
        );
        assert_eq!(
            differing(&got[..rows * depth], &want[..rows * depth]),
            0,
            "{label}"
        );
    }
}

/// Which rows are NaN in every column, and which columns are NaN in every row.
fn unordered(output: &[f32], values: usize) -> (Vec<bool>, Vec<bool>) {
    let rows = output
        .chunks(values)
        .map(|row| row.iter().all(|value| value.is_nan()))
        .collect();
    let columns = (0..values)
        .map(|column| {
            output
                .iter()
                .skip(column)
                .step_by(values)
                .all(|value| value.is_nan())
        })
        .collect();

    (rows, columns)
}

#[test]
fn a_special_value_reaches_exactly_the_rows_and_columns_its_pairs_take_part_in() {
    let runs = Runs::new();
    let (queries, keys, depth, values) = (9, 12, 4, 6);
    let plain = || {
        Case::new(
            Shape::plain((queries, keys, depth, values)),
            (Masking::Open, Mix::Plain, 149),
        )
    };
    let even: Vec<bool> = (0..queries).map(|row| row % 2 == 0).collect();
    let none = |count: usize| vec![false; count];

    // A NaN value: its column, in every row.
    let mut case = plain();
    case.value.values[3 * values + 2] = f32::NAN;
    let result = runs.check((&case, &seed(&case)), "a NaN value");
    let want: Vec<bool> = (0..values).map(|column| column == 2).collect();
    assert_eq!(unordered(&result.output, values), (none(queries), want));
    assert!(
        result.gradients[2]
            .as_ref()
            .unwrap()
            .iter()
            .all(|value| !value.is_nan())
    );
    assert!(
        result.gradients[0]
            .as_ref()
            .unwrap()
            .iter()
            .all(|value| value.is_nan())
    );

    // An infinite key element: a `+inf` score and a NaN row where the query's element is
    // positive, a `-inf` score with no weight where it is negative.
    let signed = |case: &mut Case, magnitude: f32| {
        for (row, &even) in even.iter().enumerate() {
            case.query.values[row * depth] = if even { magnitude } else { -magnitude };
        }
    };
    let mut case = plain();
    signed(&mut case, 1.0);
    case.key.values[5 * depth] = f32::INFINITY;
    let result = runs.check((&case, &seed(&case)), "an infinite key");
    assert_eq!(
        unordered(&result.output, values),
        (even.clone(), none(values))
    );

    // The same score from finite operands whose product overflows.
    let mut case = plain();
    signed(&mut case, 3.0e38);
    case.key.values[5 * depth] = 3.0e38;
    let result = runs.check((&case, &seed(&case)), "an overflowing score");
    assert_eq!(
        unordered(&result.output, values),
        (even.clone(), none(values))
    );

    // A NaN query element: its row.
    let mut case = plain();
    case.query.values[4 * depth + 1] = f32::NAN;
    let result = runs.check((&case, &seed(&case)), "a NaN query");
    let want: Vec<bool> = (0..queries).map(|row| row == 4).collect();
    assert_eq!(unordered(&result.output, values), (want, none(values)));

    // A NaN key under a mask: the rows the mask lets read it, and no other.
    for masking in [
        Masking::Bool(MaskShape::Full),
        Masking::Float(MaskShape::Full),
    ] {
        let mut case = Case::new(
            Shape::plain((queries, keys, depth, values)),
            (masking, Mix::Plain, 151),
        );
        let (_, mask) = case.mask.as_mut().unwrap();
        for (row, &even) in even.iter().enumerate() {
            // Every row reads key 0; the even rows read key 5 as well.
            mask.values[row * keys] = 0.0;
            mask.values[row * keys + 5] = if even { 0.0 } else { f32::NEG_INFINITY };
        }
        overwrite(&mut case.key, (0, 5), true);
        overwrite(&mut case.value, (0, 5), true);
        let result = runs.check(
            (&case, &seed(&case)),
            &format!("a NaN key under {masking:?}"),
        );
        assert_eq!(unordered(&result.output, values).0, even, "{masking:?}");
    }
}

/// Arguments a softmax forms: the nonpositive numbers down to the underflow bound, by
/// binade, and every float around the bound, the first subnormal result and the switch of
/// the exponent path.
fn arguments() -> Vec<f32> {
    let mut arguments = vec![0.0, -0.0, -f32::MIN_POSITIVE, -1.0e-45, -103.972_08];
    let mut state = 0x9e37_79b9u32;
    for exponent in 0..=133u32 {
        for sample in 0..2048u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let mantissa = match sample {
                0 => 0,
                1 => 0x7f_ffff,
                _ => state >> 9,
            };
            arguments.push(f32::from_bits(1 << 31 | exponent << 23 | mantissa));
        }
    }
    for (low, high) in [(-103.98f32, -103.0f32), (-87.5, -86.3)] {
        arguments.extend((high.to_bits()..=low.to_bits()).map(f32::from_bits));
    }

    arguments.retain(|argument| *argument >= -103.972_084);
    arguments
}

#[test]
fn the_softmax_exponential_has_the_bits_of_the_general_one() {
    let arguments = arguments();
    assert!(arguments.len() > 400_000);

    let general = |argument: f32| {
        let mut result = 0.0f32;
        // SAFETY: the scalar lane stores its one element into the local.
        unsafe { exp_lanes(F32x1::splat(argument)).store(&mut result) };
        result
    };
    for &argument in &arguments {
        let mut result = 0.0f32;
        // SAFETY: as above.
        unsafe { exp_nonpositive(F32x1::splat(argument)).store(&mut result) };
        assert_eq!(
            result.to_bits(),
            general(argument).to_bits(),
            "exp({argument:e})"
        );
    }

    // A NaN argument gives a NaN: its payload is never published.
    for bits in [0x7fc0_0000u32, 0xffc0_0000, 0x7f80_0001, 0xffff_ffff] {
        let mut result = 0.0f32;
        // SAFETY: as above.
        unsafe { exp_nonpositive(F32x1::splat(f32::from_bits(bits))).store(&mut result) };
        assert!(result.is_nan() && general(f32::from_bits(bits)).is_nan());
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        use crate::ops::shared::lanes::F32x8;

        /// # Safety
        /// The host has AVX2 and FMA3.
        #[target_feature(enable = "avx2,fma")]
        unsafe fn eight(arguments: &[f32; 8]) -> [f32; 8] {
            let mut results = [0.0f32; 8];
            // SAFETY: both arrays hold eight elements.
            unsafe { exp_nonpositive(F32x8::load(arguments.as_ptr())).store(results.as_mut_ptr()) };
            results
        }

        for chunk in arguments.as_chunks::<8>().0 {
            // SAFETY: the features were detected.
            let results = unsafe { eight(chunk) };
            for (result, &argument) in results.iter().zip(chunk) {
                assert_eq!(
                    result.to_bits(),
                    general(argument).to_bits(),
                    "exp({argument:e})"
                );
            }
        }
    }
}

#[test]
fn a_single_query_row_runs_the_widest_kernel_of_the_host() {
    let chosen = runtime(DispatchMode::automatic(), 1);
    let shape = Shape {
        extents: (1, 512, 64, 64),
        prefixes: [&[8]; 3],
        storages: [Storage::Dense; 3],
    };
    let case = Case::new(shape, (Masking::Open, Mix::Plain, 157));
    let want = case.solve();

    let got = run(&case, &chosen);
    assert_eq!(differing(&got.output, &want.output), 0);
    let paths = chosen.selected_paths();
    let ran = paths
        .iter()
        .rev()
        .find(|path| path.name.starts_with("attention_cpu_"))
        .expect("an attention kernel ran");
    assert_eq!(ran.name, *kernels().last().unwrap());
}
