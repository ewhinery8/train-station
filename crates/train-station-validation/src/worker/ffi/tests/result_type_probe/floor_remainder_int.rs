//! Direct native observations of the integer floor `remainder` (`at::remainder`) on the rows of
//! the integer table, distinct from the candidate (which answers integers). Every row is
//! classified against its independent expectation.

use std::{mem::size_of, ptr};

use crate::correctness::floor_remainder_int::{Outcome, Row, rows};
use crate::fixture::FixtureDtype;
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeContext,
    PART_METADATA, PART_VALUES, RunDescriptor,
};
use crate::worker::native::{decode_shape, owned_literal_inputs};
use crate::worker::{EncodedTensor, RecipeId};

/// What native `at::remainder` did with one row, against the independent expectation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Observation {
    /// A value equal to the expectation (dtype, shape, bytes; a NaN equals any NaN).
    Agrees,
    /// A value of another dtype: the recorded i16 promotion divergence of a Bool beside `i8`/`i16`.
    OtherDtype,
    /// The vector lane's NaN at a finite pair whose float quotient overflows:
    /// every differing element is a native NaN where the expectation is not.
    WideQuotientNan,
    /// Any other difference of a value: a native disagreement with the oracle.
    Differs,
    /// A refusal where the expectation is a value.
    Refuses,
    /// A refusal where the expectation is a rejected pair or a dtype error.
    RefusesAsExpected,
    /// A value where the expectation is a rejection.
    Answers,
}

/// Row counts per observation, with those the table expects LibTorch to answer set apart.
#[derive(Debug, Default, Eq, PartialEq)]
struct Counts {
    agrees: usize,
    other_dtype: usize,
    wide_quotient_nan: usize,
    differs: usize,
    refuses: usize,
    refuses_as_expected: usize,
    answers: usize,
    /// Rows flagged `native` (LibTorch answers) that did not agree or refuse as expected.
    flagged_mismatches: usize,
}

/// The dtype and values of the single result, or `None` when the native call failed.
fn run(row: &Row, context: &NativeContext) -> Option<(&'static str, EncodedTensor)> {
    let owned = owned_literal_inputs(&row.fixture, 0).ok()?;
    let before = owned._bytes.clone();
    let case = context
        .prepare(&CaseDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<CaseDescriptor>() as u32,
            recipe_id: RecipeId::Remainder.as_u32(),
            input_count: owned.descriptors.len() as u32,
            inputs: owned.descriptors.as_ptr(),
            attributes: ptr::null(),
            attributes_bytes: 0,
        })
        .ok()?;
    let result = case.run(&RunDescriptor::forward()).ok()?;

    let metadata = result
        .export(ExportQuery {
            ordinal: 0,
            part: PART_METADATA,
        })
        .ok()?;

    let code = u32::from_le_bytes(metadata[..4].try_into().unwrap());
    let dtype = FixtureDtype::coded(code).unwrap().name;
    let shape = decode_shape(&metadata).unwrap();

    let bytes = result
        .export(ExportQuery {
            ordinal: 0,
            part: PART_VALUES,
        })
        .ok()?;
    assert_eq!(owned._bytes, before, "{} source state", row.name);

    Some((dtype, EncodedTensor::new(shape, bytes)))
}

fn agrees(row: &Row, (dtype, actual): (&str, &EncodedTensor)) -> bool {
    let Outcome::Value {
        dtype: want_dtype,
        shape,
        bytes,
        float_width,
    } = &row.outcome
    else {
        return false;
    };

    let width = (*float_width).max(1);
    let is_nan = |element: &[u8]| match float_width {
        4 => f32::from_le_bytes(element.try_into().unwrap()).is_nan(),
        8 => f64::from_le_bytes(element.try_into().unwrap()).is_nan(),
        _ => false,
    };

    dtype == *want_dtype
        && actual
            .shape()
            .iter()
            .map(|&dim| dim as usize)
            .eq(shape.iter().copied())
        && actual.bytes().len() == bytes.len()
        && (actual.bytes() == bytes.as_slice()
            || (*float_width != 0
                && actual
                    .bytes()
                    .chunks_exact(width)
                    .zip(bytes.chunks_exact(width))
                    .all(|(got, want)| got == want || (is_nan(got) && is_nan(want)))))
}

/// How a native value that is not the expectation differs from it.
fn difference(row: &Row, (dtype, actual): (&str, &EncodedTensor)) -> Observation {
    let Outcome::Value {
        dtype: want_dtype,
        bytes,
        float_width,
        ..
    } = &row.outcome
    else {
        unreachable!("a value row");
    };
    if dtype != *want_dtype {
        return Observation::OtherDtype;
    }

    let width = *float_width;
    let is_nan = |element: &[u8]| match width {
        4 => f32::from_le_bytes(element.try_into().unwrap()).is_nan(),
        _ => f64::from_le_bytes(element.try_into().unwrap()).is_nan(),
    };

    if width == 0 || actual.bytes().len() != bytes.len() {
        return Observation::Differs;
    }

    let only_nan_lanes = actual
        .bytes()
        .chunks_exact(width)
        .zip(bytes.chunks_exact(width))
        .filter(|(got, want)| got != want && !(is_nan(got) && is_nan(want)))
        .all(|(got, _)| is_nan(got));

    if only_nan_lanes {
        Observation::WideQuotientNan
    } else {
        Observation::Differs
    }
}

fn observe(row: &Row, context: &NativeContext) -> Observation {
    match (run(row, context), &row.outcome) {
        (Some((dtype, actual)), Outcome::Value { .. }) if agrees(row, (dtype, &actual)) => {
            Observation::Agrees
        }
        (Some((dtype, actual)), Outcome::Value { .. }) => difference(row, (dtype, &actual)),
        (None, Outcome::Value { .. }) => Observation::Refuses,
        (None, Outcome::Error { .. }) => Observation::RefusesAsExpected,
        (Some(_), Outcome::Error { .. }) => Observation::Answers,
    }
}

fn classify(workers: u32) -> (Counts, Vec<String>, Vec<String>) {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
    let mut counts = Counts::default();
    let mut unexpected = Vec::new();
    let mut differing = Vec::new();

    for row in rows() {
        let observation = observe(row, &context);

        if matches!(observation, Observation::Differs | Observation::Answers) {
            differing.push(format!("{}: {observation:?}", row.name));
        }

        if row.native
            && !matches!(
                observation,
                Observation::Agrees | Observation::RefusesAsExpected
            )
        {
            counts.flagged_mismatches += 1;
            unexpected.push(format!("{}: {observation:?}", row.name));
        }

        match observation {
            Observation::Agrees => counts.agrees += 1,
            Observation::OtherDtype => counts.other_dtype += 1,
            Observation::WideQuotientNan => counts.wide_quotient_nan += 1,
            Observation::Differs => counts.differs += 1,
            Observation::Refuses => counts.refuses += 1,
            Observation::RefusesAsExpected => counts.refuses_as_expected += 1,
            Observation::Answers => counts.answers += 1,
        }
    }

    (counts, unexpected, differing)
}

#[test]
#[allow(clippy::print_stdout)]
fn integer_floor_remainder_native_observations_are_classified_against_the_oracle() {
    let (one, unexpected, differing) = classify(1);
    let (four, _, _) = classify(4);

    println!(
        "integer floor remainder native: rows={} counts={one:?}",
        rows().len()
    );

    for line in unexpected.iter().chain(&differing) {
        println!("unexpected {line}");
    }

    assert_eq!(one, four);
    assert_eq!(one.flagged_mismatches, 0, "{unexpected:?}");
    assert_eq!(one, EXPECTED);
}

/// The comparison is sensitive: a flipped byte and the truncating rule are both a difference.
#[test]
fn the_native_comparison_rejects_a_wrong_expectation() {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();
    let row = rows()
        .iter()
        .find(|row| row.name == "floor_remainder_int_i32_sign_cases")
        .unwrap();
    assert_eq!(observe(row, &context), Observation::Agrees);

    let Outcome::Value {
        dtype,
        shape,
        bytes,
        float_width,
    } = &row.outcome
    else {
        panic!("a value row");
    };

    let mut flipped = bytes.clone();
    flipped[0] ^= 1;
    // -7 % 2 truncates to -1 where the floor rule gives 1.
    let mut truncating = bytes.clone();
    truncating[4..8].copy_from_slice(&(-1i32).to_le_bytes());

    for wrong in [flipped, truncating] {
        let mutated = Row {
            outcome: Outcome::Value {
                dtype,
                shape: shape.clone(),
                bytes: wrong,
                float_width: *float_width,
            },
            ..row.clone()
        };
        assert_eq!(observe(&mutated, &context), Observation::Differs);
    }
}

/// 417 rows agree exactly; 10 are the `i16` promotion divergence of a Bool beside `i8` (LibTorch keeps
/// `i8`); 30 differ only by native NaN lanes at overflowing float quotients; 206 value rows
/// have no native answer (`u16`/`u32`/`u64` and the 128-bit dtypes, with their mixed pairs); 209
/// rows are rejected by both (a zero divisor, an invalid shape or no common dtype); no row disagrees.
const EXPECTED: Counts = Counts {
    agrees: 417,
    other_dtype: 10,
    wide_quotient_nan: 30,
    differs: 0,
    refuses: 206,
    refuses_as_expected: 209,
    answers: 0,
    flagged_mismatches: 0,
};
