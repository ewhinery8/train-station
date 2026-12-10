//! Direct native observations of half `add`, `sub`, `mul` and true `div` with an integer/Bool or
//! rank-zero operand, forward and seeded VJP, distinct from candidate support and promotion parity.
//! Every integer/Bool-half cell observes LibTorch's half result dtype; I128/U128 are workspace
//! dtypes with no LibTorch counterpart and stay independent-only.

use std::{mem::size_of, ptr};

use super::{element, run_typed, shaped};
use crate::correctness::half_arithmetic::{
    Arithmetic, Scenario, Vjp, matches, matches_cotangent, scenarios,
};
use crate::correctness::half_fmod::Cotangent;
use crate::fixture::FixtureDtype;
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, ExportQuery, NativeCase, NativeContext,
    NativeResult, PART_METADATA, PART_VALUES, RunDescriptor,
};
use crate::worker::native::{decode_shape, owned_literal_inputs};
use crate::worker::{EncodedTensor, RecipeId};

/// What one pass over the rows of one operation observed.
#[derive(Debug, PartialEq, Eq)]
struct Counts {
    /// Forward results compared with the native expectation.
    forward: usize,
    /// Gradients compared with the native expectation.
    gradients: usize,
    /// Present gradients whose fixture has only an independent expectation.
    gradients_independent_only: usize,
    /// Gradient slots that were not requested and so must be undefined.
    undefined: usize,
    /// Rows with no native expectation (I128/U128 and zero-stride second operands).
    independent_only: usize,
    /// Pairs LibTorch refuses.
    refused: usize,
}

const fn recipe(operation: Arithmetic) -> RecipeId {
    match operation {
        Arithmetic::Add => RecipeId::Add,
        Arithmetic::Sub => RecipeId::Sub,
        Arithmetic::Mul => RecipeId::Mul,
        Arithmetic::Div => RecipeId::Div,
    }
}

/// Prepares `row` with the operand slots in `tracked` requiring gradients, runs `body` on the case
/// and checks that the caller's operand bytes survive.
fn with_case<T>(
    context: &NativeContext,
    (row, tracked): (&Scenario, u8),
    body: impl FnOnce(&NativeCase) -> T,
) -> T {
    let owned = owned_literal_inputs(&row.fixture, tracked).unwrap();
    let before = owned._bytes.clone();
    let case = context
        .prepare(&CaseDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<CaseDescriptor>() as u32,
            recipe_id: recipe(row.operation).as_u32(),
            input_count: owned.descriptors.len() as u32,
            inputs: owned.descriptors.as_ptr(),
            attributes: ptr::null(),
            attributes_bytes: 0,
        })
        .unwrap_or_else(|error| panic!("{} prepare: {error}", row.name));

    let output = body(&case);
    assert_eq!(owned._bytes, before, "{} source state", row.name);

    output
}

/// The dtype and values of exported tensor `ordinal`; `None` when the slot is undefined.
fn export(result: &NativeResult, ordinal: u32) -> Option<(&'static str, EncodedTensor)> {
    let metadata = result
        .export(ExportQuery {
            ordinal,
            part: PART_METADATA,
        })
        .unwrap();
    if metadata == [0; 8] {
        return None;
    }

    let code = u32::from_le_bytes(metadata[..4].try_into().unwrap());
    let dtype = FixtureDtype::coded(code).unwrap().name;
    let shape = decode_shape(&metadata).unwrap();
    let bytes = result
        .export(ExportQuery {
            ordinal,
            part: PART_VALUES,
        })
        .unwrap();

    Some((dtype, EncodedTensor::new(shape, bytes)))
}

/// Whether LibTorch refuses the pair of `row` at preparation or at the forward run.
fn refuses(context: &NativeContext, row: &Scenario) -> bool {
    let owned = owned_literal_inputs(&row.fixture, 0).unwrap();
    let prepared = context.prepare(&CaseDescriptor {
        abi_version: ABI_VERSION,
        struct_size: size_of::<CaseDescriptor>() as u32,
        recipe_id: recipe(row.operation).as_u32(),
        input_count: owned.descriptors.len() as u32,
        inputs: owned.descriptors.as_ptr(),
        attributes: ptr::null(),
        attributes_bytes: 0,
    });

    let error = match prepared.and_then(|case| case.run(&RunDescriptor::forward())) {
        Ok(_) => return false,
        Err(error) => error,
    };
    assert_eq!(
        error.operation_kind(),
        Some(train_station::ErrorKind::Dtype),
        "{}: {error:?}",
        row.name
    );

    true
}

#[test]
#[allow(clippy::print_stdout)]
fn half_arithmetic_native_forward_and_seeded_vjp_observations() {
    let observed: Vec<Counts> = Arithmetic::ALL
        .into_iter()
        .map(|operation| {
            let rows = scenarios(operation);
            let counts: Vec<_> = [1, 4].map(|workers| observe(&rows, workers)).into();
            println!(
                "half {} native: rows={} counts={counts:?}",
                operation.name(),
                rows.len()
            );
            let [one, four] = <[Counts; 2]>::try_from(counts).unwrap();
            assert_eq!(one, four, "{operation:?}");

            one
        })
        .collect();

    assert_eq!(observed, EXPECTED);
}

/// Expected observations per operation in `Arithmetic::ALL` order. Expanded zero-stride
/// second operands of `mul`/`div` have no native numerical witness; their present and undefined
/// gradient slots are still observed. The empty-extent fixtures remain part of every population.
const EXPECTED: [Counts; 4] = [
    Counts {
        forward: 306,
        gradients: 1376,
        gradients_independent_only: 0,
        undefined: 868,
        independent_only: 36,
        refused: 0,
    },
    Counts {
        forward: 284,
        gradients: 1332,
        gradients_independent_only: 0,
        undefined: 824,
        independent_only: 36,
        refused: 22,
    },
    Counts {
        forward: 300,
        gradients: 1328,
        gradients_independent_only: 48,
        undefined: 868,
        independent_only: 42,
        refused: 0,
    },
    Counts {
        forward: 302,
        gradients: 1344,
        gradients_independent_only: 48,
        undefined: 876,
        independent_only: 42,
        refused: 0,
    },
];

#[allow(clippy::print_stdout)]
fn observe(rows: &[Scenario], workers: u32) -> Counts {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
    let mut counts = Counts {
        forward: 0,
        gradients: 0,
        gradients_independent_only: 0,
        undefined: 0,
        independent_only: 0,
        refused: 0,
    };

    for row in rows {
        if row.expected.is_none() {
            assert!(refuses(&context, row), "{} must be refused", row.name);
            counts.refused += 1;
            continue;
        }

        // The native ABI has no I128/U128 scalar type: those rows stay independent-only.
        if row
            .fixture
            .bases()
            .iter()
            .any(|base| matches!(base.dtype(), "i128" | "u128"))
        {
            counts.independent_only += 1;
            continue;
        }

        with_case(&context, (row, 0), |case| {
            let result = case
                .run(&RunDescriptor::forward())
                .unwrap_or_else(|error| panic!("{} run: {error}", row.name));
            match &row.native {
                Some(native) => {
                    check_forward(row, native, &result);
                    counts.forward += 1;
                }
                None => counts.independent_only += 1,
            }
        });

        for vjp in &row.vjps {
            observe_vjp(&context, (row, vjp), &mut counts);
        }
    }
    println!(
        "half {} native workers={workers}: {counts:?}",
        rows[0].operation.name()
    );

    counts
}

fn observe_vjp(context: &NativeContext, (row, vjp): (&Scenario, &Vjp), counts: &mut Counts) {
    let slots = row.gradient_slots();
    let seed = owned_literal_inputs(&vjp.seed_fixture(row.half), 0).unwrap();

    for tracked in (1..=slots).filter(|mask| mask & !slots == 0) {
        with_case(context, (row, tracked), |case| {
            let result = case
                .run(&RunDescriptor::vjp(seed.descriptors.as_ptr(), 1))
                .unwrap_or_else(|error| panic!("{} {} vjp: {error}", row.name, vjp.seed_name));

            if let Some(native) = &row.native {
                check_forward(row, native, &result);
            }

            for (slot, cotangent) in [&vjp.first, &vjp.second].into_iter().enumerate() {
                let observed = export(&result, slot as u32 + 1);
                if tracked & (1 << slot) == 0 {
                    assert!(observed.is_none(), "{} slot {slot} is untracked", row.name);
                    counts.undefined += 1;
                    continue;
                }

                let cotangent = cotangent.as_ref().expect("a tracked slot is floating");
                let (dtype, actual) =
                    observed.unwrap_or_else(|| panic!("{} slot {slot} gradient", row.name));
                assert_eq!(dtype, cotangent.dtype, "{} slot {slot}", row.name);

                if check_gradient((row, vjp, slot), cotangent, (dtype, &actual)) {
                    counts.gradients += 1;
                } else {
                    counts.gradients_independent_only += 1;
                }
            }
        });
    }
}

fn check_forward(row: &Scenario, native: &EncodedTensor, result: &NativeResult) {
    let (dtype, actual) = export(result, 0).expect("the result is defined");

    assert!(
        matches(native, row.half, dtype, &actual),
        "{}: native {dtype} {:?} expected {:?} independent {:?}",
        row.name,
        actual.bytes(),
        native.bytes(),
        row.expected.as_ref().map(EncodedTensor::bytes)
    );
}

/// Compares one gradient with its native expectation; `false` for an independent-only fixture.
fn check_gradient(
    (row, vjp, slot): (&Scenario, &Vjp, usize),
    cotangent: &Cotangent,
    (dtype, actual): (&str, &EncodedTensor),
) -> bool {
    let Some(native) = &cotangent.native else {
        return false;
    };

    let expectation = Cotangent {
        dtype: cotangent.dtype,
        expected: native.clone(),
        native: None,
    };

    assert!(
        matches_cotangent(&expectation, dtype, actual),
        "{} {} slot {slot}: native {dtype} {:?} expected {:?} independent {:?} seed {:?}",
        row.name,
        vjp.seed_name,
        actual.bytes(),
        native.bytes(),
        cotangent.expected.bytes(),
        vjp.seed.bytes()
    );

    true
}

/// Half promotion in LibTorch: an integer or Bool with a half gives the half for add, sub, mul
/// and true div in every rank class and both operand orders (a Bool subtraction is refused).
/// I128/U128 are workspace dtypes with no LibTorch counterpart.
#[test]
fn an_integer_or_bool_with_a_half_gives_the_half_in_every_rank_class_and_order() {
    let integers = ["bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"];
    let mut cells = 0;

    for recipe in [RecipeId::Add, RecipeId::Sub, RecipeId::Mul, RecipeId::Div] {
        for half in ["f16", "bf16"] {
            for integer in integers {
                if recipe == RecipeId::Sub && integer == "bool" {
                    continue;
                }
                for (integer_rank_zero, half_rank_zero) in
                    [(false, false), (true, true), (false, true), (true, false)]
                {
                    for reverse in [false, true] {
                        let tensor = |dtype: &str, rank_zero: bool| {
                            let shape: &[i64] = if rank_zero { &[] } else { &[2] };
                            let count = if rank_zero { 1 } else { 2 };
                            shaped(dtype, shape, vec![element(dtype); count].concat())
                        };

                        let mut operands = [
                            tensor(integer, integer_rank_zero),
                            tensor(half, half_rank_zero),
                        ];
                        if reverse {
                            operands.reverse();
                        }

                        let (code, _) = run_typed(recipe, &operands, &[]).unwrap_or_else(|error| {
                            panic!("{recipe:?} {integer} {half} {integer_rank_zero} {half_rank_zero}: {error}")
                        });

                        assert_eq!(
                            FixtureDtype::coded(code).unwrap().name,
                            half,
                            "{recipe:?} {integer} {half} rank-zero {integer_rank_zero}/{half_rank_zero} reverse {reverse}"
                        );
                        cells += 1;
                    }
                }
            }
        }
    }

    assert_eq!(cells, 3 * 2 * 9 * 8 + 2 * 8 * 8);
}
