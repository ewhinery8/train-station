use crate::dtype::NumericKind;
use crate::kernel::DispatchMode;
use crate::ops::{
    randint::fill::{fill, remainder},
    randint::{IntegerRange, Randint, RandintAttributes, is_integer},
    shared::construction::Construct,
    uniform::kernels::lanes::{Lane, Partition},
};
use crate::runtime::CpuFeatures;
use crate::{
    BuiltinCpuProvider, ErrorKind, GeneratorState, Runtime, Tensor, TensorOptions, U8_DTYPE,
};

const KEY: GeneratorState = GeneratorState {
    seed: 23,
    counter: 7,
};

fn attributes(kind: NumericKind, generator: GeneratorState) -> RandintAttributes {
    let low = if kind.signed() { -7 } else { 0 };
    RandintAttributes {
        shape: [257].into_iter().collect(),
        generator,
        range: IntegerRange { low, high: 6 },
        width: (6 - low) as u64,
        kind,
    }
}

#[test]
fn integer_streams_are_partition_and_counter_invariant_in_every_storage_width() {
    for kind in NumericKind::ALL
        .into_iter()
        .filter(|kind| is_integer(*kind))
    {
        let attributes = attributes(kind, KEY);
        let width = kind.dtype().element_stride();
        let mut whole = vec![0u128; 257];
        let mut split = vec![0u128; 257];

        // SAFETY: u128 buffers provide the alignment and capacity of every integer dtype;
        // each call writes its exclusive packed partition with validated integer bounds.
        unsafe {
            Randint::write(&attributes, whole.as_mut_ptr().cast(), (0, 257)).unwrap();
            for range in [(0, 1), (1, 17), (17, 256), (256, 257)] {
                Randint::write(&attributes, split.as_mut_ptr().cast(), range).unwrap();
            }
        }

        assert_eq!(whole, split, "{kind:?}");
        let mut tail_attributes = attributes.clone();
        tail_attributes.shape = [240].into_iter().collect();
        tail_attributes.generator = KEY.advance(17).unwrap();
        let mut tail = vec![0u128; 240];
        // SAFETY: aligned exclusive buffer covers this replay's complete packed output.
        unsafe { Randint::write(&tail_attributes, tail.as_mut_ptr().cast(), (0, 240)).unwrap() };

        let bytes = |buffer: &[u128]| {
            buffer
                .iter()
                .flat_map(|value| value.to_ne_bytes())
                .collect::<Vec<_>>()
        };

        assert_eq!(
            &bytes(&whole)[17 * width..257 * width],
            &bytes(&tail)[..240 * width]
        );
    }
}

#[test]
fn dtype_keys_are_distinct_and_the_i64_key_and_stream_are_frozen() {
    let mut keys = Vec::new();
    for kind in NumericKind::ALL
        .into_iter()
        .filter(|kind| is_integer(*kind))
    {
        let mut attributes = attributes(kind, KEY);
        attributes.range = IntegerRange { low: 0, high: 10 };
        attributes.width = 10;
        let key = Randint::key(&attributes);
        assert!(!keys.contains(&key));
        keys.push(key);
    }

    let attributes = attributes(NumericKind::I64, KEY);
    let mut legacy = vec![1];
    for word in [KEY.seed, KEY.counter, (-7i64) as u64, 6, 257] {
        legacy.extend(word.to_le_bytes());
    }
    assert_eq!(
        Randint::key(&attributes),
        crate::operation::OperationKey::new(legacy)
    );

    let mut output = [0i64; 8];
    // SAFETY: an exclusive aligned in-bounds I64 partition; coordinates are shape independent.
    unsafe { Randint::write(&attributes, output.as_mut_ptr().cast(), (0, 8)).unwrap() };
    assert_eq!(output, [-4, -7, -7, -7, -5, -3, -6, 1]);
}

#[test]
fn bounds_are_checked_even_for_empty_outputs_and_exclusive_high_may_exceed_maximum() {
    for kind in [
        NumericKind::Bool,
        NumericKind::I8,
        NumericKind::I16,
        NumericKind::I32,
        NumericKind::U8,
        NumericKind::U16,
        NumericKind::U32,
        NumericKind::F32,
        NumericKind::F64,
        NumericKind::F16,
        NumericKind::Bf16,
    ] {
        let (minimum, maximum) = super::sample_bounds(kind);
        let range = IntegerRange {
            low: minimum as i64,
            high: maximum as i64 + 1,
        };

        let tensor =
            Tensor::randint_with(&[0], KEY, range, TensorOptions::new(kind.dtype())).unwrap();
        assert_eq!(tensor.dtype(), kind.dtype());

        for bad in [
            IntegerRange {
                low: range.low - 1,
                high: range.high,
            },
            IntegerRange {
                low: range.low,
                high: range.high + 1,
            },
        ] {
            assert_eq!(
                Tensor::randint_with(&[0], KEY, bad, TensorOptions::new(kind.dtype()))
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Shape
            );
        }
    }

    for kind in [NumericKind::C64, NumericKind::C128] {
        assert_eq!(
            Tensor::randint_with(
                &[0],
                KEY,
                IntegerRange { low: 0, high: 1 },
                TensorOptions::new(kind.dtype())
            )
            .err()
            .unwrap()
            .kind(),
            ErrorKind::Dtype
        );
    }
}

#[test]
fn bool_randint_stores_the_same_binary_samples_as_i64() {
    let range = IntegerRange { low: 0, high: 2 };
    let bits = Tensor::randint_with(&[257], KEY, range, TensorOptions::new(&crate::BOOL_DTYPE))
        .unwrap()
        .to_vec::<crate::Bool>()
        .unwrap();

    let expected = Tensor::randint(&[257], KEY, range)
        .unwrap()
        .to_vec::<i64>()
        .unwrap();

    assert!(
        bits.iter()
            .zip(expected)
            .all(|(bit, value)| i64::from(bit.0) == value)
    );
}

fn attributes_at(kind: NumericKind, range: IntegerRange, counter: u64) -> RandintAttributes {
    RandintAttributes {
        shape: [68].into_iter().collect(),
        generator: GeneratorState { seed: 41, counter },
        range,
        width: (i128::from(range.high) - i128::from(range.low)) as u64,
        kind,
    }
}

/// Bytes of a zeroed 68-element buffer after `lane` writes `range`.
fn lane_bytes(
    attributes: &RandintAttributes,
    range: (usize, usize),
    lane: Lane,
) -> Result<Vec<u128>, crate::TensorError> {
    let mut buffer = vec![0u128; 68];

    // SAFETY: the u128 allocation is aligned for every integer dtype and covers 68 elements.
    // `lane` was reported supported by this host.
    let outcome = unsafe {
        fill(
            attributes,
            Partition::new(buffer.as_mut_ptr().cast(), range),
            lane,
        )
    };
    outcome?;

    Ok(buffer)
}

#[test]
fn lane_streams_equal_the_scalar_stream_for_integer_and_bool_dtypes() {
    let partitions = [
        (0, 68),
        (0, 3),
        (0, 4),
        (0, 5),
        (1, 17),
        (5, 6),
        (3, 64),
        (64, 68),
        (17, 17),
    ];
    let candidates = [
        IntegerRange { low: -8, high: 8 },
        IntegerRange { low: -7, high: 6 },
        IntegerRange { low: 0, high: 1 },
        IntegerRange { low: 0, high: 2 },
        IntegerRange { low: 0, high: 3 },
        IntegerRange {
            low: i64::MIN,
            high: 0,
        },
        IntegerRange {
            low: i64::MIN,
            high: i64::MAX,
        },
        IntegerRange {
            low: 0,
            high: 3 << 61,
        },
    ];

    for kind in NumericKind::ALL
        .into_iter()
        .filter(|kind| *kind == NumericKind::Bool || is_integer(*kind))
    {
        let (minimum, maximum) = super::sample_bounds(kind);
        for range in candidates {
            if i128::from(range.low) < minimum || i128::from(range.high) - 1 > maximum {
                continue;
            }
            for counter in [0, 9, u64::MAX - 80] {
                let attributes = attributes_at(kind, range, counter);
                for partition in partitions {
                    let expected = lane_bytes(&attributes, partition, Lane::Scalar).unwrap();
                    for lane in Lane::supported() {
                        assert_eq!(
                            lane_bytes(&attributes, partition, lane).unwrap(),
                            expected,
                            "{lane:?} {kind:?} {range:?} {counter} {partition:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn reciprocal_remainder_equals_the_integer_remainder() {
    use crate::ops::shared::random::mix;

    let divisors = [
        3,
        5,
        10,
        (1 << 40) | 1,
        3 << 61,
        u64::MAX - 1,
        u64::MAX,
        (1 << 63) + 1,
    ];

    for divisor in divisors {
        let reciprocal = u64::MAX / divisor;
        let mut values = vec![
            0,
            1,
            divisor - 1,
            divisor,
            divisor.wrapping_add(1),
            u64::MAX,
            u64::MAX - 1,
        ];

        values.extend((0..4096u64).map(mix));
        for value in values {
            assert_eq!(
                remainder(value, divisor, reciprocal),
                value % divisor,
                "{value} % {divisor}"
            );
        }
    }
}

#[test]
fn admitted_schedules_match_the_scalar_stream() {
    let host = CpuFeatures::detect();
    let mut names = vec!["randint_cpu"];
    if host.avx2() && host.fma() {
        names.push("randint_cpu_avx2");
    }

    let key = GeneratorState {
        seed: 41,
        counter: 9,
    };
    let range = IntegerRange { low: 0, high: 3 };
    let narrow = IntegerRange { low: 0, high: 5 };
    let scalar = forced_randint("randint_cpu");

    let (expected, expected_narrow) = scalar.enter(|| {
        (
            Tensor::randint(&[7], key, range)
                .unwrap()
                .to_vec::<i64>()
                .unwrap(),
            Tensor::randint_with(&[9], key, narrow, TensorOptions::new(&U8_DTYPE))
                .unwrap()
                .to_vec::<u8>()
                .unwrap(),
        )
    });

    for name in names {
        let runtime = forced_randint(name);
        let (values, narrow_values) = runtime.enter(|| {
            (
                Tensor::randint(&[7], key, range)
                    .unwrap()
                    .to_vec::<i64>()
                    .unwrap(),
                Tensor::randint_with(&[9], key, narrow, TensorOptions::new(&U8_DTYPE))
                    .unwrap()
                    .to_vec::<u8>()
                    .unwrap(),
            )
        });

        assert_eq!(values, expected, "{name}");
        assert_eq!(narrow_values, expected_narrow, "{name}");
        assert_eq!(runtime.selected_paths().last().unwrap().name, name);
    }
}

fn forced_randint(name: &str) -> Runtime {
    Runtime::builder()
        .dispatch_trace_limit(4)
        .install(BuiltinCpuProvider)
        .unwrap()
        .dispatch_mode(DispatchMode::force(name, "splitmix-substreams-v1"))
        .build()
        .unwrap()
}
