//! R03.03f01: value constructors for every built-in dtype, shape class, special bit pattern
//! and iterator shape; the rest of this target owns keys and random fills.
use std::cell::Cell;
use std::fmt::Debug;
use std::panic::{AssertUnwindSafe, catch_unwind};

use train_station::{
    BF16_DTYPE, BOOL_DTYPE, Bf16, Bool, C64, C64_DTYPE, C128, C128_DTYPE, Dtype, Element,
    ErrorKind, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE,
    I128_DTYPE, Tensor, TensorError, TensorOptions, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE,
    U128_DTYPE,
};

const SHAPES: [&[usize]; 7] = [
    &[],
    &[0],
    &[0, 3],
    &[2, 0, 3],
    &[1],
    &[3, 4],
    &[2, 1, 1, 1, 1, 1, 1, 1, 1, 3],
];

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn kind(result: Result<Tensor, TensorError>) -> ErrorKind {
    result.map(|_| ()).unwrap_err().kind()
}

fn zero_of<T: Element + PartialEq + Debug>(dtype: &'static Dtype, zero: T) {
    for shape in SHAPES {
        let tensor = Tensor::zeros_with(shape, TensorOptions::new(dtype)).unwrap();
        assert_eq!(tensor.dtype().identity(), dtype.identity());
        assert_eq!(tensor.shape(), shape);
        assert_eq!(tensor.numel(), numel(shape));
        assert_eq!(tensor.to_vec::<T>().unwrap(), vec![zero; numel(shape)]);
        // Another dtype's observation of the same tensor is refused, never reinterpreted.
        assert_eq!(
            tensor.to_vec::<Bool>().map(|_| ()).is_err(),
            dtype != &BOOL_DTYPE
        );
    }
}

#[test]
fn zeros_with_gives_typed_zero_for_every_builtin_dtype_and_shape_class() {
    zero_of::<f32>(&F32_DTYPE, 0.0);
    zero_of::<f64>(&F64_DTYPE, 0.0);
    zero_of::<Bool>(&BOOL_DTYPE, Bool(0));
    zero_of::<F16>(&F16_DTYPE, F16(0));
    zero_of::<Bf16>(&BF16_DTYPE, Bf16(0));
    zero_of::<C64>(&C64_DTYPE, C64::new(0.0, 0.0));
    zero_of::<C128>(&C128_DTYPE, C128::new(0.0, 0.0));
    zero_of::<i8>(&I8_DTYPE, 0);
    zero_of::<i16>(&I16_DTYPE, 0);
    zero_of::<i32>(&I32_DTYPE, 0);
    zero_of::<i64>(&I64_DTYPE, 0);
    zero_of::<i128>(&I128_DTYPE, 0);
    zero_of::<u8>(&U8_DTYPE, 0);
    zero_of::<u16>(&U16_DTYPE, 0);
    zero_of::<u32>(&U32_DTYPE, 0);
    zero_of::<u64>(&U64_DTYPE, 0);
    zero_of::<u128>(&U128_DTYPE, 0);

    // Positive zero bits for the float families (equality alone cannot see a sign).
    let f32s = Tensor::zeros_with(&[5], TensorOptions::default()).unwrap();
    assert!(
        f32s.to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| value.to_bits() == 0)
    );

    let f64s = Tensor::zeros_with(&[5], TensorOptions::new(&F64_DTYPE)).unwrap();
    assert!(
        f64s.to_vec::<f64>()
            .unwrap()
            .iter()
            .all(|value| value.to_bits() == 0)
    );

    let complex = Tensor::zeros_with(&[5], TensorOptions::new(&C64_DTYPE)).unwrap();
    for value in complex.to_vec::<C64>().unwrap() {
        assert_eq!((value.re.to_bits(), value.im.to_bits()), (0, 0));
    }
}

#[test]
fn zeros_ones_and_full_keep_exact_f32_bits_at_every_shape_class() {
    let special = [
        0.0f32,
        -0.0,
        1.0,
        -1.5,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(0xffc0_0001),
    ];

    for shape in SHAPES {
        let count = numel(shape);
        let zeros = Tensor::zeros(shape).unwrap();
        let ones = Tensor::ones(shape).unwrap();
        assert_eq!((zeros.shape(), ones.shape()), (shape, shape));
        assert_eq!((zeros.numel(), ones.numel()), (count, count));

        let zeros: Vec<u32> = zeros
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect();
        let ones: Vec<u32> = ones
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect();

        assert_eq!(zeros, vec![0; count]);
        assert_eq!(ones, vec![1.0f32.to_bits(); count]);

        for value in special {
            let full = Tensor::full(shape, value).unwrap();
            assert_eq!(full.shape(), shape);
            assert_eq!(full.dtype().identity(), F32_DTYPE.identity());
            let bits: Vec<u32> = full
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect();
            assert_eq!(bits, vec![value.to_bits(); count]);
        }
    }

    // Zero-element tensors keep their extents, including a huge one beside a zero.
    let wide = Tensor::zeros(&[usize::MAX, 0]).unwrap();
    assert_eq!((wide.shape(), wide.numel()), (&[usize::MAX, 0][..], 0));
    assert!(wide.to_vec::<f32>().unwrap().is_empty());
}

#[test]
fn oversized_shapes_are_refused_by_every_constructor_before_the_iterator_is_read() {
    let consumed = Cell::new(0usize);
    let source = || {
        (0..4).map(|index| {
            consumed.set(consumed.get() + 1);
            index as f32
        })
    };
    let huge: &[usize] = &[usize::MAX, 2];
    assert_eq!(kind(Tensor::zeros(huge)), ErrorKind::Layout);
    assert_eq!(kind(Tensor::ones(huge)), ErrorKind::Layout);
    assert_eq!(kind(Tensor::full(huge, 1.0)), ErrorKind::Layout);
    assert_eq!(
        kind(Tensor::zeros_with(huge, TensorOptions::new(&F64_DTYPE))),
        ErrorKind::Layout
    );
    assert_eq!(
        kind(Tensor::zeros_with(huge, TensorOptions::new(&C128_DTYPE))),
        ErrorKind::Layout
    );
    assert_eq!(kind(Tensor::from_iter(source(), huge)), ErrorKind::Layout);
    assert_eq!(consumed.get(), 0);

    // The refusals leave the default runtime usable.
    assert_eq!(
        Tensor::ones(&[2]).unwrap().to_vec::<f32>().unwrap(),
        [1.0, 1.0]
    );
}

/// `from_slice`, `scalar` and `from_iter` of the same values preserve every bit and copy.
fn roundtrip<T: Element + Debug>(values: &[T], same: impl Fn(&T, &T) -> bool) {
    let agree = |left: &[T], right: &[T]| {
        left.len() == right.len()
            && left
                .iter()
                .zip(right)
                .all(|(left, right)| same(left, right))
    };

    let mut source = values.to_vec();
    let tensor = Tensor::from_slice(&source).unwrap();
    assert_eq!(tensor.dtype().identity(), T::descriptor().identity());
    assert_eq!(tensor.shape(), [values.len()]);
    assert!(agree(&tensor.to_vec::<T>().unwrap(), values));
    assert!(agree(tensor.host_read::<T>().unwrap().as_slice(), values));

    // The tensor owns a copy: the borrowed input can change or go away.
    source.reverse();
    source.clear();
    assert!(agree(&tensor.to_vec::<T>().unwrap(), values));

    for value in values {
        let scalar = Tensor::scalar(*value).unwrap();
        assert_eq!((scalar.rank(), scalar.numel()), (0, 1));
        assert!(agree(
            &scalar.to_vec::<T>().unwrap(),
            std::slice::from_ref(value)
        ));
    }

    let empty = Tensor::from_slice::<T>(&[]).unwrap();
    assert_eq!((empty.shape(), empty.numel()), (&[0][..], 0));
    assert!(empty.to_vec::<T>().unwrap().is_empty());

    // An unknown-size iterator reaches the same bits at a matrix shape.
    let matrix =
        Tensor::from_iter(values.iter().copied().filter(|_| true), &[1, values.len()]).unwrap();
    assert_eq!(matrix.shape(), [1, values.len()]);
    assert!(agree(&matrix.to_vec::<T>().unwrap(), values));
}

macro_rules! integers {
    ($($t:ty),*) => {$(
        roundtrip::<$t>(&[<$t>::MIN, <$t>::MAX, 0, 1, <$t>::MAX - 1], |left, right| left == right);
    )*};
}

#[test]
fn slices_scalars_and_iterators_keep_special_bits_for_every_native_dtype() {
    roundtrip::<f32>(
        &[
            -0.0,
            0.0,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xff80_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1),
            f32::MAX,
        ],
        |left, right| left.to_bits() == right.to_bits(),
    );
    roundtrip::<f64>(
        &[
            -0.0,
            0.0,
            f64::from_bits(0x7ff8_0000_dead_beef),
            f64::NEG_INFINITY,
            f64::from_bits(1),
            f64::MAX,
        ],
        |left, right| left.to_bits() == right.to_bits(),
    );
    roundtrip::<F16>(
        &[
            F16(0x8000),
            F16(0x7e01),
            F16(0x7c00),
            F16(0xfc00),
            F16(1),
            F16(0x7bff),
        ],
        |left, right| left == right,
    );
    roundtrip::<Bf16>(
        &[
            Bf16(0x8000),
            Bf16(0x7fc1),
            Bf16(0x7f80),
            Bf16(0xff80),
            Bf16(1),
            Bf16(0x7f7f),
        ],
        |left, right| left == right,
    );
    roundtrip::<C64>(
        &[
            C64::new(-0.0, f32::from_bits(0x7fc0_0001)),
            C64::new(f32::INFINITY, -0.0),
            C64::new(1.0, f32::from_bits(1)),
        ],
        |left, right| {
            (left.re.to_bits(), left.im.to_bits()) == (right.re.to_bits(), right.im.to_bits())
        },
    );
    roundtrip::<C128>(
        &[
            C128::new(-0.0, f64::from_bits(0x7ff8_0000_0000_0001)),
            C128::new(f64::NEG_INFINITY, 0.0),
        ],
        |left, right| {
            (left.re.to_bits(), left.im.to_bits()) == (right.re.to_bits(), right.im.to_bits())
        },
    );
    integers!(i8, i16, i32, i64, i128, u8, u16, u32, u64, u128);
    roundtrip::<Bool>(&[Bool(0), Bool(1), Bool(1), Bool(0)], |left, right| {
        left == right
    });
}

#[test]
fn from_bool_slice_encodes_every_pattern_and_the_empty_slice() {
    for pattern in 0u32..64 {
        let values: Vec<bool> = (0..6).map(|bit| pattern >> bit & 1 == 1).collect();
        let tensor = Tensor::from_bool_slice(&values).unwrap();
        assert_eq!(tensor.dtype().identity(), BOOL_DTYPE.identity());
        let expected: Vec<Bool> = values.iter().map(|&flag| Bool(u8::from(flag))).collect();
        assert_eq!(tensor.to_vec::<Bool>().unwrap(), expected);
    }

    let empty = Tensor::from_bool_slice(&[]).unwrap();
    assert_eq!((empty.shape(), empty.numel()), (&[0][..], 0));
    assert!(empty.to_vec::<Bool>().unwrap().is_empty());
}

/// Iterator that reports an exact size hint and yields a different count.
struct Lying {
    claimed: usize,
    yielded: usize,
    next: usize,
}

impl Iterator for Lying {
    type Item = f32;
    fn next(&mut self) -> Option<f32> {
        (self.next < self.yielded).then(|| {
            self.next += 1;
            self.next as f32
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.claimed, Some(self.claimed))
    }
}

#[test]
fn from_iter_count_errors_are_shape_for_every_hint_and_leave_no_tensor() {
    let unknown = |count: usize| (0..count).filter(|_| true).map(|value| value as f32);

    for (items, shape) in [
        (2usize, &[3usize][..]),
        (4, &[3]),
        (0, &[1]),
        (1, &[0]),
        (1, &[0, 3]),
        (0, &[]),
    ] {
        assert_eq!(
            kind(Tensor::from_iter(unknown(items), shape)),
            ErrorKind::Shape,
            "{items} into {shape:?}"
        );

        // Exact hints of the wrong count are refused before any element is read.
        let exact = items as f32;
        assert_eq!(
            kind(Tensor::from_iter(vec![exact; items], shape)),
            ErrorKind::Shape
        );
    }

    // A hint that agrees with the shape but whose items differ is caught while writing.
    for yielded in [0, 2, 4, 5] {
        let lying = Lying {
            claimed: 3,
            yielded,
            next: 0,
        };
        assert_eq!(
            kind(Tensor::from_iter(lying, &[3])),
            ErrorKind::Shape,
            "{yielded}"
        );
    }

    let lying = Lying {
        claimed: 0,
        yielded: 1,
        next: 0,
    };
    assert_eq!(kind(Tensor::from_iter(lying, &[0])), ErrorKind::Shape);

    // Exact and unknown counts succeed at the matching shape; failures did not poison the pool.
    let lying = Lying {
        claimed: 3,
        yielded: 3,
        next: 0,
    };
    assert_eq!(
        Tensor::from_iter(lying, &[3])
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.0, 2.0, 3.0]
    );
    let tensor = Tensor::from_iter(unknown(6), &[2, 3]).unwrap();
    assert_eq!(
        tensor.to_vec::<f32>().unwrap(),
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    );
    let tensor = Tensor::from_iter(unknown(0), &[2, 0]).unwrap();
    assert_eq!((tensor.shape(), tensor.numel()), (&[2, 0][..], 0));
}

#[test]
fn a_noncanonical_bool_or_a_panicking_producer_publishes_nothing_and_recovers() {
    // Byte 2 after valid prefixes is a Dtype error, with an unknown or an exact hint.
    let late = [Bool(1), Bool(0), Bool(2), Bool(1)];
    assert_eq!(kind(Tensor::from_iter(late, &[4])), ErrorKind::Dtype);
    assert_eq!(
        kind(Tensor::from_iter(
            late.iter().copied().filter(|_| true),
            &[4]
        )),
        ErrorKind::Dtype
    );
    assert_eq!(kind(Tensor::from_iter([Bool(255)], &[])), ErrorKind::Dtype);
    let ok = Tensor::from_iter([Bool(1), Bool(0)], &[2]).unwrap();
    assert_eq!(ok.to_vec::<Bool>().unwrap(), [Bool(1), Bool(0)]);

    // A producer that panics after writing a prefix releases its storage; the next
    // construction of the same size and a larger one both succeed.
    for len in [3usize, 4096] {
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let producer = (0..len).map(|index| {
                assert!(index < len - 1, "producer fails on its last element");
                index as f32
            });
            Tensor::from_iter(producer, &[len])
        }));
        assert!(panicked.is_err());
        let again = Tensor::from_iter((0..len).map(|index| index as f32), &[len]).unwrap();
        assert_eq!(again.to_vec::<f32>().unwrap()[len - 1], (len - 1) as f32);
    }
}

#[test]
fn logical_elements_follow_transposed_and_expanded_maps_with_exact_bits() {
    let base = Tensor::from_slice(&[
        F16(0x8000),
        F16(0x7e01),
        F16(0x7c00),
        F16(1),
        F16(0xfc00),
        F16(0x7bff),
    ])
    .unwrap()
    .reshape(&[2, 3])
    .unwrap();
    let transposed = base.transpose(0, 1).unwrap();
    let iterator = transposed.logical_elements::<F16>().unwrap();
    assert_eq!(iterator.len(), 6);
    let order: Vec<u16> = iterator.map(|value| value.0).collect();
    assert_eq!(order, [0x8000, 1, 0x7e01, 0xfc00, 0x7c00, 0x7bff]);
    crate::logical_elements::check_indexed_bits(&transposed);

    let row =
        Tensor::from_slice(&[C64::new(-0.0, f32::NAN), C64::new(f32::INFINITY, -0.0)]).unwrap();
    let expanded = row.reshape(&[1, 2]).unwrap().expand(&[3, 2]).unwrap();
    let values: Vec<C64> = expanded.logical_elements::<C64>().unwrap().collect();
    assert_eq!(values.len(), 6);

    for (slot, value) in values.iter().enumerate() {
        let source = [C64::new(-0.0, f32::NAN), C64::new(f32::INFINITY, -0.0)][slot % 2];
        assert_eq!(
            (value.re.to_bits(), value.im.to_bits()),
            (source.re.to_bits(), source.im.to_bits())
        );
    }

    let mut iterator = expanded.logical_elements::<C64>().unwrap();
    let selected = iterator.nth(4).unwrap();
    assert_eq!(selected.re.to_bits(), values[4].re.to_bits());
    assert_eq!(selected.im.to_bits(), values[4].im.to_bits());
    assert_eq!(iterator.len(), 1);
    let last = iterator.last().unwrap();
    assert_eq!(last.re.to_bits(), values[5].re.to_bits());
    assert_eq!(last.im.to_bits(), values[5].im.to_bits());

    // The wrong element type is refused at creation, for the view as for its source.
    assert_eq!(
        transposed
            .logical_elements::<f32>()
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );
}
