//! The shared ready-constructor boundary on the public API: `scalar`, `from_slice`,
//! `from_bool_slice`, `from_iter`, `zeros`, `zeros_with`, `ones` and `full`. Every built-in
//! element type keeps its exact bits through the iterator entry points (scalar, empty, inline-
//! and heap-rank shapes); the fill entry points keep the dtype's zero encoding or the F32 bits
//! given. Refusals and failed publication are in `refusal`, device placement is in `placement`.
//! Foreign-backend placement is in `device_submission`, which owns the fake backend.
mod empty;
mod placement;
mod refusal;

use train_station::{
    BF16_DTYPE, BOOL_DTYPE, Bf16, Bool, C64, C64_DTYPE, C128, C128_DTYPE, Dtype, Element, F16,
    F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor,
    TensorOptions, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
};

/// Every built-in dtype.
pub(crate) const BUILT_IN_DTYPES: [&Dtype; 17] = [
    &BOOL_DTYPE,
    &I8_DTYPE,
    &I16_DTYPE,
    &I32_DTYPE,
    &I64_DTYPE,
    &I128_DTYPE,
    &U8_DTYPE,
    &U16_DTYPE,
    &U32_DTYPE,
    &U64_DTYPE,
    &U128_DTYPE,
    &F32_DTYPE,
    &F64_DTYPE,
    &F16_DTYPE,
    &BF16_DTYPE,
    &C64_DTYPE,
    &C128_DTYPE,
];

/// Shapes: scalar, empty forms, inline ranks and heap ranks (above the inline cap of eight).
pub(crate) fn shapes() -> Vec<Vec<usize>> {
    vec![
        vec![],
        vec![0],
        vec![1],
        vec![5],
        vec![2, 0, 3],
        vec![3, 1, 4],
        vec![1; 8],
        vec![1; 9],
        vec![2, 1, 1, 1, 1, 1, 1, 1, 3],
        vec![1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2],
    ]
}

pub(crate) fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Distinct edge byte patterns for an element of `width` bytes: all-zero, all-one, a sign
/// bit, and an ascending run, so a lane or width mix-up changes the bytes.
fn patterns(width: usize) -> [Vec<u8>; 4] {
    let mut sign = vec![0u8; width];
    sign[width - 1] = 0x80;
    [
        vec![0; width],
        vec![0xff; width],
        sign,
        (0..width).map(|byte| byte as u8 + 1).collect(),
    ]
}

pub(crate) fn element_from_bytes<T: Element>(bytes: &[u8]) -> T {
    assert_eq!(bytes.len(), size_of::<T>());
    // SAFETY: every built-in element but `Bool` accepts every byte pattern, the caller
    // gives `Bool` only 0 or 1, and the read is unaligned over a slice of `size_of::<T>()`.
    unsafe { bytes.as_ptr().cast::<T>().read_unaligned() }
}

pub(crate) fn bytes_of<T: Element>(values: &[T]) -> Vec<u8> {
    // SAFETY: `Element` values are plain bytes of `size_of::<T>()` with no padding here.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values)).to_vec()
    }
}

/// The iterator entry points for one element type keep exact bits at every shape, and the
/// dtype, contiguous layout and rank facts agree with the shape.
fn exact_bits<T: Element>(patterns: &[Vec<u8>]) {
    let dtype = T::descriptor();
    for shape in shapes() {
        let count = numel(&shape);
        let values: Vec<T> = (0..count)
            .map(|index| element_from_bytes(&patterns[index % patterns.len()]))
            .collect();
        let expected = bytes_of(&values);

        let tensor = Tensor::from_iter(values.iter().copied(), &shape).unwrap();
        assert_eq!(tensor.dtype().identity(), dtype.identity());
        assert_eq!(tensor.shape(), shape.as_slice());
        assert_eq!(tensor.numel(), count);
        assert_eq!(tensor.layout().is_empty(), count == 0);
        assert!(tensor.retain_grad().is_err());
        assert_eq!(bytes_of(&tensor.to_vec::<T>().unwrap()), expected);

        // An iterator without an exact size hint takes the same path to the same bytes.
        let hidden = Tensor::from_iter(values.iter().copied().filter(|_| true), &shape).unwrap();
        assert_eq!(bytes_of(&hidden.to_vec::<T>().unwrap()), expected);
    }
}

fn exact_slice_and_scalar<T: Element>(patterns: &[Vec<u8>]) {
    let values: Vec<T> = patterns
        .iter()
        .map(|bytes| element_from_bytes(bytes))
        .collect();
    let tensor = Tensor::from_slice(&values).unwrap();
    assert_eq!(tensor.shape(), [values.len()]);
    assert_eq!(bytes_of(&tensor.to_vec::<T>().unwrap()), bytes_of(&values));
    let empty = Tensor::from_slice::<T>(&[]).unwrap();
    assert_eq!(empty.shape(), [0]);
    assert!(empty.to_vec::<T>().unwrap().is_empty());

    for value in values {
        let scalar = Tensor::scalar(value).unwrap();
        assert_eq!(scalar.rank(), 0);
        assert_eq!(scalar.numel(), 1);
        assert_eq!(bytes_of(&scalar.to_vec::<T>().unwrap()), bytes_of(&[value]));
    }
}

macro_rules! per_type {
    ($name:ident, $check:ident) => {
        #[test]
        fn $name() {
            macro_rules! run {
                ($ty:ty) => {{
                    let patterns = patterns(size_of::<$ty>());
                    $check::<$ty>(&patterns);
                }};
            }
            run!(i8);
            run!(i16);
            run!(i32);
            run!(i64);
            run!(i128);
            run!(u8);
            run!(u16);
            run!(u32);
            run!(u64);
            run!(u128);
            run!(f32);
            run!(f64);
            run!(F16);
            run!(Bf16);
            run!(C64);
            run!(C128);
        }
    };
}

per_type!(
    iterator_entry_keeps_exact_bits_for_every_type_and_shape,
    exact_bits
);
per_type!(
    slice_and_scalar_entries_keep_exact_bits_for_every_type,
    exact_slice_and_scalar
);

#[test]
fn bool_entries_encode_zero_and_one_at_every_shape() {
    for shape in shapes() {
        let count = numel(&shape);
        let flags: Vec<Bool> = (0..count).map(|index| Bool((index % 2) as u8)).collect();
        let tensor = Tensor::from_iter(flags.iter().copied(), &shape).unwrap();
        assert_eq!(tensor.dtype().identity(), BOOL_DTYPE.identity());
        assert_eq!(tensor.shape(), shape.as_slice());
        assert_eq!(tensor.to_vec::<Bool>().unwrap(), flags);
    }

    let flags = [true, false, false, true, true];
    let tensor = Tensor::from_bool_slice(&flags).unwrap();
    assert_eq!(tensor.shape(), [5]);
    let expected: Vec<Bool> = flags.iter().map(|&flag| Bool::from_bool(flag)).collect();
    assert_eq!(tensor.to_vec::<Bool>().unwrap(), expected);
    let empty = Tensor::from_bool_slice(&[]).unwrap();
    assert_eq!(empty.shape(), [0]);
    assert_eq!(empty.dtype().identity(), BOOL_DTYPE.identity());

    for flag in [false, true] {
        let scalar = Tensor::scalar(Bool::from_bool(flag)).unwrap();
        assert_eq!(scalar.to_vec::<Bool>().unwrap(), [Bool::from_bool(flag)]);
    }
}

/// `zeros_with` for one element type equals its dtype's zero encoding at every shape.
fn zero_encoding<T: Element>(_patterns: &[Vec<u8>]) {
    let dtype = T::descriptor();
    for shape in shapes() {
        let tensor = Tensor::zeros_with(&shape, TensorOptions::new(dtype)).unwrap();
        assert_eq!(tensor.dtype().identity(), dtype.identity());
        assert_eq!(tensor.shape(), shape.as_slice());
        assert_eq!(tensor.layout().element_stride(), dtype.element_stride());
        let count = numel(&shape);
        assert_eq!(tensor.layout().address_span().is_none(), count == 0);
        let expected: Vec<u8> = dtype.zero_encoding().repeat(count);
        assert_eq!(bytes_of(&tensor.to_vec::<T>().unwrap()), expected);
    }
}

per_type!(
    zeros_with_writes_the_zero_encoding_of_every_dtype_at_every_shape,
    zero_encoding
);

#[test]
fn zeros_with_bool_and_the_default_options_dtype() {
    for shape in shapes() {
        let tensor = Tensor::zeros_with(&shape, TensorOptions::new(&BOOL_DTYPE)).unwrap();
        assert_eq!(tensor.dtype().identity(), BOOL_DTYPE.identity());
        assert_eq!(
            tensor.to_vec::<Bool>().unwrap(),
            vec![Bool(0); numel(&shape)]
        );
        let default = Tensor::zeros_with(&shape, TensorOptions::default()).unwrap();
        assert_eq!(default.dtype().identity(), F32_DTYPE.identity());
        assert_eq!(default.to_vec::<f32>().unwrap(), vec![0.0; numel(&shape)]);
    }
}

#[test]
fn f32_fills_keep_every_bit_pattern_and_the_default_dtype() {
    let patterns = [
        0u32,
        0x8000_0000,
        1,
        0x007f_ffff,
        0x3f80_0000,
        0x7f7f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc1_2345,
        0xffa0_0001,
    ];
    for shape in shapes() {
        let count = numel(&shape);
        let zeros = Tensor::zeros(&shape).unwrap();
        let ones = Tensor::ones(&shape).unwrap();

        for tensor in [&zeros, &ones] {
            assert_eq!(tensor.dtype().identity(), F32_DTYPE.identity());
            assert_eq!(tensor.shape(), shape.as_slice());
        }

        let bits = |tensor: &Tensor| -> Vec<u32> {
            tensor
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect()
        };

        assert_eq!(bits(&zeros), vec![0; count]);
        assert_eq!(bits(&ones), vec![1.0f32.to_bits(); count]);

        for bit_pattern in patterns {
            let tensor = Tensor::full(&shape, f32::from_bits(bit_pattern)).unwrap();
            assert_eq!(bits(&tensor), vec![bit_pattern; count]);
        }
    }
}

#[test]
fn constructed_values_are_detached_ready_and_independent() {
    let first = Tensor::full(&[3], 2.0).unwrap();
    let second = Tensor::full(&[3], 2.0).unwrap();
    let read_first = first.host_read::<f32>().unwrap();
    let read_second = second.host_read::<f32>().unwrap();
    assert_ne!(
        read_first.as_slice().as_ptr(),
        read_second.as_slice().as_ptr()
    );

    for tensor in [
        &first,
        &Tensor::scalar(1.0f32).unwrap(),
        &Tensor::zeros(&[0]).unwrap(),
    ] {
        assert!(tensor.grad().is_none());
        assert!(tensor.retain_grad().is_err());
    }
}
