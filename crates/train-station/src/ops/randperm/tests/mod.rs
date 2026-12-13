use crate::dtype::NumericKind;
use crate::ops::{
    randperm::{Randperm, RandpermAttributes},
    shared::construction::Construct,
};
use crate::{ErrorKind, GeneratorState, I32_DTYPE, Tensor, TensorOptions};

const KEY: GeneratorState = GeneratorState {
    seed: 23,
    counter: 7,
};

#[test]
fn i32_and_i64_use_identical_shuffle_decisions_and_distinct_keys() {
    for count in [0, 1, 2, 17, 257, 65_537] {
        let wide = RandpermAttributes {
            shape: [count],
            generator: KEY,
            kind: NumericKind::I64,
        };
        let narrow = RandpermAttributes {
            kind: NumericKind::I32,
            ..wide
        };

        let mut output_wide = vec![0i64; count];
        let mut output_narrow = vec![0i32; count];

        // SAFETY: exclusive aligned buffers hold each complete serial output in its dtype.
        unsafe {
            Randperm::write(&wide, output_wide.as_mut_ptr().cast(), (0, count)).unwrap();
            Randperm::write(&narrow, output_narrow.as_mut_ptr().cast(), (0, count)).unwrap();
        }

        assert!(
            output_wide
                .iter()
                .zip(&output_narrow)
                .all(|(&wide, &narrow)| wide == i64::from(narrow))
        );

        let mut sorted = output_narrow;
        sorted.sort_unstable();
        assert!(
            sorted
                .iter()
                .enumerate()
                .all(|(index, &value)| index as i32 == value)
        );
        assert_ne!(Randperm::key(&wide), Randperm::key(&narrow));

        let mut legacy = vec![1];
        for word in [KEY.seed, KEY.counter, count as u64] {
            legacy.extend(word.to_le_bytes());
        }
        assert_eq!(
            Randperm::key(&wide),
            crate::operation::OperationKey::new(legacy)
        );
    }
}

#[test]
fn i32_index_bound_checks_the_largest_index_and_preserves_counter_reservation() {
    let exhausted = GeneratorState {
        seed: 23,
        counter: u64::MAX,
    };

    let error = Tensor::randperm_with(
        i32::MAX as usize + 1,
        exhausted,
        TensorOptions::new(&I32_DTYPE),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind(), ErrorKind::Shape);
    assert_eq!(error.message(), "random counter exhausted");

    let error = Tensor::randperm_with(
        i32::MAX as usize + 2,
        exhausted,
        TensorOptions::new(&I32_DTYPE),
    )
    .err()
    .unwrap();
    assert_eq!(error.kind(), ErrorKind::Shape);
    assert_eq!(error.message(), "randperm indices exceed the output dtype");

    for count in [0, 1] {
        let tensor =
            Tensor::randperm_with(count, exhausted, TensorOptions::new(&I32_DTYPE)).unwrap();
        assert_eq!(tensor.dtype(), &I32_DTYPE);
    }

    let float = Tensor::randperm_with(1, exhausted, TensorOptions::new(&crate::F32_DTYPE)).unwrap();
    assert_eq!(float.to_vec::<f32>().unwrap(), [0.0]);

    for dtype in [&crate::BOOL_DTYPE, &crate::U32_DTYPE, &crate::I128_DTYPE] {
        assert_eq!(
            Tensor::randperm_with(0, KEY, TensorOptions::new(dtype))
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Dtype
        );
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn f64_index_bound_uses_exact_integer_precision() {
    let exhausted = GeneratorState {
        seed: 23,
        counter: u64::MAX,
    };
    let options = TensorOptions::new(&crate::F64_DTYPE);
    let largest_index = 1usize << 53;

    let at_bound = Tensor::randperm_with(largest_index + 1, exhausted, options)
        .err()
        .unwrap();
    assert_eq!(at_bound.kind(), ErrorKind::Shape);
    assert_eq!(at_bound.message(), "random counter exhausted");

    let above_bound = Tensor::randperm_with(largest_index + 2, exhausted, options)
        .err()
        .unwrap();
    assert_eq!(above_bound.kind(), ErrorKind::Shape);
    assert_eq!(
        above_bound.message(),
        "randperm indices exceed the output dtype"
    );
}
