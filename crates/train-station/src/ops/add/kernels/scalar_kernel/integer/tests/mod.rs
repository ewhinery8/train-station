use crate::error::ErrorKind;
use crate::ops::add::scalar_rhs::forward;
use crate::tensor::Tensor;
use crate::tensor::scalar_rhs::ScalarRhs;

#[test]
fn integer_scalar_strided_walk_preserves_logical_order() {
    let source = Tensor::from_iter([1i64, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    let transposed = source.transpose(0, 1).unwrap();
    let result = forward::<2>(&transposed, ScalarRhs::Int(-3)).unwrap();

    assert_eq!(result.shape(), &[3, 2]);
    assert_eq!(result.to_vec::<i64>().unwrap(), [-3, -12, -6, -15, -9, -18]);
    assert_eq!(source.to_vec::<i64>().unwrap(), [1, 2, 3, 4, 5, 6]);
}

#[test]
fn integer_scalar_modulus_handles_zero_empty_and_signed_minimum() {
    let source = Tensor::from_slice(&[i64::MIN, -5, 5]).unwrap();
    for operation in [
        forward::<4>(&source, ScalarRhs::Int(-1)),
        forward::<5>(&source, ScalarRhs::Int(-1)),
    ] {
        assert_eq!(operation.unwrap().to_vec::<i64>().unwrap(), [0, 0, 0]);
    }
    assert_eq!(
        forward::<4>(&source, ScalarRhs::Int(3))
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [1, 1, 2]
    );
    assert_eq!(
        forward::<5>(&source, ScalarRhs::Int(3))
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [-2, -2, 2]
    );

    for operation in [
        forward::<4>(&source, ScalarRhs::Int(0)),
        forward::<5>(&source, ScalarRhs::Int(0)),
    ] {
        let result = operation.and_then(|tensor| tensor.to_vec::<i64>());
        assert_eq!(result.unwrap_err().kind(), ErrorKind::Execution);
    }

    let empty = Tensor::from_slice::<i64>(&[]).unwrap();
    assert!(
        forward::<4>(&empty, ScalarRhs::Int(0))
            .unwrap()
            .to_vec::<i64>()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn integer_scalar_splat_preserves_all_128_bits() {
    let source = Tensor::from_slice(&[i128::MIN, (1i128 << 100) + 7]).unwrap();
    assert_eq!(
        forward::<0>(&source, ScalarRhs::Int(-1))
            .unwrap()
            .to_vec::<i128>()
            .unwrap(),
        [i128::MAX, (1i128 << 100) + 6]
    );

    let unsigned = Tensor::from_slice(&[u128::MAX, 1u128 << 100]).unwrap();
    assert_eq!(
        forward::<2>(&unsigned, ScalarRhs::Int(-1))
            .unwrap()
            .to_vec::<u128>()
            .unwrap(),
        [1, 0u128.wrapping_sub(1u128 << 100)]
    );
}
