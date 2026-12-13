use train_station::tensor::ScalarRhs;

use crate::worker::CandidateAttributes;

#[test]
fn wrapped_scalar_attributes_preserve_class_and_exact_bits() {
    for value in [i64::MIN, -(1 << 53) - 1, 0, (1 << 53) + 1, i64::MAX] {
        let mut bytes = value.to_le_bytes().to_vec();
        bytes.push(1);
        assert_eq!(ScalarRhs::decode(&bytes).unwrap(), ScalarRhs::Int(value));
    }

    for value in [false, true] {
        assert_eq!(
            ScalarRhs::decode(&[u8::from(value), 2]).unwrap(),
            ScalarRhs::Bool(value)
        );
    }

    for value in [-0.0f64, f64::INFINITY, f64::NAN] {
        assert_eq!(
            ScalarRhs::decode(&value.to_le_bytes()).unwrap(),
            ScalarRhs::F64(value.to_bits())
        );
    }

    for bytes in [vec![], vec![2, 2], vec![0; 7], vec![0; 9]] {
        assert!(ScalarRhs::decode(&bytes).is_err());
    }
}

#[test]
fn integral_scalar_refusals_follow_the_promoted_dispatch_domain() {
    use super::libtorch_scalar_refuses;

    for dtype in ["i64", "u8"] {
        for operation in [
            "add_scalar",
            "sub_scalar",
            "mul_scalar",
            "remainder_scalar",
            "fmod_scalar",
        ] {
            assert!(!libtorch_scalar_refuses(
                operation,
                (dtype, ScalarRhs::Int(2)),
                false,
            ));
        }
    }

    assert!(libtorch_scalar_refuses(
        "add_scalar",
        ("u16", ScalarRhs::Int(2)),
        false,
    ));
    assert!(!libtorch_scalar_refuses(
        "add_scalar",
        ("u16", ScalarRhs::F64(2.0f64.to_bits())),
        false,
    ));
    assert!(!libtorch_scalar_refuses(
        "div_scalar",
        ("u16", ScalarRhs::Int(2)),
        false,
    ));
    assert!(!libtorch_scalar_refuses(
        "remainder_scalar",
        ("bool", ScalarRhs::Int(2)),
        false,
    ));
    assert!(libtorch_scalar_refuses(
        "remainder_scalar",
        ("bool", ScalarRhs::Bool(true)),
        false,
    ));
    assert!(libtorch_scalar_refuses(
        "sub_scalar",
        ("f32", ScalarRhs::Bool(true)),
        false,
    ));
    assert!(libtorch_scalar_refuses(
        "mul_scalar",
        ("i64", ScalarRhs::Int(2)),
        true,
    ));
}
