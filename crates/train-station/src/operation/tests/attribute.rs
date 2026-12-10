//! Attribute snapshots preserve concrete types, scalar bits and Clone ownership.

use std::any::Any;
use std::fmt::Debug;
use std::mem::size_of;
use std::sync::Arc;

use crate::gradtrack::SavedAttributes;
use crate::operation::attributes::{CopyAttributes, InvocationAttributes};
use crate::ops::shared::normalization::{Normalization, NormalizationKind};
use crate::ops::{
    AddcdivScalar, AddcmulScalar, LerpScalar, LerpWeight, Linear, Matmul, ScalarBits,
};
use crate::tensor::ScalarRhs;
use crate::tests::Arm;

fn assert_inline_snapshot<A: Any + Clone + Debug + Eq + Send + Sync>(attributes: A) {
    let probe = Arm::new();
    let invocation = InvocationAttributes::capture(&attributes);
    let saved: SavedAttributes = invocation.clone().into_saved();
    let cloned = saved.clone();

    assert!(!matches!(invocation, InvocationAttributes::Shared(_)));
    assert_eq!(invocation.as_any().downcast_ref::<A>(), Some(&attributes));
    assert_eq!(saved.as_any().downcast_ref::<A>(), Some(&attributes));
    assert_eq!(cloned.as_any().downcast_ref::<A>(), Some(&attributes));

    drop((invocation, saved, cloned));
    let allocations = probe.hits();
    drop(probe);
    assert_eq!(allocations, 0);
}

#[test]
fn small_copy_attributes_preserve_types_and_bits_without_allocating() {
    assert!(size_of::<CopyAttributes>() <= 48);
    assert!(size_of::<InvocationAttributes>() <= 80);

    assert_inline_snapshot(());
    assert_inline_snapshot(Matmul::new(false, true));
    assert_inline_snapshot(7usize);
    assert_inline_snapshot(-1i64);
    assert_inline_snapshot(Linear::new(false, Some(true)));
    assert_inline_snapshot(ScalarBits {
        real: 0x8000_0000_0000_0000,
        imag: 0xfff8_1234_5678_9abc,
        complex_scalar: true,
        scalar_class: 1,
    });

    for scalar in [
        ScalarRhs::Int(i64::MIN),
        ScalarRhs::Bool(true),
        ScalarRhs::F64(0x8000_0000_0000_0000),
        ScalarRhs::C64(0x7fc1_2345, 0x8000_0000),
        ScalarRhs::C128(0x7ff8_1234_5678_9abc, 0x8000_0000_0000_0000),
    ] {
        assert_inline_snapshot(scalar);
    }

    let nan = f64::from_bits(0x7ff8_1234_5678_9abc);
    assert_inline_snapshot(AddcmulScalar::Complex(-0.0, nan));
    assert_inline_snapshot(AddcdivScalar::Complex(nan, -0.0));
    assert_inline_snapshot(LerpWeight::Scalar(LerpScalar::Complex(-0.0, nan)));
    assert_inline_snapshot(LerpWeight::Tensor);
}

#[test]
fn short_normalization_shapes_and_epsilon_bits_stay_inline() {
    for shape in [&[4][..], &[2, 4][..]] {
        for epsilon in [0.0, -0.0, f64::from_bits(0x7ff8_1234_5678_9abc)] {
            let attributes =
                Normalization::new(NormalizationKind::Layer, shape, (true, true, epsilon)).unwrap();
            assert_inline_snapshot(attributes);
        }
    }
}

#[test]
fn large_normalization_shapes_share_their_captured_allocation() {
    let attributes =
        Normalization::new(NormalizationKind::Layer, &[2, 3, 4], (true, false, 1e-5)).unwrap();
    let invocation = InvocationAttributes::capture(&attributes);
    assert!(matches!(invocation, InvocationAttributes::Shared(_)));

    let probe = Arm::new();
    let saved: SavedAttributes = invocation.clone();
    let cloned = saved.clone();
    let allocations = probe.hits();
    drop(probe);
    assert_eq!(allocations, 0, "cloning must not copy the spilled shape");

    drop((attributes, invocation, saved));
    let actual = cloned.as_any().downcast_ref::<Normalization>().unwrap();
    assert_eq!(actual.shape.as_slice(), &[2, 3, 4]);
    assert_eq!(actual.epsilon().to_bits(), 1e-5f64.to_bits());
}

#[test]
fn extension_attributes_keep_their_clone_contract_and_shared_lifetime() {
    #[derive(Debug, Eq, PartialEq)]
    struct Snapshot(u64);

    impl Clone for Snapshot {
        fn clone(&self) -> Self {
            Self(self.0 + 1)
        }
    }

    let attributes = Snapshot(9);
    let invocation = InvocationAttributes::capture(&attributes);
    let saved: SavedAttributes = invocation.clone();

    let InvocationAttributes::Shared(original) = &invocation else {
        panic!("a small non-Copy extension uses its Clone contract");
    };
    let SavedAttributes::Shared(cloned) = &saved else {
        panic!("saved attributes share the snapshot");
    };

    assert!(Arc::ptr_eq(original, cloned));
    assert_eq!(
        saved.as_any().downcast_ref::<Snapshot>(),
        Some(&Snapshot(10))
    );

    drop(invocation);
    assert_eq!(
        saved.as_any().downcast_ref::<Snapshot>(),
        Some(&Snapshot(10))
    );
}
