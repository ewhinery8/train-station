use super::{axes, fixture};

#[test]
fn frozen_iteration_axes_and_sparse_seed_have_the_declared_logical_geometry() {
    assert_eq!(axes(0, 1), [Some(0), Some(1)]);
    assert_eq!(axes(2, 1), [None]);
    assert_eq!(axes(4, 7), [None, Some(16)]);

    for dtype in ["f32", "f64"] {
        let fixture = fixture(4, 3, dtype);
        assert_eq!(fixture.tensors()[0].shape(), [33, 17]);
        assert_eq!(fixture.tensors()[1].shape(), [17, 33]);
        assert_eq!(fixture.bases()[1].dtype(), dtype);
        assert!(
            fixture
                .tensors()
                .iter()
                .all(|tensor| tensor.leaf_id().is_none())
        );

        let first = fixture.bases()[1].bytes();
        if dtype == "f64" {
            assert_eq!(f64::from_le_bytes(first[..8].try_into().unwrap()), -0.375);
        } else {
            assert_eq!(f32::from_le_bytes(first[..4].try_into().unwrap()), -0.375);
        }
    }
}
