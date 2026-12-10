use std::rc::Rc;

use super::item_adjoint;
use crate::error::ErrorKind;
use crate::gradtrack::{ItemPosition, ItemSave};
use crate::layout::Layout;
use crate::ops::shared::tests::test_support::bits;
use crate::tensor::Tensor;

fn save(shape: &[usize], position: ItemPosition) -> ItemSave {
    ItemSave {
        parent: Rc::new(Layout::from_shape(shape, 4).unwrap()),
        position,
    }
}

fn bits_of(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn item_adjoint_is_the_one_hot_of_its_position() {
    let element = save(&[2, 3], ItemPosition::Element { index: 4 });
    let seed = Tensor::scalar(-0.0f32).unwrap();
    let dense = item_adjoint(&element, &seed).unwrap();
    assert_eq!(dense.shape(), &[2, 3]);
    assert_eq!(bits(&dense), bits_of(&[0.0, 0.0, 0.0, 0.0, -0.0, 0.0]));

    // A strided cotangent: the second column of a 2 x 2 tensor.
    let wide = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap();
    let column = wide.select(1, 1).unwrap();
    assert!(!column.layout().is_contiguous());
    let slab = save(&[2, 3], ItemPosition::Slab { dim: 1, index: 2 });
    let dense = item_adjoint(&slab, &column).unwrap();
    assert_eq!(
        dense.to_vec::<f32>().unwrap(),
        [0.0, 0.0, 2.0, 0.0, 0.0, 4.0]
    );

    // A contiguous row, and a cotangent broadcast with a zero stride.
    let row = save(&[2, 3], ItemPosition::Slab { dim: 0, index: 1 });
    let gy = Tensor::from_slice(&[7.0f32, 8.0, 9.0]).unwrap();
    let dense = item_adjoint(&row, &gy).unwrap();
    assert_eq!(
        dense.to_vec::<f32>().unwrap(),
        [0.0, 0.0, 0.0, 7.0, 8.0, 9.0]
    );
    let spread = Tensor::scalar(5.0f32).unwrap().expand(&[3]).unwrap();
    let dense = item_adjoint(&row, &spread).unwrap();
    assert_eq!(
        dense.to_vec::<f32>().unwrap(),
        [0.0, 0.0, 0.0, 5.0, 5.0, 5.0]
    );

    // Three-dimensional slab in the middle axis.
    let middle = save(&[2, 3, 2], ItemPosition::Slab { dim: 1, index: 1 });
    let gy = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let dense = item_adjoint(&middle, &gy).unwrap();
    assert_eq!(
        dense.to_vec::<f32>().unwrap(),
        [0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]
    );

    // A parent with no elements has a zero-element cotangent.
    let hollow = save(&[3, 0], ItemPosition::Slab { dim: 0, index: 1 });
    let none = Tensor::zeros(&[0]).unwrap();
    assert_eq!(item_adjoint(&hollow, &none).unwrap().shape(), &[3, 0]);
}

#[test]
fn item_adjoint_rejects_a_mismatched_cotangent() {
    let slab = save(&[2, 3], ItemPosition::Slab { dim: 0, index: 1 });
    let short = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    assert_eq!(
        item_adjoint(&slab, &short).err().unwrap().kind(),
        ErrorKind::Gradient
    );
    let scalar = Tensor::scalar(1.0f32).unwrap();
    assert_eq!(
        item_adjoint(&slab, &scalar).err().unwrap().kind(),
        ErrorKind::Gradient
    );
    let outside = save(&[2, 3], ItemPosition::Element { index: 6 });
    assert_eq!(
        item_adjoint(&outside, &scalar).err().unwrap().kind(),
        ErrorKind::Gradient
    );
    let beyond = save(&[2, 3], ItemPosition::Slab { dim: 2, index: 0 });
    assert_eq!(
        item_adjoint(&beyond, &scalar).err().unwrap().kind(),
        ErrorKind::Gradient
    );
    let flag = Tensor::from_bool_slice(&[true])
        .unwrap()
        .reshape(&[])
        .unwrap();
    let element = save(&[2, 3], ItemPosition::Element { index: 0 });
    assert_eq!(
        item_adjoint(&element, &flag).err().unwrap().kind(),
        ErrorKind::Gradient
    );
}

#[test]
fn the_view_vjp_of_an_item_save_is_its_total_adjoint() {
    use crate::gradtrack::{SavedOrigin, SavedValue};
    let element = save(&[2, 3], ItemPosition::Element { index: 2 });
    let saved = [SavedValue::from_item(
        element.clone(),
        SavedOrigin::input(0),
        crate::dtype::F32_DTYPE.identity(),
    )];
    let seed = Tensor::scalar(3.0f32).unwrap();

    let parts = crate::gradtrack::view::view_vjp(&(), &saved, std::slice::from_ref(&seed)).unwrap();

    assert_eq!(parts.len(), 1);
    assert_eq!(
        parts[0].to_vec::<f32>().unwrap(),
        [0.0, 0.0, 3.0, 0.0, 0.0, 0.0]
    );
    assert!(saved[0].item().is_some() && saved[0].view().is_err());
    assert_eq!(saved[0].layout().shape(), &[2, 3]);
    assert!(saved[0].tensor().is_err());
}
