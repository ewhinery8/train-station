use std::rc::Rc;

use crate::error::ErrorKind;
use crate::gradtrack::sparse::checks::check_item;
use crate::gradtrack::{ItemPosition, ItemSave};
use crate::layout::Layout;
use crate::tensor::Tensor;

#[test]
fn empty_item_region_preserves_position_shape_and_dtype_checks() {
    let parent = Rc::new(Layout::from_shape(&[2, 0, 3], 4).unwrap());
    let seed = Tensor::zeros(&[2, 0]).unwrap();
    for position in [
        ItemPosition::Element { index: 0 },
        ItemPosition::Slab { dim: 1, index: 0 },
        ItemPosition::Slab { dim: 2, index: 3 },
        ItemPosition::Slab { dim: 3, index: 0 },
    ] {
        let item = ItemSave {
            parent: Rc::clone(&parent),
            position,
        };
        assert_eq!(
            check_item(&item, &seed).err().unwrap().kind(),
            ErrorKind::Gradient
        );
    }

    let item = ItemSave {
        parent,
        position: ItemPosition::Slab { dim: 2, index: 2 },
    };
    let region = check_item(&item, &seed).unwrap();
    assert_eq!(
        (region.outer, region.size, region.inner, region.index),
        (0, 0, 0, 0)
    );

    let wrong_shape = Tensor::zeros(&[0]).unwrap();
    assert_eq!(
        check_item(&item, &wrong_shape).err().unwrap().kind(),
        ErrorKind::Gradient
    );
    let wrong_dtype = Tensor::from_iter(std::iter::empty::<f64>(), seed.shape()).unwrap();
    assert_eq!(
        check_item(&item, &wrong_dtype).err().unwrap().kind(),
        ErrorKind::Dtype
    );
}

#[repr(align(16))]
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
struct Bytes([u8; 9]);
fn check<E: crate::dtype::F32Storage + crate::gradtrack::sparse::ItemScalar>() {
    use super::super::{Write, copy_or_add};
    let values = [E::compress(1.5), E::compress(-0.5)];
    let mut bytes = Bytes::default();
    assert!(size_of_val(&values) < bytes.0.len());

    // SAFETY: the separate initialized byte buffer spans both encoded native values after
    // its prefix.
    unsafe {
        std::ptr::copy_nonoverlapping(
            values.as_ptr().cast::<u8>(),
            bytes.0.as_mut_ptr().add(1),
            size_of_val(&values),
        );
    }

    // SAFETY: the prefix is inside the initialized buffer.
    let source = unsafe { bytes.0.as_ptr().add(1) };
    assert!(!source.cast::<E>().is_aligned());

    let mut target = [E::compress(0.25), E::compress(2.0)];
    // SAFETY: target and the initialized encoded source are distinct, complete two-element
    // spans.
    unsafe {
        copy_or_add(source, &mut target, Write::Add);
    }

    assert_eq!(target.map(E::expand), [1.75, 1.5]);

    // SAFETY: the same complete nonoverlapping spans remain live.
    unsafe {
        copy_or_add(source, &mut target, Write::Store);
    }

    assert_eq!(target.map(E::expand), [1.5, -0.5]);
}

#[test]
fn item_cotangents_copy_and_add_unaligned_f32_f16_and_bf16_encodings() {
    check::<f32>();
    check::<crate::F16>();
    check::<crate::Bf16>();
}
