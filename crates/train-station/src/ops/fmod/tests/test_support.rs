//! Byte-level fixtures shared by fmod correctness owners.

use crate::Tensor;
use crate::execution::Value;
use crate::layout::visit_logical_offsets;
use crate::tensor::Layout;

pub(in super::super) fn encoded_view(
    values: &[f32],
    geometry: (&[usize], &[isize]),
    offset: usize,
) -> Tensor {
    let layout = Layout::with_offset_strides(geometry.0, offset, geometry.1, 4).unwrap();
    assert_eq!(values.len(), layout.numel());

    let mut bytes = vec![0xa5u8; layout.checkout_bytes(4).div_ceil(4) * 4];
    let mut index = 0;
    visit_logical_offsets(&layout, |start| {
        bytes[start..start + 4].copy_from_slice(&values[index].to_ne_bytes());
        index += 1;
    });

    let storage = Tensor::from_iter(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|value| f32::from_ne_bytes(*value)),
        &[bytes.len() / 4],
    )
    .unwrap();

    Tensor::from_value(Value::alias_layout(storage.value(), layout))
}

/// Avoid the separate aligned native-observation limitation on offset aliases.
pub(in super::super) fn observe(input: &Tensor) -> Vec<f32> {
    let lease = Value::realize(input.value()).unwrap();
    let mut values = Vec::with_capacity(input.numel());

    visit_logical_offsets(input.layout(), |offset| {
        assert!(offset + 4 <= lease.capacity());
        // SAFETY: successful realization initializes each layout-proven scalar
        // byte span; the lease stays alive, and no pointer alignment is assumed.
        values.push(unsafe { lease.as_ptr().add(offset).cast::<f32>().read_unaligned() });
    });

    values
}

pub(in super::super) fn assert_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());

    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        if expected.is_nan() {
            assert!(actual.is_nan(), "lane {index}: {actual:?}");
        } else {
            assert_eq!(actual.to_bits(), expected.to_bits(), "lane {index}");
        }
    }
}

pub(in super::super) fn encodings(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}
