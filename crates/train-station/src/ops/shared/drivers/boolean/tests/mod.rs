use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::drivers::packed_binary_tile;
use crate::ops::shared::lanes::{F32x8, Lanes};

#[derive(Clone, Copy)]
struct DivProbe;

impl BinaryBody for DivProbe {
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        left.div(right)
    }
}

/// # Safety
/// The host supports AVX2 and FMA.
/// `left`, `right` and `output` are disjoint, with equal lengths: initialized inputs and an
/// exclusive output.
#[target_feature(enable = "avx2,fma")]
unsafe fn run(left: &[f32], right: &[f32], output: &mut [f32], mask: bool) {
    // SAFETY: all active input/output lanes lie in these exclusive slices.
    unsafe {
        packed_binary_tile::<DivProbe, F32x8>(
            DivProbe,
            left.as_ptr(),
            right.as_ptr(),
            output.as_mut_ptr(),
            0,
            left.len(),
            mask,
        );
    }
}

#[test]
fn division_tiles_preserve_ieee_values_and_tail_canaries() {
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    for length in 0..=17 {
        for mask in [false, true] {
            let left: Vec<_> = (0..length).map(|index| index as f32 + 1.0).collect();
            let right: Vec<_> = (0..length)
                .map(|index| match index % 4 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => 2.0,
                    _ => -2.0,
                })
                .collect();
            let mut output = vec![42.0f32; length + 2];

            // SAFETY: runtime detection proves AVX2/FMA; slices cover active lanes.
            unsafe { run(&left, &right, &mut output[1..length + 1], mask) };

            assert_eq!(output[0], 42.0);
            assert_eq!(output[length + 1], 42.0);

            for index in 0..length {
                assert_eq!(
                    output[index + 1].to_bits(),
                    (left[index] / right[index]).to_bits()
                );
            }
        }
    }
}
