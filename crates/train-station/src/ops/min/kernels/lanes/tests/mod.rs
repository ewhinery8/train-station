use crate::ops::min::kernels::lanes::{lane_width, scan_independent, scan_packed};
use crate::ops::shared::reduction::Winner;
use crate::ops::shared::simd::Isa;

#[test]
fn packed_lanes_preserve_first_ties_zero_signs_and_nan_payloads() {
    for isa in [None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)] {
        if !Isa::optional_available(isa) {
            continue;
        }
        for extent in 1..=33 {
            for offset in 0..4 {
                for minimum in [true, false] {
                    let mut storage = vec![0.0f32; offset + extent];
                    let values = &mut storage[offset..];
                    values[0] = -0.0;
                    assert_eq!(
                        scan_packed(values, minimum, isa),
                        Winner {
                            bits: (-0.0f32).to_bits(),
                            index: 0
                        }
                    );

                    values.fill(3.0);
                    let first = extent / 3;
                    let last = extent - 1;
                    values[last] = if minimum { -9.0 } else { 9.0 };
                    values[first] = values[last];
                    assert_eq!(
                        scan_packed(values, minimum, isa),
                        Winner {
                            bits: values[first].to_bits(),
                            index: first
                        }
                    );

                    values[last] = f32::from_bits(0x7fc0_0022);
                    values[first] = f32::from_bits(0xff80_0011);
                    assert_eq!(
                        scan_packed(values, minimum, isa),
                        Winner {
                            bits: 0xff80_0011,
                            index: first
                        }
                    );
                }
            }
        }
    }
}

#[test]
fn independent_lanes_keep_each_rows_first_nan_and_index() {
    for isa in [Some(Isa::Sse), Some(Isa::Avx2)] {
        let width = lane_width(isa);
        if width == 1 || !Isa::optional_available(isa) {
            continue;
        }

        let stride = width + 3;
        let extent = 9;
        let mut storage = vec![3.0f32; 1 + extent * stride];

        for lane in 0..width {
            storage[1 + 2 * stride + lane] = f32::from_bits(0x7f80_0011 + lane as u32);
            storage[1 + 8 * stride + lane] = f32::from_bits(0xffc0_0022 + lane as u32);
        }

        for minimum in [true, false] {
            // SAFETY: every stride-separated vector is in the live storage,
            // extent is nonzero and fits u32, and the ISA was checked above.
            let winners = unsafe {
                scan_independent(storage.as_ptr().add(1), (extent, stride), (minimum, isa))
            };

            for (lane, winner) in winners.iter().enumerate().take(width) {
                assert_eq!(
                    *winner,
                    Winner {
                        bits: 0x7f80_0011 + lane as u32,
                        index: 2
                    }
                );
            }
        }
    }
}
