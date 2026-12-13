use crate::ops::min::kernels::integer_lanes::Integer;
use crate::ops::shared::simd::Isa;

#[test]
fn packed_integer_tiles_match_stable_order_for_every_width_offset_and_tail() {
    macro_rules! check {
        ($($element:ty),*) => {$(
            packed::<$element>(<$element>::MIN, <$element>::MAX, <$element>::MAX / 2);
        )*};
    }
    check!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);
}

fn packed<E: Integer + std::fmt::Debug>(least: E, greatest: E, middle: E) {
    for isa in [None, Some(Isa::Sse), Some(Isa::Avx2)] {
        if !Isa::optional_available(isa) {
            continue;
        }
        for length in 1..=65 {
            for offset in 0..4 {
                let mut storage = vec![middle; offset + length];
                for (step, value) in storage[offset..].iter_mut().enumerate() {
                    *value = [least, middle, greatest][(step * 17 + length) % 3];
                }

                let values = &storage[offset..];
                let mut ordered: Vec<_> = values.iter().copied().enumerate().collect();
                ordered.sort_by_key(|entry| entry.1);
                let first_max = ordered
                    .iter()
                    .find(|entry| entry.1 == ordered.last().unwrap().1)
                    .unwrap()
                    .0;

                for (minimum, expected) in [(true, ordered[0].0), (false, first_max)] {
                    assert_eq!(
                        E::packed(values, (minimum, isa)),
                        expected,
                        "{isa:?}, length {length}, offset {offset}, minimum {minimum}"
                    );
                }
            }
        }

        // Lane zero sees the later equal winner: a horizontal merge must compare indices.
        let width = E::width(isa);
        for minimum in [true, false] {
            let mut values = vec![middle; width * 2 + 1];
            values[width - 1] = if minimum { least } else { greatest };
            values[width] = values[width - 1];
            assert_eq!(E::packed(&values, (minimum, isa)), width - 1);
        }
    }
}

#[test]
fn integer_tiles_compare_64_bit_halves_in_exact_signed_and_unsigned_order() {
    for (least, greatest, middle) in [
        (0x7fff_ffffi64, 0xffff_ffff, 0x8000_0000),
        (-0x8000_0001, -0x7fff_ffff, -0x8000_0000),
        (i64::MIN, 0, -1),
    ] {
        packed(least, greatest, middle);
        independent(least, greatest, middle);
    }

    for (least, greatest, middle) in [
        (
            0x8000_0000_7fff_ffffu64,
            0x8000_0000_ffff_ffff,
            0x8000_0000_8000_0000,
        ),
        (i64::MAX as u64, u64::MAX, 1u64 << 63),
    ] {
        packed(least, greatest, middle);
        independent(least, greatest, middle);
    }
}

#[test]
fn independent_integer_tiles_keep_the_first_extreme_in_every_native_lane() {
    macro_rules! check {
        ($($element:ty),*) => {$(
            independent::<$element>(<$element>::MIN, <$element>::MAX, <$element>::MAX / 2);
        )*};
    }
    check!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);
}

fn independent<E: Integer>(least: E, greatest: E, middle: E) {
    for isa in [None, Some(Isa::Sse), Some(Isa::Avx2)] {
        if !Isa::optional_available(isa) {
            continue;
        }

        let width = E::width(isa);
        let stride = width + 3;

        for minimum in [true, false] {
            let mut storage = vec![middle; 1 + 9 * stride];
            for lane in 0..width {
                let first = lane % 4 + 1;
                let winner = if minimum { least } else { greatest };
                storage[1 + first * stride + lane] = winner;
                storage[1 + 8 * stride + lane] = winner;
            }

            // SAFETY: the offset storage contains all nine full stride-separated tiles;
            // optional_available established the ISA. The storage outlives the scan.
            let indices =
                unsafe { E::independent(storage.as_ptr().add(1), (9, stride), (minimum, isa)) };

            for (lane, &index) in indices.iter().enumerate().take(width) {
                assert_eq!(index, lane % 4 + 1);
            }
        }
    }
}
