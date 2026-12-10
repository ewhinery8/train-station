use super::apply;
use crate::dtype::F16;
use crate::ops::logsumexp::kernels::typed::{Storage, exponential};
use crate::ops::shared::simd::Isa;

trait Check: Storage + Copy {
    type Word: Copy + PartialEq + std::fmt::Debug;
    fn word(self) -> Self::Word;
    fn canary() -> Self;
}

impl Check for f32 {
    type Word = u32;
    fn word(self) -> u32 {
        self.to_bits()
    }
    fn canary() -> Self {
        f32::from_bits(0x7fc1_2345)
    }
}

impl Check for f64 {
    type Word = u64;
    fn word(self) -> u64 {
        self.to_bits()
    }
    fn canary() -> Self {
        f64::from_bits(0x7ff8_1234_5678_9abc)
    }
}

impl Check for F16 {
    type Word = u16;
    fn word(self) -> u16 {
        self.to_bits()
    }
    fn canary() -> Self {
        Self::from_bits(0x7e01)
    }
}

fn each_isa(mut body: impl FnMut(Option<Isa>)) {
    for isa in [None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)] {
        if Isa::optional_available(isa) {
            body(isa);
        }
    }
}

fn check<S: Check>(source: &[S], scale: S::Acc, published: S::Acc) {
    let count = source.len();
    let canary = S::canary();
    let mut backed = vec![canary; count + 2];
    backed[1..count + 1].copy_from_slice(source);

    each_isa(|isa| {
        let mut destination = vec![canary; count + 2];
        // SAFETY: one canary element guards each side of the row; `isa` is host-available.
        unsafe {
            apply(
                isa,
                super::Span {
                    source: backed.as_ptr().add(1),
                    destination: destination.as_mut_ptr().add(1),
                    count,
                    scale,
                    published,
                },
            );
        }

        assert_eq!(destination[0].word(), canary.word());
        assert_eq!(destination[count + 1].word(), canary.word());
        assert_eq!(backed[0].word(), canary.word());
        assert_eq!(backed[count + 1].word(), canary.word());

        for (index, value) in source.iter().enumerate() {
            let expected = S::narrow(scale * exponential(value.widen() - published)).word();
            assert_eq!(
                destination[index + 1].word(),
                expected,
                "{isa:?} count {count} index {index}"
            );
        }
    });
}

fn finite(index: usize) -> f32 {
    let mixed = 0x9E37_79B9u32.wrapping_mul(index as u32 + 1);
    if index.is_multiple_of(11) {
        -0.0
    } else {
        ((mixed % 20_001) as i32 - 10_000) as f32 / 64.0
    }
}

#[test]
fn packed_rows_match_scalar_exp_scale_at_tails() {
    let lengths = [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65];
    for count in lengths {
        let values: Vec<f32> = (0..count).map(finite).collect();
        check(&values, 1.5, -0.25);
        check(&values, 0.0, f32::INFINITY);
        let wide: Vec<f64> = values.iter().map(|value| f64::from(*value)).collect();
        check(&wide, 1.5, -0.25);
        let half: Vec<F16> = values.iter().copied().map(F16::from_f32).collect();
        check(&half, 1.5, -0.25);
    }

    let mut special = vec![0.25f32; 65];
    for position in [0, 1, 7, 8, 15, 16, 31, 32, 63, 64] {
        special[position] = f32::NAN;
        special[(position + 3) % 65] = f32::INFINITY;
        special[(position + 5) % 65] = f32::NEG_INFINITY;
        special[(position + 9) % 65] = -0.0;
        special[(position + 13) % 65] = f32::from_bits(1);
    }
    check(&special, 1.0, 0.25);
    check(&special, 2.0, 0.25);
    let published = special[64];
    check(&special, 1.0, published);
}
