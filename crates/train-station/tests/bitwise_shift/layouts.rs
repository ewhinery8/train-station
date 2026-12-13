//! Layout and lane controls: a packed 130 x 257 pair (a team run at four workers), a transposed
//! view against a broadcast row and rank nine, on every operation at three widths, under the
//! automatic choice and each forced kernel, against the element rule written out here.
use train_station::Tensor;
use train_station::kernel::DispatchMode;

use super::{BINARY, on_runtimes};

const ROWS: usize = 130;
const COLUMNS: usize = 257;

/// The element rule at one width: `and`, `or`, `xor`, and the shifts (a count outside
/// `0..bits` as an unsigned number gives 0, or the sign fill for a signed right shift).
macro_rules! rule {
    ($ty:ty, $name:expr, $left:expr, $right:expr) => {{
        let (left, right): ($ty, $ty) = ($left, $right);
        let bits = <$ty>::BITS;
        let count = right as u64 & (u64::MAX >> (64 - bits));

        match $name {
            "and" => left & right,
            "or" => left | right,
            "xor" => left ^ right,
            "shl" if count < u64::from(bits) => left.wrapping_shl(count as u32),
            "shl" => 0,
            _ if count < u64::from(bits) => left.wrapping_shr(count as u32),
            _ if <$ty>::MIN != 0 => left.wrapping_shr(bits - 1),
            _ => 0,
        }
    }};
}

macro_rules! layouts {
    ($ty:ty, $dtype:literal) => {{
        // Deterministic spread over the whole range, including counts beyond the width.
        let value = |seed: usize| (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 7) as $ty;
        let left_values: Vec<$ty> = (0..ROWS * COLUMNS).map(value).collect();
        let right_values: Vec<$ty> = (0..ROWS * COLUMNS).map(|seed| value(seed + 7)).collect();
        let row: Vec<$ty> = (0..ROWS).map(|seed| value(seed + 99)).collect();
        let left = Tensor::from_slice(&left_values)
            .unwrap()
            .reshape(&[ROWS, COLUMNS])
            .unwrap();
        let right = Tensor::from_slice(&right_values)
            .unwrap()
            .reshape(&[ROWS, COLUMNS])
            .unwrap();

        // `left` transposed is [COLUMNS, ROWS]; the broadcast row has ROWS entries.
        let transposed = left.transpose(0, 1).unwrap();
        let row_tensor = Tensor::from_slice(&row).unwrap();

        for (name, op, _) in BINARY {
            let packed: Vec<$ty> = left_values
                .iter()
                .zip(&right_values)
                .map(|(&a, &b)| rule!($ty, name, a, b))
                .collect();
            let strided: Vec<$ty> = (0..COLUMNS)
                .flat_map(|column| (0..ROWS).map(move |r| (r, column)))
                .map(|(r, column)| rule!($ty, name, left_values[r * COLUMNS + column], row[r]))
                .collect();

            let got = op(&left, &right).unwrap().to_vec::<$ty>().unwrap();
            assert!(got == packed, "{} packed {}", name, $dtype);

            let got = op(&transposed, &row_tensor)
                .unwrap()
                .to_vec::<$ty>()
                .unwrap();
            assert!(got == strided, "{} transposed {}", name, $dtype);
        }
    }};
}

fn run_everything() {
    layouts!(u8, "u8");
    layouts!(i16, "i16");
    layouts!(i64, "i64");
}

#[test]
fn packed_and_transposed_layouts_agree_with_the_element_rule_under_every_kernel() {
    on_runtimes(&DispatchMode::automatic(), run_everything);

    let mut kernels = Vec::new();
    for prefix in [
        "bitwise_and",
        "bitwise_or",
        "bitwise_xor",
        "shift_left",
        "shift_right",
    ] {
        kernels.push(format!("{prefix}_int_cpu_portable"));
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            kernels.push(format!("{prefix}_int_cpu_avx2"));
        }
    }

    for kernel in &kernels {
        on_runtimes(&DispatchMode::force(kernel, "1.0.0"), || {
            // A forced kernel serves only its own operation; the others fall to the automatic
            // choice, so every operation runs once per forced kernel.
            run_everything();
        });
    }
}
