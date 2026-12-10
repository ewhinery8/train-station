use super::{Mode, numeric, verdict};

fn run(from: &str, to: &str, mode: Mode, element: &[u8]) -> Option<Vec<u8>> {
    verdict(numeric(from), numeric(to), mode, element).ok()
}

#[test]
fn float_edges_are_decided_by_exact_bits() {
    // 2147483520.0f32 is the largest F32 below 2^31; 2147483648.0f32 is 2^31.
    assert_eq!(
        run("f32", "i32", Mode::Exact, &2147483520.0f32.to_le_bytes()),
        Some(2_147_483_520i32.to_le_bytes().to_vec())
    );
    assert_eq!(
        run("f32", "i32", Mode::Exact, &2147483648.0f32.to_le_bytes()),
        None
    );
    assert_eq!(
        run(
            "f64",
            "i64",
            Mode::Exact,
            &(-9223372036854775808.0f64).to_le_bytes()
        ),
        Some(i64::MIN.to_le_bytes().to_vec())
    );
    assert_eq!(
        run("f64", "u64", Mode::Truncate, &(-0.9f64).to_le_bytes()),
        Some(vec![0; 8])
    );
    assert_eq!(
        run("f64", "u64", Mode::Truncate, &(-1.0f64).to_le_bytes()),
        None
    );
    assert_eq!(run("f32", "i8", Mode::Exact, &127.5f32.to_le_bytes()), None);
    assert_eq!(
        run("f32", "i8", Mode::Truncate, &(-128.9f32).to_le_bytes()),
        Some(vec![0x80])
    );
    assert_eq!(
        run("f32", "i16", Mode::Saturate, &f32::NAN.to_le_bytes()),
        Some(vec![0, 0])
    );
    assert_eq!(
        run("f32", "i16", Mode::Truncate, &f32::INFINITY.to_le_bytes()),
        None
    );
    assert_eq!(
        run(
            "f32",
            "i16",
            Mode::Saturate,
            &f32::NEG_INFINITY.to_le_bytes()
        ),
        Some(i16::MIN.to_le_bytes().to_vec())
    );
}

#[test]
fn integers_round_to_nearest_even_and_u128_overflows() {
    assert_eq!(
        run("i32", "f32", Mode::Exact, &16_777_217i32.to_le_bytes()),
        Some(16_777_216.0f32.to_le_bytes().to_vec())
    );
    assert_eq!(
        run("i32", "f32", Mode::Exact, &16_777_219i32.to_le_bytes()),
        Some(16_777_220.0f32.to_le_bytes().to_vec())
    );
    assert_eq!(
        run("u128", "f32", Mode::Exact, &u128::MAX.to_le_bytes()),
        Some(f32::INFINITY.to_le_bytes().to_vec())
    );
    assert_eq!(
        run("i64", "f64", Mode::Exact, &((1i64 << 53) + 1).to_le_bytes()),
        Some(9_007_199_254_740_992.0f64.to_le_bytes().to_vec())
    );
    assert_eq!(
        run("i8", "f64", Mode::Exact, &[0x80]),
        Some((-128.0f64).to_le_bytes().to_vec())
    );
}
