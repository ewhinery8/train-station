use super::{FIXTURE_DTYPES, FixtureDtype};

#[test]
fn codes_are_dense_names_unique_and_widths_are_powers_of_two() {
    for (index, dtype) in FIXTURE_DTYPES.iter().enumerate() {
        assert_eq!(dtype.code as usize, index + 1);
        assert!(dtype.width.is_power_of_two());
        assert_eq!(FixtureDtype::named(dtype.name), Some(*dtype));
        assert_eq!(FixtureDtype::coded(dtype.code), Some(*dtype));
    }
}
