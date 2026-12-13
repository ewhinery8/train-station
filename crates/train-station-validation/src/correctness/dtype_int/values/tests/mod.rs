use super::boundary;

#[test]
fn boundary_vectors_hold_the_edges_the_rows_name() {
    let ints = boundary("i32");
    assert!(ints.contains(&i32::MIN.to_le_bytes().to_vec()));
    assert!(ints.contains(&i32::MAX.to_le_bytes().to_vec()));
    assert!(ints.contains(&(-129i32).to_le_bytes().to_vec()));
    assert!(ints.contains(&256i32.to_le_bytes().to_vec()));

    let floats = boundary("f32");
    assert!(floats.contains(&2147483520.0f32.to_le_bytes().to_vec()));
    assert!(floats.contains(&2147483648.0f32.to_le_bytes().to_vec()));
    assert!(floats.contains(&(-2147483648.0f32).to_le_bytes().to_vec()));
    assert!(floats.contains(&f32::NAN.to_le_bytes().to_vec()));

    let doubles = boundary("f64");
    assert!(doubles.contains(&9223372036854774784.0f64.to_le_bytes().to_vec()));
    assert!(doubles.contains(&9223372036854775808.0f64.to_le_bytes().to_vec()));
    assert!(doubles.contains(&18446744073709549568.0f64.to_le_bytes().to_vec()));

    assert_eq!(boundary("bool").len(), 2);
}
