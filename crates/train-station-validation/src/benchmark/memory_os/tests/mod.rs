#[test]
#[cfg(all(target_os = "linux", target_pointer_width = "64", target_env = "gnu"))]
fn linux_high_water_and_residency_are_nonzero_bytes() {
    assert!(super::high_water().unwrap() >= 1024);
    assert!(super::resident().unwrap() >= 1024);
}
