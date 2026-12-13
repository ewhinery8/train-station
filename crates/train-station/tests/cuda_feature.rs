//! The optional CUDA module has no feature-off stub or default inclusion.

#[test]
fn cuda_module_is_optional_and_not_a_default_feature() {
    let library = include_str!("../src/lib.rs");
    let manifest = include_str!("../Cargo.toml");

    assert!(library.contains(
        "#[cfg(feature = \"cuda\")]\n#[cfg_attr(docsrs, doc(cfg(feature = \"cuda\")))]\npub mod cuda;"
    ));
    assert_eq!(library.matches("pub mod cuda;").count(), 1);
    assert!(!library.contains("pub use cuda::"));

    assert!(manifest.lines().any(|line| line == "cuda = []"));
    let defaults = manifest
        .lines()
        .find(|line| line.starts_with("default = "))
        .expect("the manifest names its default features");
    assert_eq!(defaults, "default = [\"parallel\", \"io\"]");
    assert!(!defaults.contains("cuda"));
}
