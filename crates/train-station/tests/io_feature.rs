//! The persistence namespace is a default feature and disappears when the feature is disabled.

#[test]
fn persistence_module_is_gated_without_a_feature_off_stub() {
    let source = include_str!("../src/lib.rs");
    let declaration = concat!(
        "#[cfg(feature = \"io\")]\n",
        "#[cfg_attr(docsrs, doc(cfg(feature = \"io\")))]\n",
        "pub mod io;",
    );

    assert!(source.contains(declaration));
    assert_eq!(source.matches("mod io;").count(), 1);
    assert!(source.contains("#![cfg_attr(docsrs, feature(doc_cfg))]"));

    let manifest = include_str!("../Cargo.toml");
    let features = manifest
        .split_once("[features]\n")
        .unwrap()
        .1
        .split_once("\n[dependencies]")
        .unwrap()
        .0;

    assert!(features.lines().any(|line| line == "io = []"));
    // Persistence is a default feature; `default-features = false` still compiles it out.
    assert!(
        features
            .lines()
            .any(|line| line == "default = [\"parallel\", \"io\"]")
    );
}
