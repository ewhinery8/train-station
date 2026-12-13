//! Records build facts for provenance and links the native reference shim only
//! when `libtorch-reference` is enabled.

use std::io::Write;

fn directive(text: &str) {
    writeln!(std::io::stdout().lock(), "cargo::{text}").expect("cargo reads build script output");
}

fn main() {
    directive("rerun-if-env-changed=CARGO_FEATURE_LIBTORCH_REFERENCE");
    directive("rerun-if-env-changed=TRAIN_STATION_REFERENCE_NATIVE_DIR");
    directive("rerun-if-changed=native");
    record_build_facts();

    if std::env::var_os("CARGO_FEATURE_LIBTORCH_REFERENCE").is_none() {
        return;
    }

    let native_dir = std::env::var("TRAIN_STATION_REFERENCE_NATIVE_DIR").expect(
        "TRAIN_STATION_REFERENCE_NATIVE_DIR must point at the CMake build dir when enabling libtorch-reference",
    );

    directive(&format!("rustc-link-search=native={native_dir}"));
    directive("rustc-link-lib=dylib=train_station_reference");
    directive(&format!("rustc-link-arg=-Wl,-rpath,{native_dir}"));
}

/// Cargo sets `RUSTC`, `OPT_LEVEL`, `PROFILE`, and `CARGO_ENCODED_RUSTFLAGS`
/// only for build scripts; forward them to the crate as compile-time env.
fn record_build_facts() {
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());

    let version = std::process::Command::new(&rustc)
        .arg("-V")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());

    let rustflags = std::env::var("CARGO_ENCODED_RUSTFLAGS")
        .unwrap_or_default()
        .replace('\u{1f}', " ");
    let fact = |name: &str| std::env::var(name).unwrap_or_else(|_| "unknown".to_string());

    directive(&format!("rustc-env=TS_BUILD_RUSTC_VERSION={version}"));
    directive(&format!(
        "rustc-env=TS_BUILD_OPT_LEVEL={}",
        fact("OPT_LEVEL")
    ));
    directive(&format!("rustc-env=TS_BUILD_PROFILE={}", fact("PROFILE")));
    directive(&format!("rustc-env=TS_BUILD_RUSTFLAGS={rustflags}"));
    directive("rerun-if-env-changed=RUSTFLAGS");
    directive("rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
}
