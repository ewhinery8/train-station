#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
))]
//! Ownership of the executable mapping, byte accounting, the host permission policy and the
//! emitted-code inspection recipe.
mod native_support;
use std::sync::Arc;

use train_station::{
    CompileLimits, CompileOptions, DeclineReason, NativeProbe, NativeTier, Producer,
};

use native_support::*;

/// The permission string of the mapping that starts at `address`, from the process map.
#[cfg(target_os = "linux")]
fn permissions(address: usize) -> Option<String> {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
    maps.lines().find_map(|line| {
        let (range, rest) = line.split_once(' ')?;
        let (start, _) = range.split_once('-')?;
        (usize::from_str_radix(start, 16).ok()? == address)
            .then(|| rest.split(' ').next().unwrap().to_owned())
    })
}

#[test]
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
))]
fn the_mapping_is_executable_never_writable_and_unmapped_with_its_owner() {
    let probe = NativeProbe::new();
    let provider = rank_two().with_probe(Arc::clone(&probe));
    let runtime = runtime(&provider, host());
    let address = std::cell::Cell::new(0usize);
    let page = 4096usize;
    runtime.enter(|| {
        let compiled = provider.compile(&runtime).unwrap();
        assert_eq!(probe.mapped(), 1);
        address.set(probe.last_address());
        assert_eq!(
            permissions(address.get()).as_deref(),
            Some("r-xp"),
            "R+X, no W+X"
        );

        let variants = compiled.report().unwrap().variants();
        assert!(
            variants[0].bytes() >= page,
            "charged at least the mapped page"
        );

        let [x, y, z] = operands(&[40, 40]);
        assert_eq!(
            bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
            eager(&x, &y, &z)
        );

        let image = probe
            .code(if host().avx2() {
                NativeTier::Avx2
            } else {
                NativeTier::Sse2
            })
            .unwrap();
        assert!(
            image.len() < page,
            "bounded emission: {} bytes",
            image.len()
        );

        drop(compiled);
    });

    drop(runtime);
    assert_eq!(probe.live(), 0, "every mapping was released");
    assert_eq!(probe.released(), probe.mapped());
    assert_eq!(
        permissions(address.get()),
        None,
        "the pages are gone from the process map"
    );
}

#[test]
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
))]
fn a_variant_over_the_byte_budget_is_dropped_and_its_mapping_released_at_once() {
    let probe = NativeProbe::new();
    let provider = rank_two().with_probe(Arc::clone(&probe));
    let runtime = runtime(&provider, host());
    runtime.enter(|| {
        let limits = CompileLimits {
            bytes: 6 * 1024,
            ..CompileLimits::DEFAULT
        };

        let compiled = runtime
            .compile(
                &provider.definition(&runtime).unwrap(),
                CompileOptions::new().limits(limits),
            )
            .unwrap();
        let report = compiled.report().unwrap();

        assert!(
            report
                .variants()
                .iter()
                .all(|variant| !matches!(variant.producer(), Producer::Generator(_)))
        );
        assert!(
            report
                .declined()
                .iter()
                .any(|record| matches!(record.reason(), DeclineReason::Bytes))
        );
        assert!(probe.mapped() >= 1);
        assert_eq!(
            probe.live(),
            0,
            "the rejected candidate unmapped when it was dropped"
        );

        let [x, y, z] = operands(&[40, 40]);
        assert_eq!(
            bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
            eager(&x, &y, &z)
        );
        assert_eq!(probe.runs(), 0);
    });
}

/// Writes each tier's emitted image as `<directory>/<tier>.bin` for disassembly with
/// `objdump -D -b binary -m i386:x86-64`. Run with `TS59_DUMP_DIR` set; otherwise a no-op.
#[test]
#[ignore = "inspection recipe: needs TS59_DUMP_DIR and objdump"]
fn dump_emitted_code_for_disassembly() {
    let Ok(directory) = std::env::var("TS59_DUMP_DIR") else {
        return;
    };

    for (features, tier) in tiers() {
        let probe = NativeProbe::new();
        let provider = rank_two().with_probe(Arc::clone(&probe));
        let runtime = runtime(&provider, features);
        runtime.enter(|| {
            let _ = provider.compile(&runtime).unwrap();
        });

        std::fs::write(
            format!("{directory}/{tier}.bin"),
            probe.code(tier).expect("the tier was emitted"),
        )
        .unwrap();
    }
}

/// The host's own executable-memory policy. A host that forbids turning a writable anonymous
/// mapping executable (for example a process under `PR_SET_MDWE`, SELinux `execmem` denial)
/// makes the generator decline; the whole definition then runs. With `TS59_EXPECT_DENIED` set
/// the denial is required, which a hardened-host run uses to prove the real permission
/// failure path; without it the test accepts either outcome and checks consistency.
#[test]
fn the_host_permission_policy_is_honored_and_the_fallback_is_complete() {
    let probe = NativeProbe::new();
    let provider = rank_two().with_probe(Arc::clone(&probe));
    let runtime = runtime(&provider, host());
    runtime.enter(|| {
        let compiled = provider.compile(&runtime).unwrap();
        let denied = compiled.report().unwrap().declined().iter().any(|record| {
            matches!(
                record.reason(),
                DeclineReason::Generator {
                    reason: "the host does not permit executable memory",
                    ..
                }
            )
        });

        let [x, y, z] = operands(&[40, 40]);
        assert_eq!(
            bits(&compiled.apply(&[&x, &y, &z]).unwrap()[0]),
            eager(&x, &y, &z)
        );

        assert_eq!(
            probe.runs() == 0,
            denied,
            "emitted code ran exactly when the host allowed it"
        );
        assert_eq!(probe.live(), if denied { 0 } else { 1 });

        if std::env::var_os("TS59_EXPECT_DENIED").is_some() {
            assert!(
                denied,
                "the hardened host was expected to deny executable memory"
            );
            assert_eq!(
                probe.mapped(),
                1,
                "the writable mapping existed and was unmapped"
            );
        }
    });
}
