use super::{parse_catalog, parse_compare};
use crate::benchmark::preflight::Comparator;
use crate::worker::TimingScope;

#[test]
fn compare_argv_keeps_baselines_distinct_and_check_mode_untimed() {
    let roles = [
        "--candidate",
        "/candidate",
        "--reference",
        "/native",
        "--python",
        "/python",
        "--wheel",
        "/torch.whl",
        "--output",
        "/scratch/compare",
    ];
    for (name, expected) in [
        ("native", Comparator::Native),
        ("python", Comparator::Python),
    ] {
        let request =
            parse_compare(roles.into_iter().chain(["--comparator", name, "--check"])).unwrap();
        assert_eq!(request.comparator, expected);
        assert_eq!((request.repeats, request.blocks), (5, 10));
        assert!(request.check);
        assert!(!request.quick);
        assert!(request.validated_run.is_none());
        assert!(!request.preflight.execute);
    }
    assert!(parse_compare(roles.into_iter().chain(["--comparator", "python"])).is_err());
    assert!(
        parse_compare(
            roles
                .into_iter()
                .chain(["--comparator", "libtorch-python", "--check"])
        )
        .is_err()
    );
    assert!(
        parse_compare(
            roles
                .into_iter()
                .chain(["--comparator", "python", "--check", "--check"])
        )
        .is_err()
    );
}

#[test]
fn quick_compare_requires_explicit_scopes_and_literal_prefixes() {
    let arguments = [
        "--comparator",
        "native",
        "--candidate",
        "/candidate",
        "--reference",
        "/native",
        "--python",
        "/python",
        "--wheel",
        "/torch.whl",
        "--output",
        "/scratch/compare",
        "--quick",
    ];
    for phase in [
        ["--check"].as_slice(),
        ["--validated-run", "/scratch/validated-run"].as_slice(),
    ] {
        let compare = |selection: &[&str]| {
            parse_compare(
                arguments
                    .into_iter()
                    .chain(phase.iter().copied())
                    .chain(selection.iter().copied()),
            )
        };
        for selection in [
            ["--scopes", "forward_cold"].as_slice(),
            ["--scopes", "forward_cold", "--cases", " , "].as_slice(),
            ["--scopes", "forward_cold", "--cases", "*"].as_slice(),
            ["--scopes", "forward_cold", "--cases", "add-,conv2d-*"].as_slice(),
            ["--scopes", "forward_cold", "--cases", "add-", "--quick"].as_slice(),
        ] {
            assert!(compare(selection).is_err(), "{selection:?}");
        }
        assert!(
            compare(&["--cases", "add-"])
                .err()
                .unwrap()
                .message()
                .contains("explicit --scopes")
        );
        let request = compare(&[
            "--cases",
            " add-, conv2d-",
            "--scopes",
            "forward_cold,backward_only",
        ])
        .unwrap();
        assert!(request.quick);
        assert_eq!(request.check, phase == ["--check"]);
        assert_eq!(request.preflight.cases, ["add-", "conv2d-"]);
        assert_eq!(
            request.preflight.scopes,
            [TimingScope::ForwardCold, TimingScope::BackwardOnly]
        );
    }
}

#[test]
fn exact_compare_and_catalog_require_distinct_options() {
    let roles = [
        "--candidate",
        "/candidate",
        "--reference",
        "/native",
        "--python",
        "/python",
        "--wheel",
        "/torch.whl",
        "--output",
        "/scratch/exact",
        "--comparator",
        "native",
    ];
    let selection = [
        "--case-id",
        "add-tiny",
        "--scope",
        "forward_warm",
        "--workers",
        "0",
    ];
    for phase in [
        ["--check"].as_slice(),
        ["--validated-run", "/scratch/validated"].as_slice(),
    ] {
        let args = roles.into_iter().chain(phase.iter().copied());
        let request = parse_compare(args.clone().chain(selection)).unwrap();
        let cell = request.exact.unwrap();
        assert_eq!(cell.case_id, "add-tiny");
        assert_eq!(cell.scope, TimingScope::ForwardWarm);
        assert_eq!(cell.workers, 0);
        assert!(request.preflight.cases.is_empty());
        for extra in [
            ["--quick"].as_slice(),
            ["--cases", "add"].as_slice(),
            ["--scopes", "forward_warm"].as_slice(),
            ["--workers", "1"].as_slice(),
        ] {
            assert!(
                parse_compare(args.clone().chain(selection).chain(extra.iter().copied())).is_err()
            );
        }
        assert!(parse_compare(args.clone().chain(selection[..4].iter().copied())).is_err());
        assert!(
            parse_compare(args.chain([
                "--case-id",
                "add",
                "--scope",
                "forward_warm,forward_warm",
                "--workers",
                "0"
            ]))
            .is_err()
        );
    }
    let catalog = parse_catalog([
        "--cases",
        "add, mul",
        "--scopes",
        "forward_warm",
        "--workers",
        "0",
        "--backend",
        "cpu",
    ])
    .unwrap();
    assert_eq!(catalog.prefixes, ["add", "mul"]);
    assert_eq!(catalog.scopes, [TimingScope::ForwardWarm]);
    assert_eq!(catalog.workers, Some(0));
    assert!(parse_catalog(["--comparator", "native"]).is_err());
    assert!(parse_catalog(["--candidate", "/candidate"]).is_err());
}
