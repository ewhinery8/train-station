use super::{parse_doctor, parse_preflight, parse_validate};
use crate::ValidationErrorKind;

#[test]
fn doctor_argv_requires_candidate_and_output() {
    let error = parse_doctor(["--candidate", "/bin/true"]).unwrap_err();
    assert_eq!(error.kind(), ValidationErrorKind::Parse);

    let request =
        parse_doctor(["--candidate", "/bin/true", "--output", "/tmp/doctor-out"]).unwrap();
    assert_eq!(request.candidate().as_os_str(), "/bin/true");
}

#[test]
fn validate_argv_accepts_all_dispatch_paths() {
    let request = parse_validate([
        "--operation",
        "seed",
        "--profile",
        "release-cpu",
        "--output",
        "/tmp/out",
        "--all-dispatch-paths",
    ])
    .unwrap();
    assert!(request.all_dispatch_paths);
}

#[test]
fn preflight_argv_requires_distinct_role_inputs_and_explicit_selection() {
    let arguments = [
        "--candidate",
        "/candidate",
        "--reference",
        "/reference",
        "--python",
        "/python",
        "--wheel",
        "/torch.whl",
        "--output",
        "/scratch/preflight",
    ];

    let request = parse_preflight(arguments).unwrap();
    assert_eq!(request.matrices.len(), 1);
    assert_eq!(request.scopes.len(), 6);
    assert!(parse_preflight(&arguments[..6]).is_err());
    assert!(parse_preflight(arguments.into_iter().chain(["--candidate", "/substituted"])).is_err());
    assert!(parse_preflight(arguments.into_iter().chain(["--cases", " , "])).is_err());
}
