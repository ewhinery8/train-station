use super::Admissions;
use crate::benchmark::preflight::PreflightRequest;

#[test]
fn admission_creates_its_parent_and_requires_a_fresh_receipt_directory() {
    let output = std::env::temp_dir().join(format!("b3-admission-parent-{}", std::process::id()));
    assert!(!output.exists());

    let request = PreflightRequest {
        execute: false,
        matrices: vec![],
        scopes: vec![],
        cases: vec![],
        output: output.clone(),
        candidate: "candidate".into(),
        reference: "native".into(),
        python: "python".into(),
        wheel: "torch.whl".into(),
        workload_fixtures: None,
    };

    let admission = Admissions::new(&request).unwrap();

    assert!(output.join("admission").is_dir());
    assert!(Admissions::new(&request).is_err());
    assert!(admission.active.is_none());

    drop(admission);
    std::fs::remove_dir_all(output).unwrap();
}
