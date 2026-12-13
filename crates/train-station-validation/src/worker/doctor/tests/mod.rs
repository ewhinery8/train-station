use std::path::PathBuf;

use super::{DoctorRequest, EngineStatus, LibtorchProbe, car_knocker};

#[test]
fn doctor_without_torch_records_unsupported_reference() {
    let candidate = PathBuf::from("/bin/true");
    let output = PathBuf::from("target/doctor-unsupported-test");
    let request = DoctorRequest::new(candidate, output).with_libtorch(LibtorchProbe::Absent);
    let report = car_knocker(&request).unwrap();

    assert_eq!(report.reference().status(), EngineStatus::Unsupported);
    assert!(!report.complete_oracle());
    assert!(!report.reference().native_accepted());
    assert_eq!(
        report.reference().reason(),
        Some("LibTorch prefix not found")
    );
}
