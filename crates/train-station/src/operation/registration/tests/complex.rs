#[test]
fn frozen_complex_band_cannot_add_candidates_to_real_calls() {
    let runtime = crate::default_runtime().unwrap();
    let catalog = runtime.catalog();

    for name in [
        "add", "sub", "mul", "div", "square", "sum", "sum_dims", "matmul",
    ] {
        let descriptor = catalog
            .lookup_operation(crate::operation::OperationIdentity {
                name,
                version: "1.0.0",
            })
            .unwrap();
        assert!(descriptor.has_nonreal_candidates());
        assert!(
            descriptor
                .without_nonreal_candidates()
                .iter()
                .all(|&index| catalog.kernels()[index as usize].domain()
                    == crate::kernel::KernelDomain::Any)
        );
        assert!(descriptor.all_candidates().iter().any(|&index| {
            catalog.kernels()[index as usize].domain() == crate::kernel::KernelDomain::Complex
        }));
    }
}
