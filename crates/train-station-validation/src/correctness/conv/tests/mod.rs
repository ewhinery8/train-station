#[test]
fn convolution_population_has_no_missing_or_duplicate_required_rows() {
    let rows = super::ledger_rows();
    let unique: std::collections::HashSet<_> = rows.iter().map(|row| row.id()).collect();
    assert_eq!(unique.len(), rows.len());
    assert_eq!(rows.iter().filter(|row| row.dtype() == "f32").count(), 234);
    assert_eq!(
        rows.iter()
            .filter(|row| !matches!(row.dtype(), "c64" | "c128"))
            .count(),
        936
    );
    assert!(rows.iter().any(|row| row.dtype() == "c64"));
    assert!(rows.iter().any(|row| row.dtype() == "c128"));
}
