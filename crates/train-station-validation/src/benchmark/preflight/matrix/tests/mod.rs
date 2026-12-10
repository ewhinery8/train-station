use super::{HEADER, parse, validate_references};
use std::collections::BTreeSet;
use std::path::Path;

fn row(id: &str, selector: &str) -> String {
    format!(
        "{id}\t{selector}\tcase-\tf32\tseed\tcpu->cpu\tlifecycle\tincumbent\tnative\tpython\tdisposition\tcontrols\tadoption\tsource\n"
    )
}

#[test]
fn frozen_intake_rejects_duplicates_missing_fields_and_cyclic_aliases() {
    let path = Path::new("matrix.tsv");
    let mut ids = BTreeSet::new();
    let good = format!(
        "{HEADER}\n{}{}",
        row("root", "reserved:root"),
        row("alias", "definition:root")
    );

    let definitions = parse(&good, path, &mut ids).unwrap();
    validate_references(&definitions).unwrap();

    assert!(parse(&good, path, &mut ids).is_err());
    assert!(
        parse(
            &format!("{HEADER}\nmissing\tcolumns\n"),
            path,
            &mut BTreeSet::new()
        )
        .is_err()
    );

    let cycle = format!(
        "{HEADER}\n{}{}",
        row("root", "definition:alias"),
        row("alias", "definition:root")
    );

    assert!(validate_references(&parse(&cycle, path, &mut BTreeSet::new()).unwrap()).is_err());
}
