use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use crate::ValidationError;

const HEADER: &str = "id\tselector\tcase_filter\tlayout_dtype\tseed_gradient\tresidency\tlifecycle\tincumbent\tnative_recipe\tpython_recipe\tdisposition\tcontrols\tadoption\tsource";

pub(super) struct Definition {
    pub(super) id: String,
    pub(super) selector: String,
    pub(super) case_filter: String,
    pub(super) layout_dtype: String,
    pub(super) residency: String,
    pub(super) lifecycle: String,
    pub(super) source: String,
    pub(super) references: Vec<String>,
}

pub(super) struct Matrix {
    pub(super) definitions: Vec<Definition>,
    pub(super) files: Vec<(PathBuf, Vec<u8>)>,
}

impl Matrix {
    pub(super) fn read(paths: &[PathBuf]) -> Result<Self, ValidationError> {
        let mut definitions = Vec::new();
        let mut files = Vec::new();
        let mut ids = BTreeSet::new();
        for path in paths {
            let bytes = std::fs::read(path).map_err(super::io_error)?;
            let text = std::str::from_utf8(&bytes)
                .map_err(|_| ValidationError::parse("matrix is not UTF-8"))?;
            definitions.extend(parse(text, path, &mut ids)?);
            files.push((path.clone(), bytes));
        }

        validate_references(&definitions)?;
        Ok(Self { definitions, files })
    }
}

fn parse(
    text: &str,
    path: &Path,
    ids: &mut BTreeSet<String>,
) -> Result<Vec<Definition>, ValidationError> {
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return Err(ValidationError::parse(format!(
            "{}: frozen matrix header differs",
            path.display()
        )));
    }

    let mut definitions = Vec::new();
    for (line, value) in lines.enumerate() {
        let fields: Vec<_> = value.split('\t').collect();

        if fields.len() != 14 || fields.iter().any(|field| field.trim().is_empty()) {
            return Err(ValidationError::parse(format!(
                "{}:{}: incomplete frozen definition",
                path.display(),
                line + 2
            )));
        }

        if !ids.insert(fields[0].to_string()) {
            return Err(ValidationError::parse(format!(
                "duplicate frozen definition {}",
                fields[0]
            )));
        }

        let references = fields[1]
            .split(';')
            .filter_map(|part| {
                part.strip_prefix("definition:")
                    .or_else(|| part.strip_prefix("alias:"))
            })
            .flat_map(|part| part.split(','))
            .map(str::to_string)
            .collect();

        definitions.push(Definition {
            id: fields[0].into(),
            selector: fields[1].into(),
            case_filter: fields[2].into(),
            layout_dtype: fields[3].into(),
            residency: fields[5].into(),
            lifecycle: fields[6].into(),
            source: fields[13].into(),
            references,
        });
    }

    Ok(definitions)
}

fn validate_references(definitions: &[Definition]) -> Result<(), ValidationError> {
    let mut incoming: BTreeMap<_, _> = definitions
        .iter()
        .map(|definition| (definition.id.as_str(), 0usize))
        .collect();
    let mut consumers: BTreeMap<&str, Vec<&str>> = BTreeMap::new();

    for definition in definitions {
        for reference in &definition.references {
            if !incoming.contains_key(reference.as_str()) {
                return Err(ValidationError::parse(format!(
                    "{} references missing definition {reference}",
                    definition.id
                )));
            }

            *incoming
                .get_mut(definition.id.as_str())
                .expect("collected definition") += 1;
            consumers.entry(reference).or_default().push(&definition.id);
        }
    }

    let mut ready: VecDeque<_> = incoming
        .iter()
        .filter_map(|(&id, &count)| (count == 0).then_some(id))
        .collect();
    let mut visited = 0;

    while let Some(id) = ready.pop_front() {
        visited += 1;
        for consumer in consumers.get(id).into_iter().flatten() {
            let count = incoming.get_mut(consumer).expect("checked reference");
            *count -= 1;
            if *count == 0 {
                ready.push_back(consumer);
            }
        }
    }

    if visited != definitions.len() {
        return Err(ValidationError::parse(
            "frozen definition references form a cycle",
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests;
