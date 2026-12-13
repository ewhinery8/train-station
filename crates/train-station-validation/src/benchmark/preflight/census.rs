use std::collections::{BTreeMap, BTreeSet};

use train_station::io::Sha256;

use super::PreflightRequest;
use super::selection::ExactCell;
use crate::ValidationError;
use crate::worker::{CaseRequest, ProtocolLimits, TimingScope, TimingTicket};

pub(super) struct Row {
    pub(super) case_id: String,
    pub(super) operation: String,
    pub(super) force: String,
    pub(super) backend: &'static str,
    pub(super) scope: String,
    pub(super) workers: u32,
    pub(super) budget_bound: bool,
    pub(super) helper_permission: &'static str,
    pub(super) ticket: String,
    pub(super) payload_sha256: String,
    pub(super) fixture_sha256: String,
    pub(super) fixture_kind: &'static str,
    pub(super) fixture_bytes: usize,
    pub(super) aliases: BTreeSet<String>,
    pub(super) admitted: bool,
    pub(super) admission_sha256: String,
    pub(super) completed: bool,
    pub(super) proof_sha256: String,
}

#[derive(Default)]
pub(super) struct Census {
    pub(super) rows: BTreeMap<(String, String, u32), Row>,
    pub(super) unresolved: BTreeMap<String, String>,
    pub(super) alias_entries: usize,
    pub(super) duplicate_rows: usize,
    pub(super) dispositions: BTreeMap<String, String>,
    catalog_dispositions: BTreeMap<(String, String, u32), String>,
    execution: Option<super::execute::Execution>,
    admission: Option<super::admission::Admissions>,
    subset: Option<(Vec<TimingScope>, Vec<String>)>,
    exact: Option<ExactCell>,
    picked: Option<CaseRequest>,
    catalog: bool,
    pub(super) comparison: Option<super::comparison::Collector>,
}

impl Census {
    pub(super) fn new(request: &PreflightRequest) -> Self {
        let mut census = Self {
            execution: request
                .execute
                .then(|| super::execute::Execution::new(request)),
            ..Self::default()
        };
        match super::admission::Admissions::new(request) {
            Ok(admission) => census.admission = Some(admission),
            Err(error) => {
                census
                    .unresolved
                    .insert("role-admission-setup".into(), error.to_string());
            }
        }
        census
    }

    pub(super) fn restrict_to(&mut self, request: &PreflightRequest) {
        self.subset = Some((request.scopes.clone(), request.cases.clone()));
    }

    pub(super) fn catalog() -> Self {
        Self {
            catalog: true,
            ..Self::default()
        }
    }

    pub(super) fn exact(cell: ExactCell) -> Self {
        Self {
            exact: Some(cell),
            ..Self::default()
        }
    }

    pub(super) fn take_exact(
        mut self,
        cell: &ExactCell,
    ) -> Result<(Self, CaseRequest), ValidationError> {
        let selection = format!(
            "{} scope {} workers {}",
            cell.case_id,
            cell.scope.as_str(),
            cell.workers
        );
        if !self.unresolved.is_empty() {
            return Err(super::invalid(&format!(
                "cannot resolve exact benchmark cell {selection}: {:?}",
                self.unresolved
            )));
        }
        let request = self.picked.take().ok_or_else(|| {
            super::invalid(&format!(
                "no exact benchmark cell {selection}; see bench-list and supply its fixture export if required"
            ))
        })?;
        if let Some(disposition) = self.dispositions.get(&cell.case_id) {
            return Err(super::invalid(&format!(
                "exact benchmark cell {selection} is not runnable: {disposition}"
            )));
        }
        Ok((self, request))
    }

    #[inline]
    pub(super) const fn is_catalog(&self) -> bool {
        self.catalog
    }

    #[inline]
    pub(super) const fn exact_cell(&self) -> Option<&ExactCell> {
        self.exact.as_ref()
    }

    pub(super) fn catalog_disposition(&self, key: &(String, String, u32), row: &Row) -> &str {
        self.catalog_dispositions
            .get(key)
            .or_else(|| self.dispositions.get(&row.case_id))
            .map_or_else(
                || match (row.budget_bound, row.backend) {
                    (false, _) => "untimed numerical protocol only",
                    (true, "cuda:0") => "conditional: requires real CUDA role/capability admission",
                    (true, _) => "requires strict admission",
                },
                String::as_str,
            )
    }

    #[inline]
    pub(super) const fn is_subset(&self) -> bool {
        self.subset.is_some() || self.exact.is_some()
    }

    pub(super) fn may_derive_from(&self, case_id: &str, ticket: TimingTicket) -> bool {
        self.exact
            .as_ref()
            .is_none_or(|cell| cell.may_derive_from(case_id, ticket))
    }

    pub(super) fn insert_lazy(
        &mut self,
        (metadata, origin): (CaseRequest, &str),
        materialize: impl FnOnce(CaseRequest) -> Result<CaseRequest, ValidationError>,
    ) -> Result<(), ValidationError> {
        if self.catalog {
            return self.insert(&metadata, origin);
        }
        if !self.may_derive_from(
            metadata.case_id(),
            metadata.timing().expect("timing metadata"),
        ) {
            return Ok(());
        }
        self.insert(&materialize(metadata)?, origin)
    }

    pub(super) fn insert(
        &mut self,
        request: &CaseRequest,
        origin: &str,
    ) -> Result<(), ValidationError> {
        let ticket = request.timing();
        if let Some(exact) = &self.exact {
            let Some(ticket) =
                ticket.filter(|ticket| exact.may_derive_from(request.case_id(), *ticket))
            else {
                return Ok(());
            };
            if !exact.matches(request.case_id(), ticket) {
                return super::experiment::requests::expand(self, request, origin);
            }
        }
        if let Some((scopes, prefixes)) = &self.subset {
            // Experiment arms inherit the source scope, but have their own case IDs.
            if !ticket.is_some_and(|ticket| scopes.contains(&ticket.scope())) {
                return Ok(());
            }
            if !Self::matches_prefix(request.case_id(), prefixes) {
                return super::experiment::requests::expand(self, request, origin);
            }
        }

        let scope = ticket.map_or("protocol_numerical", |ticket| ticket.scope().as_str());
        let workers = ticket.map_or(0, |ticket| ticket.workers());
        let helper_permission =
            if !self.catalog && crate::worker::stages::StageSet::is_envelope(request.fixture()) {
                let ticket = ticket.ok_or_else(|| {
                    ValidationError::setup("staged census row has no lifecycle ticket")
                })?;
                match crate::worker::stages::StageSet::decode(
                    request.fixture(),
                    ticket,
                    ProtocolLimits::scaled(512 * 1024 * 1024),
                )?
                .helper_permission()
                {
                    train_station::runtime::CpuThreading::CallerOnly => "caller-only",
                    train_station::runtime::CpuThreading::HelpersAllowed => "helpers-allowed",
                }
            } else {
                "unknown"
            };
        let key = (request.case_id().to_string(), scope.to_string(), workers);
        let limits = ProtocolLimits::scaled(512 * 1024 * 1024);
        let payload = if self.catalog {
            String::new()
        } else {
            digest(&request.encode(limits)?)
        };
        if let Some(row) = self.rows.get_mut(&key) {
            if row.payload_sha256 != payload {
                return Err(ValidationError::setup(format!(
                    "conflicting frozen payload for {} scope {scope} workers {workers}",
                    request.case_id()
                )));
            }
            self.alias_entries += usize::from(row.aliases.insert(origin.to_string()));
            self.duplicate_rows += 1;
            return super::experiment::requests::expand(self, request, origin);
        }
        let disposition = super::admission::disposition(request);
        if let Some(reason) = &disposition {
            self.dispositions
                .insert(request.case_id().into(), reason.clone());
        }
        if self.exact.is_some() {
            self.picked = Some(request.clone());
        }
        if disposition.is_none()
            && let Some(comparison) = &mut self.comparison
        {
            comparison.record(request)?;
        }
        let mut admission_sha256 = String::new();
        if disposition.is_none()
            && let Some(admission) = &mut self.admission
        {
            match admission.admit(request) {
                Ok(identity) => admission_sha256 = identity,
                Err(error) => {
                    self.unresolved.insert(
                        format!("admission:{}:{scope}:w{workers}", request.case_id()),
                        error.to_string(),
                    );
                }
            }
        }
        let mut proof_sha256 = String::new();
        if let Some(execution) = &self.execution
            && execution.selects(request)
            && disposition.is_none()
        {
            match execution.run(request) {
                Ok(identity) => proof_sha256 = identity,
                Err(error) => {
                    self.unresolved.insert(
                        format!("dispatch:{}:{scope}:w{workers}", request.case_id()),
                        error.to_string(),
                    );
                }
            }
        }
        self.rows.insert(
            key,
            Row {
                case_id: request.case_id().into(),
                operation: request.operation_name().into(),
                force: request
                    .force_path()
                    .map_or_else(String::new, |force| force.name().into()),
                backend: if crate::developer::cuda::is_device(request) {
                    "cuda:0"
                } else {
                    "cpu"
                },
                scope: scope.into(),
                workers,
                budget_bound: ticket.is_some(),
                helper_permission,
                ticket: format!("{ticket:?}"),
                payload_sha256: payload,
                fixture_sha256: if self.catalog || request.fixture().is_empty() {
                    String::new()
                } else {
                    digest(request.fixture())
                },
                fixture_kind: if request.fixture().is_empty() {
                    "generated-unbound"
                } else if crate::worker::stages::StageSet::is_envelope(request.fixture()) {
                    "immutable-tspf-stages"
                } else if request.fixture().starts_with(b"TSFX") {
                    "immutable-tsfx"
                } else {
                    "immutable-literal-payload"
                },
                fixture_bytes: request.fixture().len(),
                aliases: BTreeSet::from([origin.to_string()]),
                admitted: !admission_sha256.is_empty(),
                admission_sha256,
                completed: !proof_sha256.is_empty(),
                proof_sha256,
            },
        );
        super::experiment::requests::expand(self, request, origin)
    }

    pub(super) fn finish_admission(&mut self) {
        if let Some(admission) = self.admission.take()
            && let Err(error) = admission.finish()
        {
            self.unresolved
                .insert("role-admission-terminal".into(), error.to_string());
        }
    }

    #[inline]
    pub(super) const fn is_comparison(&self) -> bool {
        self.comparison.is_some() || self.exact.is_some() || self.catalog
    }

    pub(super) fn admit_exact(
        &mut self,
        request: &PreflightRequest,
        original: &CaseRequest,
    ) -> Result<(), ValidationError> {
        let mut admission = super::admission::Admissions::new(request)?;
        let receipt = admission.admit(original)?;
        admission.finish()?;
        let row = self
            .rows
            .values_mut()
            .next()
            .expect("resolved one exact row");
        row.admission_sha256 = receipt;
        row.admitted = true;
        Ok(())
    }

    pub(super) fn matches_prefix(case_id: &str, prefixes: &[String]) -> bool {
        prefixes.is_empty() || prefixes.iter().any(|prefix| case_id.starts_with(prefix))
    }

    pub(super) fn selected(row: &Row, scopes: &[TimingScope], prefixes: &[String]) -> bool {
        (row.scope == "protocol_numerical"
            || scopes.iter().any(|scope| scope.as_str() == row.scope))
            && Self::matches_prefix(&row.case_id, prefixes)
    }
}

pub(super) fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[cfg(test)]
mod tests;
