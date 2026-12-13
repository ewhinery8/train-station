//! Aggregation of ledger rows into op x dtype x device x mode cells.

use std::collections::BTreeMap;

use crate::correctness::{LedgerRow, ObligationKind};
use crate::support_ledger::facts::CatalogFacts;
use crate::support_ledger::spec::{
    CUDA_OPERATIONS, FAMILY_ALIASES, INTERNAL_OPERATIONS, NO_VJP_CELLS, OUTPUT_DOMAINS,
};

/// Forward, first-order VJP, or second-order (functional) derivative.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum Mode {
    Forward,
    Vjp,
    HigherOrder,
}

impl Mode {
    /// The stable name of the mode.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Forward => "forward",
            Self::Vjp => "vjp",
            Self::HigherOrder => "higher_order",
        }
    }

    const fn from_order(order: u32) -> Self {
        match order {
            0 => Self::Forward,
            1 => Self::Vjp,
            _ => Self::HigherOrder,
        }
    }
}

/// Status of one cell. A cell with no entry at all is `Unsupported`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Status {
    Supported,
    WorkspaceDivergence,
    ReferenceGap,
    FutureGap,
    HardwareDeferred,
    /// The registry declares the dtype and the ledger has no row for it.
    DeclaredUnvalidated,
    Unsupported,
}

impl Status {
    /// Every status, in declaration order.
    pub const ALL: [Self; 7] = [
        Self::Supported,
        Self::WorkspaceDivergence,
        Self::ReferenceGap,
        Self::FutureGap,
        Self::HardwareDeferred,
        Self::DeclaredUnvalidated,
        Self::Unsupported,
    ];

    /// The stable name of the status.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Supported => "supported",
            Self::WorkspaceDivergence => "workspace-divergence",
            Self::ReferenceGap => "reference-gap",
            Self::FutureGap => "future-gap",
            Self::HardwareDeferred => "hardware-deferred",
            Self::DeclaredUnvalidated => "declared-unvalidated",
            Self::Unsupported => "unsupported",
        }
    }

    /// One-letter code of the summary matrix.
    #[inline]
    pub const fn letter(self) -> char {
        match self {
            Self::Supported => 'S',
            Self::WorkspaceDivergence => 'W',
            Self::ReferenceGap => 'R',
            Self::FutureGap => 'G',
            Self::HardwareDeferred => 'H',
            Self::DeclaredUnvalidated => 'D',
            Self::Unsupported => '-',
        }
    }

    /// The status called `name`, if any.
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|status| status.as_str() == name)
    }
}

/// Ledger rows behind one cell, by obligation kind.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Counts {
    pub supported: u32,
    pub workspace_divergence: u32,
    pub reference_gap: u32,
    pub future_gap: u32,
}

impl Counts {
    fn add(&mut self, kind: ObligationKind) {
        match kind {
            ObligationKind::SupportedDomain => self.supported += 1,
            ObligationKind::WorkspaceDivergence => self.workspace_divergence += 1,
            ObligationKind::ReferenceGap => self.reference_gap += 1,
            ObligationKind::FutureGap => self.future_gap += 1,
        }
    }

    /// Strongest evidence wins; mixed cells keep their counts.
    pub fn status(self, deferred: bool) -> Status {
        if deferred {
            Status::HardwareDeferred
        } else if self.supported > 0 {
            Status::Supported
        } else if self.workspace_divergence > 0 {
            Status::WorkspaceDivergence
        } else if self.future_gap > 0 {
            Status::FutureGap
        } else if self.reference_gap > 0 {
            Status::ReferenceGap
        } else {
            Status::DeclaredUnvalidated
        }
    }

    /// The ledger counts as named pairs, in a fixed order.
    pub fn pairs(self) -> [(&'static str, u32); 4] {
        [
            ("supported", self.supported),
            ("workspace_divergence", self.workspace_divergence),
            ("reference_gap", self.reference_gap),
            ("future_gap", self.future_gap),
        ]
    }
}

/// Cell address: dtype name, device name, mode.
pub type CellKey = (String, &'static str, Mode);

/// What an entry is.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EntryKind {
    /// Registered operation with ledger rows.
    Operation,
    /// Registered support operation covered by another operation's rows.
    Internal { covered_by: String },
    /// Ledger rows with no registered operation (views, composites, gaps).
    LedgerOnly,
    /// Registered operation that nothing classifies. Never counted as supported.
    Unclassified,
}

impl EntryKind {
    /// The stable name of the kind.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Operation => "operation",
            Self::Internal { .. } => "internal",
            Self::LedgerOnly => "ledger_only",
            Self::Unclassified => "unclassified",
        }
    }
}

/// One operation or ledger-only family with its cells.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Entry {
    pub name: String,
    pub kind: EntryKind,
    pub families: Vec<String>,
    pub cells: BTreeMap<CellKey, Counts>,
    deferred: Vec<CellKey>,
}

impl Entry {
    fn new(name: &str, kind: EntryKind) -> Self {
        Self {
            name: name.to_string(),
            kind,
            families: Vec::new(),
            cells: BTreeMap::new(),
            deferred: Vec::new(),
        }
    }

    /// The status of the cell `key`; a missing cell is unsupported.
    pub fn status(&self, key: &CellKey) -> Status {
        self.cells.get(key).map_or(Status::Unsupported, |counts| {
            counts.status(self.deferred.contains(key))
        })
    }

    /// Status of the CPU cell for `dtype` and `mode`.
    pub fn cpu(&self, dtype: &str, mode: Mode) -> Status {
        self.status(&(dtype.to_string(), "cpu", mode))
    }
}

/// All entries by name, ordered.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Grid {
    pub entries: BTreeMap<String, Entry>,
}

const FLOAT_DTYPES: &[&str] = &["f32", "f64", "f16", "bf16", "c64", "c128"];

/// Registered operation that a ledger family describes.
fn resolve(family: &str, facts: &CatalogFacts) -> Option<String> {
    if let Some((_, operation)) = FAMILY_ALIASES.iter().find(|(name, _)| *name == family)
        && facts.operation(operation).is_some()
    {
        return Some((*operation).to_string());
    }
    if facts.operation(family).is_some() {
        return Some(family.to_string());
    }
    ["_int", "_host", "_f64", "_f16", "_bf16"]
        .iter()
        .filter_map(|suffix| family.strip_suffix(suffix))
        .find(|stripped| facts.operation(stripped).is_some())
        .map(str::to_string)
}

fn device_of(row: &LedgerRow) -> &'static str {
    if row.path().contains("cuda") || row.scenario() == "cuda" {
        "cuda"
    } else {
        "cpu"
    }
}

impl Grid {
    /// Aggregates `rows` and cross-checks them against the catalog `facts`.
    pub fn build(rows: &[LedgerRow], facts: &CatalogFacts) -> Self {
        let mut entries: BTreeMap<String, Entry> = BTreeMap::new();
        for row in rows {
            let (name, kind) = match resolve(row.family(), facts) {
                Some(name) => (name, EntryKind::Operation),
                None => (row.family().to_string(), EntryKind::LedgerOnly),
            };

            let entry = entries
                .entry(name.clone())
                .or_insert_with(|| Entry::new(&name, kind));

            if !entry.families.iter().any(|family| family == row.family()) {
                entry.families.push(row.family().to_string());
            }

            let key = (
                row.dtype().to_string(),
                device_of(row),
                Mode::from_order(row.derivative_order()),
            );
            entry.cells.entry(key).or_default().add(row.kind());
        }

        for entry in entries.values_mut() {
            entry.families.sort();
        }

        classify_unrowed(&mut entries, facts);
        declare_registry(&mut entries, facts);
        defer_cuda(&mut entries);

        Self { entries }
    }

    /// Names of operations that nothing classifies.
    pub fn unclassified(&self) -> Vec<&str> {
        self.entries
            .values()
            .filter(|entry| entry.kind == EntryKind::Unclassified)
            .map(|entry| entry.name.as_str())
            .collect()
    }
}

/// Registered operations with no ledger family are internal when listed and covered, else
/// unclassified.
fn classify_unrowed(entries: &mut BTreeMap<String, Entry>, facts: &CatalogFacts) {
    for operation in facts.operations() {
        if entries.contains_key(&operation.name) {
            continue;
        }

        let covered = INTERNAL_OPERATIONS
            .iter()
            .find(|(name, _)| *name == operation.name)
            .map(|(_, cover)| *cover)
            .filter(|cover| {
                entries
                    .get(*cover)
                    .is_some_and(|entry| entry.kind == EntryKind::Operation)
            });

        let kind = match covered {
            Some(cover) => EntryKind::Internal {
                covered_by: cover.to_string(),
            },
            None => EntryKind::Unclassified,
        };

        entries.insert(operation.name.clone(), Entry::new(&operation.name, kind));
    }
}

/// Registry-declared CPU dtypes without a ledger cell become `declared-unvalidated`.
fn declare_registry(entries: &mut BTreeMap<String, Entry>, facts: &CatalogFacts) {
    for operation in facts.operations() {
        let Some(entry) = entries.get_mut(&operation.name) else {
            continue;
        };

        if entry.kind != EntryKind::Operation {
            continue;
        }

        let on_cpu = operation
            .devices
            .as_ref()
            .is_none_or(|devices| devices.iter().any(|device| device == "cpu"));

        if !on_cpu {
            continue;
        }

        let declared: Vec<&str> = match &operation.dtypes {
            Some(dtypes) => dtypes.iter().map(String::as_str).collect(),
            None => facts.dtypes().iter().map(String::as_str).collect(),
        };

        // An `Any` input domain on a constructor is not an output claim.
        let outputs = OUTPUT_DOMAINS
            .iter()
            .find(|(name, _)| *name == operation.name)
            .map(|(_, dtypes)| *dtypes);

        let declared = declared
            .into_iter()
            .filter(|dtype| outputs.is_none_or(|outputs| outputs.contains(dtype)));

        for dtype in declared {
            entry
                .cells
                .entry((dtype.to_string(), "cpu", Mode::Forward))
                .or_default();

            // A detached rule declares no derivative: it has no VJP cell to validate.
            let refused = NO_VJP_CELLS
                .iter()
                .any(|(name, dtypes)| *name == operation.name && dtypes.contains(&dtype));

            if operation.derivative_edges && FLOAT_DTYPES.contains(&dtype) && !refused {
                entry
                    .cells
                    .entry((dtype.to_string(), "cpu", Mode::Vjp))
                    .or_default();
            }
        }
    }
}

/// The optional CUDA provider's F32 add, mul and matmul cells: evidence is hardware-deferred.
fn defer_cuda(entries: &mut BTreeMap<String, Entry>) {
    for name in CUDA_OPERATIONS {
        let Some(entry) = entries.get_mut(*name) else {
            continue;
        };

        for mode in [Mode::Forward, Mode::Vjp] {
            let key = ("f32".to_string(), "cuda", mode);
            entry.cells.entry(key.clone()).or_default();
            entry.deferred.push(key);
        }
    }
}
