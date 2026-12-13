//! Request, handshake, and outcome payloads on top of V1 frames.

mod codec;
mod elapsed;
pub(crate) mod proof;
mod publication;
mod ticket;
pub use proof::CompletedFacts;
pub use publication::{PublicationRole, PublicationSlot};

pub use ticket::{TimedFacts, TimingMutant, TimingPattern, TimingScope, TimingTicket};

use train_station::ErrorKind;

use super::WorkerRole;
use crate::ValidationErrorKind;

/// Advertised role and negotiated frame ceiling.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Handshake {
    role: WorkerRole,
    max_frame: usize,
}

impl Handshake {
    #[inline]
    pub const fn new(role: WorkerRole, max_frame: usize) -> Self {
        Self { role, max_frame }
    }

    #[inline]
    pub const fn role(self) -> WorkerRole {
        self.role
    }

    #[inline]
    pub const fn max_frame(self) -> usize {
        self.max_frame
    }
}

/// Immutable case identity plus fixture bytes for one worker request.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct CaseRequest {
    case_id: String,
    operation_name: String,
    semantic_version: String,
    attributes: Vec<u8>,
    fixture: Vec<u8>,
    run_kind: RunKind,
    force_path: Option<ForcePath>,
    seed: Option<EncodedTensor>,
    timing: Option<TimingTicket>,
}

/// Forced kernel identity, optionally pinning a complete schedule.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ForcePath {
    name: String,
    version: String,
    configuration: Option<String>,
    workers: Option<u32>,
}

impl ForcePath {
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            configuration: None,
            workers: None,
        }
    }

    pub fn with_schedule(mut self, configuration: impl Into<String>, workers: u32) -> Self {
        self.configuration = Some(configuration.into());
        self.workers = Some(workers.max(1));
        self
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn version(&self) -> &str {
        &self.version
    }

    #[inline]
    pub fn configuration(&self) -> Option<&str> {
        self.configuration.as_deref()
    }

    #[inline]
    pub const fn workers(&self) -> Option<u32> {
        self.workers
    }
}

/// Worker execution mode for one case.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum RunKind {
    Forward = 0,
    Vjp = 1,
    /// Executes the lifecycle ticket without reading a clock.
    DispatchProof = 3,
}

impl RunKind {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Forward),
            1 => Some(Self::Vjp),
            3 => Some(Self::DispatchProof),
            _ => None,
        }
    }
}

impl CaseRequest {
    pub fn new(
        case_id: impl Into<String>,
        operation: (&str, &str),
        body: (Vec<u8>, Vec<u8>),
    ) -> Self {
        Self {
            case_id: case_id.into(),
            operation_name: operation.0.to_string(),
            semantic_version: operation.1.to_string(),
            attributes: body.0,
            fixture: body.1,
            run_kind: RunKind::Forward,
            force_path: None,
            seed: None,
            timing: None,
        }
    }

    pub fn with_timing(mut self, ticket: TimingTicket) -> Self {
        self.timing = Some(ticket);
        self
    }

    pub fn with_run_kind(mut self, run_kind: RunKind) -> Self {
        self.run_kind = run_kind;
        self
    }

    pub fn with_force_path(mut self, name: impl Into<String>, version: impl Into<String>) -> Self {
        self.force_path = Some(ForcePath::new(name, version));
        self
    }

    pub fn with_force_schedule(
        mut self,
        kernel: (impl Into<String>, impl Into<String>),
        schedule: (impl Into<String>, u32),
    ) -> Self {
        self.force_path =
            Some(ForcePath::new(kernel.0, kernel.1).with_schedule(schedule.0, schedule.1));
        self
    }

    pub fn with_seed(mut self, seed: EncodedTensor) -> Self {
        self.seed = Some(seed);
        self
    }

    #[inline]
    pub fn case_id(&self) -> &str {
        &self.case_id
    }

    #[inline]
    pub fn operation_name(&self) -> &str {
        &self.operation_name
    }

    #[inline]
    pub fn semantic_version(&self) -> &str {
        &self.semantic_version
    }

    #[inline]
    pub fn attributes(&self) -> &[u8] {
        &self.attributes
    }

    #[inline]
    pub fn fixture(&self) -> &[u8] {
        &self.fixture
    }

    #[inline]
    pub const fn run_kind(&self) -> RunKind {
        self.run_kind
    }

    #[inline]
    pub fn force_path(&self) -> Option<&ForcePath> {
        self.force_path.as_ref()
    }

    #[inline]
    pub const fn seed(&self) -> Option<&EncodedTensor> {
        self.seed.as_ref()
    }

    #[inline]
    pub const fn timing(&self) -> Option<TimingTicket> {
        self.timing
    }
}

/// Observed worker outputs or a delivered invocation failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WorkerOutcome {
    /// Captured publications in the lifecycle's declared ordinal order, after completed work.
    Completed {
        facts: CompletedFacts,
        publications: Vec<EncodedTensor>,
        paths: Vec<PathId>,
    },
    Outputs(Vec<EncodedTensor>),
    Checked {
        outputs: Vec<EncodedTensor>,
        grads: Vec<GradSlot>,
        paths: Vec<PathId>,
    },
    Failure {
        kind: ValidationErrorKind,
        message: String,
        operation_kind: Option<ErrorKind>,
        mutation_atomic: bool,
    },
    /// Fenced kernel elapsed. Correctness replies do not use this variant.
    ///
    /// `owner_walls` is non-empty when the ticket requested concurrent owners;
    /// each entry is that owner's wall time for its one timed block. `paths`
    /// are the selected paths of one untimed capture iteration after the block.
    Timed {
        facts: TimedFacts,
        owner_walls: Vec<u64>,
        paths: Vec<PathId>,
    },
}

/// Present gradient tensor, or an unused/absent gradient.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum GradSlot {
    Unused,
    Defined(EncodedTensor),
}

/// Observed kernel path identity, including configuration and worker count.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct PathId {
    name: String,
    version: String,
    configuration: String,
    workers: u32,
}

impl PathId {
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            configuration: "opaque-serial".to_string(),
            workers: 1,
        }
    }

    pub fn with_schedule(
        kernel: (impl Into<String>, impl Into<String>),
        schedule: (impl Into<String>, u32),
    ) -> Self {
        Self {
            name: kernel.0.into(),
            version: kernel.1.into(),
            configuration: schedule.0.into(),
            workers: if schedule.1 == 0 { 1 } else { schedule.1 },
        }
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[inline]
    pub fn version(&self) -> &str {
        &self.version
    }

    #[inline]
    pub fn configuration(&self) -> &str {
        &self.configuration
    }

    #[inline]
    pub const fn workers(&self) -> u32 {
        self.workers
    }

    /// Closed identifier including configuration and worker count.
    pub fn identifier(&self) -> String {
        format!(
            "{}@{}+{}@{}",
            self.name, self.version, self.configuration, self.workers
        )
    }
}

/// Contiguous logical bytes for one output ordinal.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct EncodedTensor {
    shape: Vec<u64>,
    bytes: Vec<u8>,
}

impl EncodedTensor {
    pub fn new(shape: Vec<u64>, bytes: Vec<u8>) -> Self {
        Self { shape, bytes }
    }

    #[inline]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}
