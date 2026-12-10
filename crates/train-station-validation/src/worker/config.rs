//! Validated worker build, backend, thread, math, and protocol settings.

use crate::{ProtocolLimits, ValidationError, ValidationErrorKind};

/// Candidate or reference worker role.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum WorkerRole {
    Candidate = 1,
    Reference = 2,
}

impl WorkerRole {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::Candidate),
            2 => Some(Self::Reference),
            _ => None,
        }
    }
}

/// Execution backend selected for a worker.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u32)]
pub enum BackendKind {
    Cpu = 1,
}

impl BackendKind {}

/// Numeric math mode advertised to a worker.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u32)]
pub enum MathMode {
    Strict = 1,
}

impl MathMode {}

/// Thread, math, limit, and timeout fields for [`WorkerConfiguration::new`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct WorkerSettings {
    thread_count: u32,
    math_mode: MathMode,
    protocol_limits: ProtocolLimits,
    timeout_milliseconds: u64,
}

impl WorkerSettings {
    pub const DEFAULT: Self = Self {
        thread_count: 1,
        math_mode: MathMode::Strict,
        protocol_limits: ProtocolLimits::DEFAULT,
        timeout_milliseconds: 10_000,
    };

    pub const fn new(
        thread_count: u32,
        math_mode: MathMode,
        protocol_limits: ProtocolLimits,
    ) -> Self {
        Self {
            thread_count,
            math_mode,
            protocol_limits,
            timeout_milliseconds: Self::DEFAULT.timeout_milliseconds,
        }
    }

    #[inline]
    pub const fn with_timeout_milliseconds(mut self, timeout_milliseconds: u64) -> Self {
        self.timeout_milliseconds = timeout_milliseconds;
        self
    }

    #[inline]
    pub const fn thread_count(self) -> u32 {
        self.thread_count
    }

    #[inline]
    pub const fn math_mode(self) -> MathMode {
        self.math_mode
    }

    #[inline]
    pub const fn protocol_limits(self) -> ProtocolLimits {
        self.protocol_limits
    }

    #[inline]
    pub const fn timeout_milliseconds(self) -> u64 {
        self.timeout_milliseconds
    }
}

impl Default for WorkerSettings {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Validated build, backend, thread, math, and protocol settings for one worker.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct WorkerConfiguration {
    role: WorkerRole,
    backend: BackendKind,
    settings: WorkerSettings,
}

impl WorkerConfiguration {
    pub fn new(
        role: WorkerRole,
        backend: BackendKind,
        settings: WorkerSettings,
    ) -> Result<Self, ValidationError> {
        if settings.thread_count() == 0 {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "worker thread_count must be at least 1",
            ));
        }
        if settings.timeout_milliseconds() == 0 {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "worker timeout_milliseconds must be at least 1",
            ));
        }
        Ok(Self {
            role,
            backend,
            settings,
        })
    }

    #[inline]
    pub const fn role(self) -> WorkerRole {
        self.role
    }

    #[inline]
    pub const fn backend(self) -> BackendKind {
        self.backend
    }

    #[inline]
    pub const fn settings(self) -> WorkerSettings {
        self.settings
    }

    #[inline]
    pub const fn protocol_limits(self) -> ProtocolLimits {
        self.settings.protocol_limits()
    }

    #[inline]
    pub const fn timeout_milliseconds(self) -> u64 {
        self.settings.timeout_milliseconds()
    }
}
