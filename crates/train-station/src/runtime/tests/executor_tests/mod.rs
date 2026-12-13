//! Executor lib tests and their shared child-process helpers.

mod admission;
mod handoff;
mod lifecycle;
mod pins;
mod policy;
mod scope;
#[cfg(feature = "parallel")]
mod scope_team;
pub(in crate::runtime) mod support;
mod teams;
