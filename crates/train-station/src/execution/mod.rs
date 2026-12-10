//! Owner-local immutable values, deferred invocations, and iterative realize/drop.

mod candidate;
mod deferred;
mod device;
mod device_copy;
mod dispatch;
mod forward;
mod gather;
mod generated;
mod generated_device;
mod initialize;
mod lifecycle;
mod ownership;
mod physical;
mod planned;
mod prepared;
mod publish;
mod reference;
mod replay;
mod replay_tiled;
mod run;
mod selection_memo;
mod shell;
mod structured;
mod tiled;
mod trial_subject;
mod value;
mod views;

pub(crate) use candidate::Fault;
pub(crate) use deferred::{bind_executable, bind_executable_with};
pub(crate) use gather::{GATHER_MAX, MAX_EXTERNAL};
pub(crate) use generated_device::admit_device_schedule;
pub(crate) use lifecycle::realize_invocation;
pub(crate) use physical::binding::residency as physical_residency;
pub(crate) use prepared::prepare_executable;
pub(crate) use reference::{Compare, Reference, Referent, Retained, TrialRun, tensor_spans};
pub(crate) use selection_memo::SelectionMemo;
pub(crate) use shell::retire_value;
#[cfg(feature = "validation")]
pub(crate) use shell::without as without_shell_reuse;
pub(crate) use trial_subject::TrialSubject;
pub(crate) use value::{DeferredOutput, ReadyValue, Value};

#[cfg(test)]
mod tests;
