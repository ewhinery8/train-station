//! Guided Tensor, GradTrack, model, loss, optimizer, training and persistence tutorials.
//!
//! This package is unpublished example code: the structs here are user-owned parameter and
//! state holders written the way an application would write them. There is no trainer, model
//! registry, module system or optimizer abstraction, and nothing is exported from the Tensor
//! core. The `layers`, `optimizers`, `losses`, `store` and `data` modules are also consumed by
//! `train-station-validation`. The guides are in `docs/` (start at `docs/README.md`), the
//! programs in `src/bin/<track>/`; the shared harness, tasks and models are in [`support`].

/// Compiles and runs the Rust code blocks of the repository README.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct ReadmeDoctests;

pub mod checkpoint;
pub mod data;
pub mod layers;
pub mod losses;
pub mod optimizers;
pub mod rl;
pub mod store;
pub mod support;

pub use support::{
    arguments, artifact, error, loop_policies, model, models, report, run, tamper, tasks, training,
};

pub use arguments::Arguments;
pub use error::{ExampleError, Mismatch, ensure};
pub use report::{Point, Report, fixed};
