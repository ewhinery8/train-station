//! R03.03h01: the gradient lifecycle facade.
//!
//! `backward` and `backward_with` (seed shape and dtype, retained graph, failure state),
//! `grad`, `zero_grad` and `gradients` (absent versus zero, accumulation, detached
//! snapshots), `retain_grad`, `requires_grad` and `detach` (nonleaf retention, recording
//! mode, aliasing) and `eval`, `executable` and `gradient_work` (demand, retained state).
//! `graph` adds repeated edges, long chains and save retirement through the public API.
//! `failure` adds late failure, unwind and runtime-drop retirement through the public API.
mod backward;
mod common;
mod demand;
mod failure;
mod graph;
mod mode;
mod retention;
mod state;
mod typed;
mod zero;
