//! A batched, map-style find-and-deliver world and the pieces every reinforcement-learning
//! tutorial program shares. Example code, not a library API: [`config`] defines the worlds,
//! [`world`] generates one, [`mod@env`] steps a batch of lanes in Tensor operations, [`render`]
//! prints a map, [`options`] parses the command line and [`evaluation`] measures a policy.
pub mod config;
pub mod critic;
pub mod env;
pub mod evaluation;
mod geometry;
pub mod heads;
pub mod network;
pub mod optimum;
pub mod options;
pub mod proof;
pub mod render;
pub mod replay;
pub mod rollout;
mod route;
pub mod soft;
pub mod world;

pub use config::{
    ActionMode, Config, EVALUATION_SEED, Grid, Motion, ObservationLayout, Preset, RewardMode,
    WORLD_SEED,
};
pub use env::{Environment, StepResult};
pub use evaluation::{
    Comparison, EpisodeLog, EpisodeSummary, Episodes, Evaluation, Target, evaluate,
    evaluate_against, random_actions, run_held_out,
};
pub use world::World;
