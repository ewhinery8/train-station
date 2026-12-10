//! Immutable ready values exchanged between owner threads.

mod foreign_road;

pub use foreign_road::Transfer;

#[cfg(test)]
mod tests;
