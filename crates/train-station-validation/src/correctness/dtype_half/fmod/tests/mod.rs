//! The independent `fmod` expectations are internally consistent, reject their faults and
//! match the capability: the F32 promotion of an integer/Bool-half pair of one rank is unchanged,
//! and a common-half pair (formerly refused) returns the half with its seeded gradients.

pub(super) mod extents;

mod capability;
mod faults;
