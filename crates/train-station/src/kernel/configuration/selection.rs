//! How a recorded dispatch decision was reached.

/// The basis of one recorded kernel choice (see
/// [`SelectedPath::selection`](crate::kernel::SelectedPath::selection)).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum SelectionKind {
    /// The analytical ranking chose the schedule. No measurement was consulted.
    #[default]
    Analytical,
    /// A measured tuning record chose the schedule.
    Measured,
    /// A measured record whose performance confidence expired: the analytical choice
    /// runs until a retune finishes.
    Stale,
    /// Tuning is disabled on this runtime, so only the analytical ranking applies.
    Disabled,
    /// A tuning session found no improvement beyond its noise: the analytical choice
    /// stays.
    Inconclusive,
}

impl SelectionKind {
    /// Stable diagnostic name of the basis for this dispatch decision.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Analytical => "analytical",
            Self::Measured => "measured",
            Self::Stale => "stale",
            Self::Disabled => "disabled",
            Self::Inconclusive => "inconclusive",
        }
    }
}
