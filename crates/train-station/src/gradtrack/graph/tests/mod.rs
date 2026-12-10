//! Test-only equality and hashing of recorded demand-save inputs.

use std::hash::{Hash, Hasher};

use crate::gradtrack::graph::{Coupler, DemandSaveIdentity, DemandSaveView};
use crate::gradtrack::saved::SavedState;

#[cfg(test)]
impl<'a> DemandSaveView<'a> {
    #[inline]
    pub(crate) fn identity(&self) -> DemandSaveIdentity<'_> {
        DemandSaveIdentity {
            edges: self.edges,
            saves: self.saved.as_ref().map(SavedState::values).unwrap_or(&[]),
        }
    }
}

#[cfg(test)]
impl PartialEq for DemandSaveIdentity<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.edges.len() == other.edges.len()
            && self
                .edges
                .iter()
                .zip(other.edges)
                .all(|(left, right)| left.input_ordinal() == right.input_ordinal())
            && self.saves.len() == other.saves.len()
            && self.saves.iter().zip(other.saves).all(|(left, right)| {
                left.origin() == right.origin() && left.retained() == right.retained()
            })
    }
}

#[cfg(test)]
impl Eq for DemandSaveIdentity<'_> {}

#[cfg(test)]
impl Hash for DemandSaveIdentity<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.edges.len().hash(state);
        for edge in self.edges {
            edge.input_ordinal().hash(state);
        }
        self.saves.len().hash(state);
        for save in self.saves {
            save.origin().hash(state);
            save.retained().hash(state);
        }
    }
}

#[cfg(test)]
impl std::fmt::Debug for DemandSaveIdentity<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DemandSaveIdentity")
            .field(
                "ordinals",
                &self
                    .edges
                    .iter()
                    .map(Coupler::input_ordinal)
                    .collect::<Vec<_>>(),
            )
            .field(
                "saves",
                &self
                    .saves
                    .iter()
                    .map(|save| (save.origin(), save.retained()))
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}
