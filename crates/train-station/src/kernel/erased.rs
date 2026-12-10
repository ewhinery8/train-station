//! The object-safe adapter that erases a `Kernel`'s attribute type.

use std::any::Any;

use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelOutcome, KernelSignature,
    TileCall, TileFailure,
};

pub(super) trait ErasedKernel: Send + Sync {
    fn supports_pair(&self, left: &dyn Any, right: &dyn Any) -> bool;
    fn run_pair(&self, attributes: (&dyn Any, &dyn Any), call: TileCall<'_>);
    fn supports_tile(&self, attributes: &dyn Any, signature: KernelSignature<'_>) -> bool;
    fn run_tile(&self, attributes: &dyn Any, call: TileCall<'_>) -> Result<(), TileFailure>;
    fn supports(&self, attributes: &dyn Any, signature: KernelSignature<'_>) -> bool;
    fn configurations(
        &self,
        attributes: &dyn Any,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet;
    fn run(&self, attributes: &dyn Any, call: KernelCall<'_>)
    -> Result<KernelOutcome, TensorError>;
}

impl<K: Kernel> ErasedKernel for K {
    fn supports_pair(&self, left: &dyn Any, right: &dyn Any) -> bool {
        K::TILE.and_then(|tile| tile.pair).is_some_and(|pair| {
            match (
                left.downcast_ref::<K::Attributes>(),
                right.downcast_ref::<K::Attributes>(),
            ) {
                (Some(left), Some(right)) => (pair.supports)(left, right),
                _ => false,
            }
        })
    }

    fn run_pair(&self, (left, right): (&dyn Any, &dyn Any), call: TileCall<'_>) {
        let left = left
            .downcast_ref::<K::Attributes>()
            .expect("checked pair attributes");
        let right = right
            .downcast_ref::<K::Attributes>()
            .expect("checked pair attributes");

        (K::TILE
            .and_then(|tile| tile.pair)
            .expect("checked exact pair")
            .run)(left, right, call);
    }

    fn supports_tile(&self, attributes: &dyn Any, signature: KernelSignature<'_>) -> bool {
        K::TILE.is_some_and(|tile| {
            attributes
                .downcast_ref::<K::Attributes>()
                .is_some_and(|attributes| (tile.supports)(attributes, signature))
        })
    }

    fn run_tile(&self, attributes: &dyn Any, call: TileCall<'_>) -> Result<(), TileFailure> {
        let attributes = attributes
            .downcast_ref::<K::Attributes>()
            .expect("validated tile attributes");
        (K::TILE.expect("validated tile implementation").run)(attributes, call)
    }

    fn supports(&self, attributes: &dyn Any, signature: KernelSignature<'_>) -> bool {
        attributes
            .downcast_ref::<K::Attributes>()
            .is_some_and(|attributes| Kernel::supports(self, attributes, signature))
    }

    fn configurations(
        &self,
        attributes: &dyn Any,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        attributes
            .downcast_ref::<K::Attributes>()
            .map(|attributes| Kernel::configurations(self, attributes, query))
            .unwrap_or(ConfigurationSet::EMPTY)
    }

    fn run(
        &self,
        attributes: &dyn Any,
        call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let attributes = attributes
            .downcast_ref::<K::Attributes>()
            .ok_or_else(|| TensorError::catalog("kernel attributes do not match operation"))?;
        Kernel::run(self, attributes, call)
    }
}
