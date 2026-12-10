//! Explicit differentiation boundaries between independent owner threads.

#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::error::{ErrorKind, TensorError};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use crate::transfer::Transfer;

/// Immutable boundary snapshots for differentiation on an application owner thread.
///
/// Numeric kernels use that owner's existing CPU admission domain. This value
/// never schedules an arbitrary graph closure on a library numeric worker.
pub struct GradientWork {
    task: Arc<()>,
    inputs: Vec<Transfer>,
}

/// Returned boundary cotangents, identified by their task and capture position.
pub struct GradientBatch {
    task: Arc<()>,
    cotangents: Vec<Option<Transfer>>,
}

/// Single-use owner receipt retaining the original source graph and generations.
///
/// Dropping a receipt cancels the merge without waiting for a worker.
///
/// ```compile_fail
/// fn require_send<T: Send>() {}
/// require_send::<train_station::GradientMerge>();
/// ```
///
/// ```compile_fail
/// fn require_sync<T: Sync>() {}
/// require_sync::<train_station::GradientMerge>();
/// ```
///
/// ```compile_fail
/// use train_station::{GradientBatch, GradientMerge};
/// fn twice(receipt: GradientMerge, first: GradientBatch, second: GradientBatch) {
///     receipt.backward(first).unwrap();
///     receipt.backward(second).unwrap();
/// }
/// ```
pub struct GradientMerge {
    task: Arc<()>,
    sources: Vec<Tensor>,
    runtime: Runtime,
}

/// Run captured work on another owner, with independent local boundary leaves.
struct Helper {
    task: Arc<()>,
    leaves: Vec<Tensor>,
    runtime: Runtime,
}

impl Tensor {
    /// Captures immutable values and a single-use receipt for their original graph.
    ///
    /// Repeated positions create independent worker leaves. Merge sums their
    /// cotangents in capture order before traversing shared owner history once.
    /// Untracked floating inputs are permitted and have no owner gradient slot.
    ///
    /// # Errors
    ///
    /// Empty input, mixed owners, nondifferentiable dtypes, active backward, or
    /// failure to realize an input. Stale history is checked at merge time.
    pub fn gradient_work(
        tensors: &[&Tensor],
    ) -> Result<(GradientWork, GradientMerge), TensorError> {
        let first = tensors
            .first()
            .ok_or_else(|| failure("gradient work requires inputs"))?;
        let runtime = first.value().runtime();

        if runtime.air_brake_held() {
            return Err(failure("cannot capture gradient work during backward"));
        }

        for tensor in tensors {
            if !runtime.same_owner(tensor.value().runtime()) {
                return Err(failure("gradient work inputs use different owners"));
            }
            if !tensor.dtype().caps().is_differentiable() {
                return Err(TensorError::new(
                    ErrorKind::Dtype,
                    "gradient work requires differentiable inputs",
                ));
            }
        }

        let inputs = tensors
            .iter()
            .map(|tensor| Transfer::capture(tensor))
            .collect::<Result<_, _>>()?;
        let task = Arc::new(());

        Ok((
            GradientWork {
                task: Arc::clone(&task),
                inputs,
            },
            GradientMerge {
                task,
                sources: tensors.iter().map(|tensor| (*tensor).clone()).collect(),
                runtime: Runtime::clone(runtime),
            },
        ))
    }
}

impl GradientWork {
    /// Runs an independent local graph, returning completed boundary cotangents.
    ///
    /// # Errors
    ///
    /// Incompatible destination catalog, closure/backward/export failure, or an
    /// output from another owner. A panic unwinds without updating the receipt.
    /// The fresh local owner shares the current owner's catalog, pool and CPU
    /// client policy; graph, plan, tuning and packed caches do not persist across
    /// runs. Explicit side effects performed by the closure remain its caller's
    /// responsibility.
    pub fn run<F>(self, body: F) -> Result<GradientBatch, TensorError>
    where
        F: FnOnce(&[Tensor]) -> Result<Tensor, TensorError>,
    {
        let runtime = crate::default_runtime()?.fork();
        runtime.enter(|| {
            let leaves = self
                .inputs
                .iter()
                .map(|input| input.receive()?.requires_grad(true))
                .collect::<Result<Vec<_>, _>>()?;

            Helper {
                task: self.task,
                leaves,
                runtime: Runtime::clone(&runtime),
            }
            .run(body)
        })
    }
}

impl Helper {
    fn run<F>(self, body: F) -> Result<GradientBatch, TensorError>
    where
        F: FnOnce(&[Tensor]) -> Result<Tensor, TensorError>,
    {
        let output = {
            let _record = super::enable_grad();
            body(&self.leaves)?
        };

        if !self.runtime.same_owner(output.value().runtime()) {
            return Err(failure("gradient work output uses another owner"));
        }

        output.backward()?;

        let cotangents = self
            .leaves
            .iter()
            .map(|leaf| {
                let super::TrackRef::Leaf { slot, generation } =
                    leaf.track().expect("boundary leaf")
                else {
                    unreachable!("boundary leaf")
                };

                if slot.generation() != *generation {
                    return Err(failure("worker boundary generation changed"));
                }

                leaf.grad()
                    .map(|gradient| Transfer::capture(&gradient))
                    .transpose()
            })
            .collect::<Result<_, _>>()?;

        Ok(GradientBatch {
            task: self.task,
            cotangents,
        })
    }
}

impl GradientMerge {
    /// Consumes one task's batch and performs one transactional owner pass.
    ///
    /// # Errors
    ///
    /// Wrong task, stale graph/generation, cotangent mismatch, or VJP failure.
    pub fn backward(self, batch: GradientBatch) -> Result<(), TensorError> {
        Self::backward_all(vec![(self, batch)])
    }

    /// Combines batches in caller order through one shared owner graph traversal.
    ///
    /// All task, owner and cotangent metadata is checked before starting backward.
    /// Unused tracked captures receive typed zero seeds and participate in ordinary
    /// backward, including graph consumption and nonfinite VJP arithmetic.
    /// A failed pass publishes no leaf or retained gradients. Empty pairs do nothing.
    ///
    /// # Errors
    ///
    /// Mixed owners, wrong task, invalid cotangents, stale graph, or VJP failure.
    pub fn backward_all(pairs: Vec<(GradientMerge, GradientBatch)>) -> Result<(), TensorError> {
        let Some((first, _)) = pairs.first() else {
            return Ok(());
        };

        let runtime = Runtime::clone(&first.runtime);

        if runtime.air_brake_held() {
            return Err(failure("cannot merge gradient work during backward"));
        }

        for (receipt, batch) in &pairs {
            if !runtime.same_owner(&receipt.runtime) {
                return Err(failure("gradient merges use different owners"));
            }
            receipt.validate(batch)?;
        }

        runtime.enter(|| {
            super::dark_territory(|| {
                let mut roots = Vec::new();
                for (receipt, batch) in pairs {
                    for (source, cotangent) in receipt.sources.into_iter().zip(batch.cotangents) {
                        if source.track().is_some() {
                            let seed = match cotangent {
                                Some(cotangent) => cotangent.receive()?,
                                None => source.zeros_like()?,
                            };
                            roots.push((source, seed));
                        }
                    }
                }

                super::backhaul::run_many(&runtime, roots)
            })
        })
    }

    fn validate(&self, batch: &GradientBatch) -> Result<(), TensorError> {
        if !Arc::ptr_eq(&self.task, &batch.task) || self.sources.len() != batch.cotangents.len() {
            return Err(failure("gradient batch does not match this receipt"));
        }

        for (source, cotangent) in self.sources.iter().zip(&batch.cotangents) {
            if let Some(cotangent) = cotangent {
                if source.shape() != cotangent.layout().shape() {
                    return Err(TensorError::new(
                        ErrorKind::Shape,
                        "boundary cotangent shape mismatch",
                    ));
                }
                if source.dtype() != cotangent.dtype() {
                    return Err(TensorError::new(
                        ErrorKind::Dtype,
                        "boundary cotangent dtype mismatch",
                    ));
                }
                if source.device().identity() != cotangent.device().identity() {
                    return Err(TensorError::new(
                        ErrorKind::Device,
                        "boundary cotangent device mismatch",
                    ));
                }
            }
        }

        Ok(())
    }
}

fn failure(message: &'static str) -> TensorError {
    TensorError::new(ErrorKind::Gradient, message)
}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<GradientWork>();
const _: () = assert_send_sync::<GradientBatch>();
