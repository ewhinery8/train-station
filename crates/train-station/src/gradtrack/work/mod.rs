//! Differentiation across threads: capture inputs, run on a worker, merge cotangents.

#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::error::{ErrorKind, TensorError};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use crate::transfer::Transfer;

/// Immutable snapshots of tensors for computing gradients on another thread.
///
/// Created by [`Tensor::gradient_work`], which also returns the [`GradientMerge`] receipt that
/// stays on the owning thread. Send the work to a thread you own, call [`Self::run`] there, and
/// send the resulting [`GradientBatch`] back to [`GradientMerge::backward`]. The library never
/// schedules your closure on its own numeric workers.
pub struct GradientWork {
    task: Arc<()>,
    inputs: Vec<Transfer>,
}

/// Cotangents computed by [`GradientWork::run`], one per captured tensor, matched to their
/// [`GradientMerge`] by task and capture position.
pub struct GradientBatch {
    task: Arc<()>,
    cotangents: Vec<Option<Transfer>>,
}

/// Single-use receipt on the owning thread that merges a worker's [`GradientBatch`] into the
/// original graph.
///
/// It retains the source tensors' graph and leaf generations. Dropping it cancels the merge
/// without waiting for a worker. It is `!Send + !Sync`, and [`Self::backward`] consumes it:
///
/// ```
/// use train_station::gradtrack::{GradientBatch, GradientMerge};
/// fn once(receipt: GradientMerge, first: GradientBatch) {
///     receipt.backward(first).unwrap();
/// }
/// fn require_send<T: Send>() {}
/// fn require_sync<T: Sync>() {}
/// require_send::<GradientBatch>();
/// require_sync::<GradientBatch>();
/// ```
///
/// ```compile_fail
/// fn require_send<T: Send>() {}
/// require_send::<train_station::gradtrack::GradientMerge>();
/// ```
///
/// ```compile_fail
/// fn require_sync<T: Sync>() {}
/// require_sync::<train_station::gradtrack::GradientMerge>();
/// ```
///
/// ```compile_fail
/// use train_station::gradtrack::{GradientBatch, GradientMerge};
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
    /// Captures immutable snapshots of `tensors` for another thread, with a single-use
    /// receipt for their original graph.
    ///
    /// Repeating a tensor creates independent worker leaves; the merge sums their cotangents
    /// in capture order before traversing the shared history once. Untracked floating inputs
    /// are permitted and have no gradient slot on the owner.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Gradient`] if `tensors` is empty, the tensors belong to different
    /// runtimes, or a backward pass is running. [`ErrorKind::Dtype`] if a dtype is not
    /// differentiable. Realization failures of an input. Stale history is checked at merge
    /// time.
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
    /// Runs `body` on this thread and returns the cotangents of its output with respect to the
    /// captured tensors.
    ///
    /// `body` receives one fresh leaf per captured tensor and returns a real rank-0 output,
    /// which is differentiated on a fresh local runtime. That runtime shares the current
    /// thread's catalog, pool and CPU client policy; graph, plan, tuning and packed caches do
    /// not persist across runs. Side effects performed by `body` remain the caller's
    /// responsibility. A panic in `body` unwinds without updating the receipt.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Transfer`] if this thread's default runtime cannot receive a captured
    /// tensor (for example a missing dtype or device), [`ErrorKind::Gradient`] if the output
    /// belongs to another runtime or is not differentiable from a rank-0 output, and any error
    /// returned by `body` or by realization.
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
    /// Merges one worker's batch into the original graph with one backward pass.
    ///
    /// The pass is transactional: on failure no leaf or retained gradient is published.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Gradient`] if the batch belongs to another task, the graph or a leaf
    /// generation is stale, or a VJP fails; [`ErrorKind::Shape`], [`ErrorKind::Dtype`] or
    /// [`ErrorKind::Device`] if a cotangent does not match its source.
    pub fn backward(self, batch: GradientBatch) -> Result<(), TensorError> {
        Self::backward_all(vec![(self, batch)])
    }

    /// Merges several batches, in the order given, with one shared traversal of the owner's
    /// graph.
    ///
    /// All task, runtime and cotangent metadata is checked before backward starts. Tracked
    /// captures a worker did not use receive typed zero seeds and take part in the ordinary
    /// backward pass, including graph consumption and nonfinite VJP arithmetic. A failed pass
    /// publishes no leaf or retained gradients. An empty `pairs` does nothing.
    ///
    /// # Errors
    ///
    /// As [`Self::backward`], and [`ErrorKind::Gradient`] if the receipts belong to different
    /// runtimes.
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
