//! Coalesced gathered tile execution with ordinary worker placement.
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::slice;

use crate::error::ErrorKind;
use crate::kernel::{
    ConfigurationQuery, CostInput, FallbackReason, KernelConfiguration, KernelDescriptor,
    KernelInput, KernelOutput, KernelSignature, SelectedPath, TileCall, bind_configuration,
    bind_exact_configuration, estimate_cost, partition_contiguous,
};
use crate::operation::TensorSpec;
use crate::plan::{Plan, layout::Walk};
use crate::runtime::{AdmissionPriority, AdmissionRequest, ScopedNumeric};
use crate::tensor::Layout;
use crate::{Runtime, TensorError};
pub(in crate::execution) fn run_tiles(
    runtime: &Runtime,
    (plan, walk): (&Plan, &Walk),
    (inputs, output): (&[KernelInput<'_>], &mut KernelOutput<'_>),
) -> Result<(), TensorError> {
    let kernel = &runtime.catalog().kernels()[plan.kernel_index];
    let width = walk.shape.last().copied().unwrap_or(1);
    let rows = walk.numel.checked_div(width).unwrap_or(0);
    let requested = (plan.configuration.workers() as usize).min(rows.max(1));

    runtime.cpu_executor().scoped_with(
        AdmissionRequest::new(
            runtime.cpu_client(),
            requested,
            AdmissionPriority::Production,
        )
        .with_preferred_numa(runtime.preferred_numa()),
        |grant| {
            let (configuration, fallback) =
                bind_tiles(runtime, (plan, kernel), grant.team_size().min(rows.max(1)))?;
            let workers = configuration.workers() as usize;
            let exact = grant.exact_team(runtime.cpu_client(), workers)?;
            exact.bind(configuration.resources());

            let job = TileJob {
                kernel,
                plan,
                inputs,
                output: output.as_mut_ptr(),
                walk,
                configuration,
            };

            if workers > 1 {
                let job = RankedTiles {
                    job,
                    failures: (0..workers).map(|_| UnsafeCell::new(None)).collect(),
                };
                exact.run(|rank| job.run(rank, rows))?;

                for failure in job.failures {
                    if let Some(error) = failure.into_inner() {
                        return Err(error);
                    }
                }
            } else if exact.places_on_worker() {
                exact.place_numeric(job)?;
            } else {
                ScopedNumeric::run(job)?;
            }

            runtime.record_selected_path(|| {
                SelectedPath::capture(
                    plan.kernel,
                    configuration,
                    (
                        configuration.workers(),
                        estimate_cost(CostInput::from_work(
                            configuration.workers(),
                            configuration.work(),
                            false,
                        )),
                        fallback,
                    ),
                )
                .with_provider(kernel.provider())
            });

            Ok(())
        },
    )??;

    Ok(())
}

fn bind_tiles(
    runtime: &Runtime,
    (plan, kernel): (&Plan, &KernelDescriptor),
    workers: usize,
) -> Result<(KernelConfiguration, FallbackReason), TensorError> {
    if let (_, Some(parameters)) = runtime.dispatch_mode().schedule_for(kernel) {
        return bind_exact_configuration(plan.configuration, parameters, workers);
    }
    if plan.configuration.resources().fits_grant(workers) {
        return Ok((plan.configuration, plan.fallback));
    }

    // Tile bodies are selected on packed gathered lanes, just as in select_node.
    let layout = Layout::from_shape(plan.outputs[0].shape(), 4).expect("checked output");
    let inputs: Vec<_> = plan
        .inputs
        .iter()
        .map(|input| TensorSpec::new(input.dtype, &layout, input.device))
        .collect();
    let outputs = [TensorSpec::new(
        plan.outputs[0].dtype,
        &layout,
        plan.outputs[0].device,
    )];
    let hardware = runtime.cpu_hardware();

    let candidates = kernel.configurations(
        plan.attributes.as_any(),
        ConfigurationQuery::new(
            KernelSignature {
                inputs: &inputs,
                outputs: &outputs,
                numerics: plan.numerics,
            },
            Some(&hardware),
            workers as u32,
        ),
    );

    bind_configuration(plan.configuration, candidates.as_slice(), (workers, None))
}

struct RankedTiles<'a> {
    job: TileJob<'a>,
    failures: Vec<UnsafeCell<Option<TensorError>>>,
}
// SAFETY: each rank writes complete, disjoint fresh output rows and its own
// failure cell. Metadata and inputs are immutable; all accesses join before
// padding, publication or reclamation. No Runtime, Tensor or Rc crosses workers.
unsafe impl Sync for RankedTiles<'_> {}

impl RankedTiles<'_> {
    fn run(&self, rank: usize, rows: usize) {
        let range = partition_contiguous(rows, rank, self.failures.len());
        let failure = self.job.run_rows(range).err();
        // SAFETY: this rank is the sole writer; the owner reads after join.
        unsafe { *self.failures[rank].get() = failure };
    }
}

struct TileJob<'a> {
    kernel: &'a KernelDescriptor,
    plan: &'a Plan,
    inputs: &'a [KernelInput<'a>],
    output: *mut u8,
    walk: &'a Walk,
    configuration: KernelConfiguration,
}
// SAFETY: this job carries only immutable validated metadata and raw numeric
// borrows; exclusive output and initialized inputs stay live until placement joins.
unsafe impl Send for TileJob<'_> {}
// SAFETY: the owner parks until completion. No owner Runtime/Cell/Rc is accessed.
unsafe impl ScopedNumeric for TileJob<'_> {
    type Output = ();
    fn run(self) -> Result<(), TensorError> {
        let width = self.walk.shape.last().copied().unwrap_or(1);
        let rows = self.walk.numel.checked_div(width).unwrap_or(0);
        self.run_rows((0, rows))
    }
}

fn row_origin(walk: &Walk, mut row: usize) -> (Vec<usize>, Vec<usize>) {
    let mut offsets = walk.offsets.to_vec();
    let mut coordinates = vec![0; walk.shape.len()];

    if row > 0 {
        for axis in (0..walk.shape.len().saturating_sub(1)).rev() {
            coordinates[axis] = row % walk.shape[axis];
            row /= walk.shape[axis];
            for (offset, map) in offsets.iter_mut().zip(&walk.strides) {
                *offset =
                    offset.wrapping_add_signed(map[axis].wrapping_mul(coordinates[axis] as isize));
            }
        }
    }

    (offsets, coordinates)
}

impl TileJob<'_> {
    fn run_rows(&self, (first, last): (usize, usize)) -> Result<(), TensorError> {
        if first == last {
            return Ok(());
        }

        let Self {
            kernel,
            plan,
            inputs,
            output,
            walk,
            configuration,
        } = self;
        let (mut offsets, mut coordinates) = row_origin(walk, first);
        let width = walk.shape.last().copied().unwrap_or(1);
        let mut remaining = (last - first) * width;
        let mut logical = first * width;
        let mut gathered = [[0.0f32; 128]; 2];

        while remaining > 0 {
            let mut column = 0;
            while column < width {
                let length = (width - column).min(128);
                let mut operands = [&[][..]; 2];

                for (position, (input, temporary)) in inputs.iter().zip(&mut gathered).enumerate() {
                    let stride = walk.strides[position].last().copied().unwrap_or(0);
                    let ptr = input.as_ptr().wrapping_add(offsets[position]);
                    if stride == 4 && ptr.cast::<f32>().is_aligned() {
                        // SAFETY: this logical inner span is contiguous and initialized.
                        operands[position] =
                            unsafe { slice::from_raw_parts(ptr.cast::<f32>(), length) };
                    } else {
                        for (lane, value) in temporary[..length].iter_mut().enumerate() {
                            // SAFETY: cached signed/broadcast map reaches initialized scalars.
                            *value = unsafe {
                                ptr.wrapping_offset((lane as isize).wrapping_mul(stride))
                                    .cast::<f32>()
                                    .read_unaligned()
                            };
                        }
                        operands[position] = &temporary[..length];
                    }
                }

                let target = output.wrapping_add(offsets[inputs.len()]);
                // SAFETY: fresh output has contiguous logical inner spans, and each
                // call writes a disjoint span. No padding is passed to the tile body.
                let target =
                    unsafe { slice::from_raw_parts_mut(target.cast::<MaybeUninit<f32>>(), length) };
                kernel
                    .run_tile(
                        plan.attributes.as_any(),
                        TileCall {
                            inputs: &operands[..inputs.len()],
                            output: target,
                            configuration: *configuration,
                        },
                    )
                    .map_err(|mut failure| {
                        failure.index += logical;
                        TensorError::new(ErrorKind::Execution, failure.to_string())
                    })?;

                for (offset, map) in offsets.iter_mut().zip(&walk.strides) {
                    *offset = offset.wrapping_add_signed(
                        map.last()
                            .copied()
                            .unwrap_or(0)
                            .wrapping_mul(length as isize),
                    );
                }

                logical += length;
                column += length;
            }

            remaining -= width;
            for (offset, map) in offsets.iter_mut().zip(&walk.strides) {
                *offset = offset.wrapping_sub_signed(
                    map.last()
                        .copied()
                        .unwrap_or(0)
                        .wrapping_mul(width as isize),
                );
            }

            for axis in (0..walk.shape.len().saturating_sub(1)).rev() {
                coordinates[axis] += 1;
                if coordinates[axis] < walk.shape[axis] {
                    for (offset, map) in offsets.iter_mut().zip(&walk.strides) {
                        *offset = offset.wrapping_add_signed(map[axis]);
                    }
                    break;
                }
                coordinates[axis] = 0;
                for (offset, map) in offsets.iter_mut().zip(&walk.strides) {
                    *offset = offset.wrapping_sub_signed(
                        map[axis].wrapping_mul((walk.shape[axis] - 1) as isize),
                    );
                }
            }
        }

        Ok(())
    }
}
