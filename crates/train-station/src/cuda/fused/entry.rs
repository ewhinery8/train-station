//! The device entry of a generated chain: schedule choice, launch arguments, the single launch
//! place (pooled graph instance or ordinary `cuLaunchKernel`) and the guard facts core's selection
//! and tuning consult. See [`provider`](crate::cuda::fused::provider) for generation.
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::TensorError;
use crate::cuda::fused::graph;
use crate::cuda::fused::load::Schedule;
use crate::cuda::fused::module::GeneratedModule;
use crate::cuda::fused::probe::FusedProbe;
use crate::cuda::fused::ptx::{Count, FusedSpec, MAX_INPUTS, binding_width};
use crate::cuda::fused::schedule;
use crate::kernel::{KernelCall, KernelConfiguration, KernelOutcome};
use crate::plan::DeviceEntry;

/// Launch arguments of one admitted invocation: operand pointers, output, element count.
pub(crate) struct Launch {
    pub(crate) function: usize,
    pub(crate) grid: u32,
    pub(crate) block: u32,
    pub(crate) arguments: [u64; MAX_INPUTS + 2],
    pub(crate) used: usize,
}

/// The modules of an entry and the guard facts of its schedules.
#[derive(Debug)]
pub(crate) struct FusedEntry {
    /// One module per distinct block; every submission retains the whole entry.
    pub(crate) modules: Box<[Arc<GeneratedModule>]>,
    pub(crate) schedules: Box<[Schedule]>,
    /// The default module's spec: chain, operand count and count mode.
    pub(crate) spec: FusedSpec,
    /// Policy only; instances belong to the context's pool and to each call's flight.
    pub(crate) graphs: bool,
    /// Event-time each generated launch into the probe (evidence only).
    pub(crate) timing: bool,
    pub(crate) configurations: Box<[KernelConfiguration]>,
    pub(crate) bytes: usize,
    pub(crate) target: [u64; 2],
    pub(crate) probe: Option<Arc<FusedProbe>>,
}

impl FusedEntry {
    /// Blocks needed for `elements` at `block` threads of `width` elements, if the grid
    /// dimension holds them.
    pub(crate) fn grid(elements: u64, (block, width): (u32, u32)) -> Option<u32> {
        let blocks = elements.div_ceil(u64::from(block) * u64::from(width));
        u32::try_from(blocks)
            .ok()
            .filter(|blocks| *blocks <= i32::MAX as u32)
    }

    /// Multiprocessors of the target, folded into its key by the provider.
    pub(crate) fn multiprocessors(&self) -> u64 {
        self.target[0] & 0xffff_ffff
    }

    /// The single place a launch reaches the stream: a pooled graph instance when enabled
    /// and one is free, otherwise ordinary `cuLaunchKernel` on the context stream.
    pub(crate) fn enqueue(
        &self,
        (module, flight): (&Arc<GeneratedModule>, &mut crate::cuda::context::Flight),
        launch: &mut Launch,
    ) -> Result<(), TensorError> {
        let mut parameters = [std::ptr::null_mut::<c_void>(); MAX_INPUTS + 2];

        for (parameter, argument) in parameters
            .iter_mut()
            .zip(&mut launch.arguments[..launch.used])
        {
            *parameter = (argument as *mut u64).cast();
        }

        #[cfg(test)]
        let grid = if self
            .probe
            .as_ref()
            .is_some_and(|probe| probe.inject.bad_launch.load(Ordering::SeqCst))
        {
            0
        } else {
            launch.grid
        };
        #[cfg(not(test))]
        let grid = launch.grid;

        let parameters = &mut parameters[..launch.used];
        if self.graphs
            && graph::launch(
                (module, flight),
                (launch.function, grid, launch.block),
                parameters,
            )?
        {
            return Ok(());
        }

        flight.enqueue((launch.function, [grid, 1], [launch.block, 1]), parameters)
    }

    /// The schedule a launch runs: the requested ordinal, or the test override.
    pub(crate) fn resolve(&self, ordinal: u8) -> Option<(u8, &Schedule)> {
        #[cfg(test)]
        let ordinal = match self
            .probe
            .as_ref()
            .map(|probe| probe.inject.force_schedule.load(Ordering::SeqCst))
        {
            Some(forced) if forced != 0 => (forced - 1) as u8,
            _ => ordinal,
        };

        self.schedules
            .get(usize::from(ordinal))
            .map(|schedule| (ordinal, schedule))
    }
}

// SAFETY: every launch reads only the call's input spans (checked equal, contiguous F32 of
// this context) and writes the call's fresh output elements below the count, once each, as
// separately rounded Add/Mul with the canonical NaN rule; the flight's event follows the
// launch, retains the module and context, and drains the stream on any later failure. An
// error after the launch started is returned to the caller and never retried.
// Installation proves that this catalog's backend was issued by the module's context;
// core retains that immutable catalog with the executable and admits matching operands.
unsafe impl DeviceEntry for FusedEntry {
    fn run(&self, mut call: KernelCall<'_>, ordinal: u8) -> Result<KernelOutcome, TensorError> {
        let operands = self.spec.inputs();
        let Some((ordinal, schedule)) = self.resolve(ordinal) else {
            return Err(crate::cuda::error(
                "generated fusion called outside its schedules",
            ));
        };

        if call.inputs().len() != operands || call.outputs().len() != 1 {
            return Err(crate::cuda::error(
                "generated fusion called outside its schedule",
            ));
        }

        let elements = call.outputs()[0].spec().layout.numel() as u64;

        if elements == 0 {
            return Ok(KernelOutcome::Ready);
        }

        if matches!(self.spec.count(), Count::Exact(count) if count != elements) {
            return Err(crate::cuda::error(
                "exact generated fusion called with another extent",
            ));
        }

        let mut arguments = [0u64; MAX_INPUTS + 2];
        for (slot, input) in arguments.iter_mut().zip(call.inputs()) {
            let spec = input.spec();
            if !spec.layout.is_contiguous() || spec.layout.numel() as u64 != elements {
                return Err(crate::cuda::error(
                    "generated fusion needs equal contiguous operands",
                ));
            }
            *slot = input.as_ptr().wrapping_add(spec.layout.byte_offset()) as u64;
        }

        #[cfg(test)]
        if self.probe.as_ref().is_some_and(|probe| {
            probe.inject.corrupt_schedule.load(Ordering::SeqCst) == u32::from(ordinal) + 1
        }) {
            // Another operand order: a wrong result no launch error announces.
            arguments[0] = arguments[1];
        }

        arguments[operands] = call.outputs()[0].as_mut_ptr() as u64;
        arguments[operands + 1] = elements;

        let width = binding_width(schedule.width, elements, &arguments[..=operands]);
        let module = &self.modules[schedule.module];
        let function = module
            .function(width)
            .ok_or_else(|| crate::cuda::error("generated entry missing"))?;
        let grid = Self::grid(elements, (schedule.block, width))
            .ok_or_else(|| crate::cuda::error("generated fusion exceeds the grid extent"))?;

        let mut launch = Launch {
            function,
            grid,
            block: schedule.block,
            arguments,
            used: operands + 2,
        };

        let device = call.device().expect("bound CUDA device");
        let mut flight = match (self.timing, &self.probe) {
            (true, Some(probe)) => {
                probe.timed_flights.fetch_add(1, Ordering::Relaxed);
                module.context().launch_timed(device, probe)?
            }
            _ => module.launch(device)?,
        };

        flight.retain(Arc::clone(module));
        #[cfg(test)]
        flight.open_window_on_wait();
        self.enqueue((module, &mut flight), &mut launch)?;
        #[cfg(test)]
        if let (0, Some(probe)) = (ordinal, &self.probe) {
            for _ in 0..probe.inject.handicap_default.load(Ordering::SeqCst) {
                self.enqueue((module, &mut flight), &mut launch)?;
            }
        }

        if let Some(probe) = &self.probe {
            probe.launches.fetch_add(1, Ordering::Relaxed);
            probe.width.store(width, Ordering::Relaxed);
            probe.block.store(schedule.block, Ordering::Relaxed);
            probe.schedule_launches[usize::from(ordinal)].fetch_add(1, Ordering::Relaxed);
            #[cfg(test)]
            if probe.inject.fail_after_enqueue.load(Ordering::SeqCst) {
                return Err(crate::cuda::error(
                    "injected failure after the kernel was enqueued",
                ));
            }
        }

        flight.submit()
    }

    fn configurations(&self) -> &[KernelConfiguration] {
        &self.configurations
    }

    fn admits(&self, ordinal: u8, elements: usize) -> bool {
        let Some(schedule) = self.schedules.get(usize::from(ordinal)) else {
            return false;
        };

        let extent = match self.spec.count() {
            Count::Runtime => true,
            Count::Exact(count) => count == elements as u64,
        };

        // The scalar entry may serve any launch of the schedule, so its grid must hold.
        extent
            && elements > 0
            && Self::grid(elements as u64, (schedule.block, 1)).is_some()
            && (ordinal == 0
                || schedule::useful(
                    (schedule.block, schedule.width),
                    self.multiprocessors(),
                    elements as u64,
                ))
    }

    fn code_bytes(&self) -> usize {
        self.bytes
    }

    fn target_key(&self) -> [u64; 2] {
        self.target
    }
}
