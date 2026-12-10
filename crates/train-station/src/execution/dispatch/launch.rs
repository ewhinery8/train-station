//! Launching a dispatched call: the CPU grant path, its rebinding fallback and the
//! device hand-off.

use crate::error::TensorError;
use crate::execution::candidate::run_bound;
use crate::execution::dispatch::{Bound, Dispatch};
use crate::execution::publish::{HeldBlock, bind_outputs};
use crate::kernel::{
    ConfigurationQuery, CostEstimate, CostInput, FallbackReason, KernelCall, KernelConfiguration,
    KernelOutcome, MAX_CANDIDATES, SelectedPath, bind_configuration, bind_exact_configuration,
    estimate_cost,
};
use crate::runtime::{AdmissionPriority, AdmissionRequest, Submission, TeamGrant};

impl Dispatch<'_> {
    /// Runs the kernel on the calling thread's grant, on the team the grant admits.
    #[inline]
    pub(super) fn launch_cpu(
        &self,
        bound: &Bound<'_>,
        allocations: &mut [Option<HeldBlock>],
    ) -> Result<KernelOutcome, TensorError> {
        let runtime = self.runtime;
        let requested = bound.selected.configuration.workers().max(1) as usize;

        runtime.cpu_executor().scoped_with(
            AdmissionRequest::new(
                runtime.cpu_client(),
                requested,
                AdmissionPriority::Production,
            ),
            |grant| self.run_granted(bound, (grant, allocations)),
        )?
    }

    #[inline]
    fn run_granted(
        &self,
        bound: &Bound<'_>,
        (grant, allocations): (&TeamGrant<'_>, &mut [Option<HeldBlock>]),
    ) -> Result<KernelOutcome, TensorError> {
        let runtime = self.runtime;
        let selected = bound.selected;
        let kernel = selected.kernel;
        let team = grant.team_size();
        let (forced, exact_parameters) = runtime.dispatch_mode().schedule_for(kernel);

        // The selected schedule binds whole when nothing forces another one and the
        // grant admits its team.
        let (configuration, reason, cost) = if forced.is_none()
            && exact_parameters.is_none()
            && selected.configuration.resources().fits_grant(team)
        {
            let (configuration, reason) =
                bind_configuration(selected.configuration, &[], (team, None))?;
            (configuration, reason, selected.cost)
        } else {
            self.rebind(bound, team)?
        };

        let workers = configuration.workers().max(1) as usize;
        let exact = grant.exact_team(runtime.cpu_client(), workers)?;
        exact.bind(configuration.resources());

        let fallback = if reason == FallbackReason::Selected {
            selected.fallback
        } else {
            reason
        };

        runtime.record_selected_path(|| {
            SelectedPath::capture(
                kernel.identity(),
                configuration,
                (configuration.workers(), cost, fallback),
            )
            .with_provider(kernel.provider())
            .with_selection(bound.resolution.selection)
        });

        let mut output_calls = bind_outputs(
            (runtime, self.outputs, self.descriptor.aliases()),
            (allocations, bound.inputs),
        );

        run_bound(
            bound.launch,
            &exact,
            (bound.inputs, output_calls.as_mut(), configuration),
        )
    }

    /// Binds a forced schedule, or one that fits a grant smaller than the selection asked for.
    #[cold]
    #[inline(never)]
    fn rebind(
        &self,
        bound: &Bound<'_>,
        team: usize,
    ) -> Result<(KernelConfiguration, FallbackReason, CostEstimate), TensorError> {
        let selected = bound.selected;
        let kernel = selected.kernel;
        let (forced, exact_parameters) = self.runtime.dispatch_mode().schedule_for(kernel);

        // A measured schedule of a smaller worker class replaces a winner that no
        // longer fits the grant; otherwise the analytical enumeration decides.
        let mut preferred = selected.configuration;
        if exact_parameters.is_none()
            && !preferred.resources().fits_grant(team)
            && let Some(pick) = self
                .runtime
                .tuning()
                .ladder_pick(bound.resolution.slot, team)
        {
            preferred = pick;
        }

        if let Some(parameters) = exact_parameters {
            let (configuration, reason) = bind_exact_configuration(preferred, parameters, team)?;
            return Ok((configuration, reason, selected.cost));
        }

        // Re-enumerate only when force matching or preferred no longer fits the grant.
        if forced.is_none() && preferred.resources().fits_grant(team) {
            let (configuration, reason) = bind_configuration(preferred, &[], (team, None))?;
            return Ok((configuration, reason, selected.cost));
        }

        let query = ConfigurationQuery::new(
            self.signature,
            Some(bound.site.hardware),
            team.max(1) as u32,
        );
        // Providers may offer different complete schedules under a smaller
        // query; the captured list cannot replace actual-grant enumeration.
        let enumerated = kernel.configurations(self.attributes.as_any(), query);
        let available = enumerated.as_slice();

        let mut slots = [KernelConfiguration::OPAQUE; MAX_CANDIDATES];
        let candidates = if available.is_empty() {
            &slots[..1]
        } else {
            slots[..available.len()].copy_from_slice(available);
            &slots[..available.len()]
        };

        let (configuration, reason) = bind_configuration(preferred, candidates, (team, forced))?;
        let bandwidth = configuration.traversal().elementwise_bandwidth();
        let cost = estimate_cost(CostInput::from_work(
            configuration.workers(),
            configuration.work(),
            bandwidth,
        ));

        Ok((configuration, reason, cost))
    }

    /// Hands the call to a device kernel, which may submit it and return before it completes.
    #[inline(never)]
    pub(super) fn launch_foreign(
        &self,
        bound: &Bound<'_>,
        (allocations, dependencies): (&mut [Option<HeldBlock>], &[Submission]),
    ) -> Result<KernelOutcome, TensorError> {
        let runtime = self.runtime;
        let selected = bound.selected;
        let kernel = selected.kernel;
        let mut output_calls = bind_outputs(
            (runtime, self.outputs, self.descriptor.aliases()),
            (allocations, bound.inputs),
        );

        runtime.record_selected_path(|| {
            SelectedPath::capture(
                kernel.identity(),
                selected.configuration,
                (
                    selected.configuration.workers(),
                    selected.cost,
                    selected.fallback,
                ),
            )
            .with_provider(kernel.provider())
            .with_selection(bound.resolution.selection)
        });

        let mut call =
            KernelCall::new(bound.inputs, output_calls.as_mut(), self.signature.numerics)
                .with_cpu_features(runtime.cpu_features())
                .with_configuration(selected.configuration)
                .with_pool(runtime.pool())
                .on_executor(runtime.cpu_executor())
                .for_client(runtime.cpu_client())
                .with_dependencies(dependencies);

        if let Some(device) = bound.launch.device {
            call = call.with_device(*device);
        }

        kernel.run(bound.launch.attributes, call)
    }
}
