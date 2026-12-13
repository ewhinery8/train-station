//! Loading the modules of an entry's schedules at generation time.
use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::TensorError;
use crate::cuda::context::Context;
use crate::cuda::fused::artifact::Artifact;
use crate::cuda::fused::module::GeneratedModule;
use crate::cuda::fused::probe::FusedProbe;
use crate::cuda::fused::ptx::{self, Count, FusedNode, FusedSpec};
use crate::cuda::fused::schedule::widths_of;
use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, IsaLane, KernelConfiguration, PackingChoice,
    PartitionMode, ResourceRequirements, TailStrategy, Traversal, WorkFacts,
};

/// One published schedule: its geometry and the module that carries its function.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct Schedule {
    pub(crate) block: u32,
    pub(crate) width: u32,
    /// Index into the entry's modules.
    pub(crate) module: usize,
}

/// Where a module's PTX text comes from: the emitter at compile time, or the stored text
/// of an artifact whose constructor proved its full body and whose manifest was checked
/// against the request. Loading never upgrades unchecked external PTX into an artifact.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Supply<'a> {
    Emit,
    Artifact(&'a Artifact),
}

/// Where a request's PTX comes from: the installed artifact when its manifest serves the
/// request, otherwise runtime emission when allowed.
///
/// # Errors
/// The decline reason: the artifact's specific [`Mismatch`](crate::cuda::fused::artifact::Mismatch)
/// (counted in the probe) or the absence of any permitted source, when runtime emission is
/// forbidden.
pub(crate) fn choose_supply<'a>(
    (artifact, runtime_emission): (Option<&'a Artifact>, bool),
    (nodes, count, geometries): (&[FusedNode], Count, &[(u32, u32)]),
    probe: Option<&Arc<FusedProbe>>,
) -> Result<Supply<'a>, &'static str> {
    let Some(artifact) = artifact else {
        return if runtime_emission {
            Ok(Supply::Emit)
        } else {
            Err("runtime emission is disabled and no artifact is installed")
        };
    };

    match artifact.check((nodes, count), geometries) {
        Ok(()) => Ok(Supply::Artifact(artifact)),
        Err(mismatch) => {
            if let Some(probe) = probe {
                probe.artifact_mismatches.fetch_add(1, Ordering::Relaxed);
            }
            if runtime_emission {
                Ok(Supply::Emit)
            } else {
                Err(mismatch.reason())
            }
        }
    }
}

/// The modules loaded for an entry and the schedules they serve, default first.
pub(crate) struct Loaded {
    pub(crate) modules: Box<[Arc<GeneratedModule>]>,
    pub(crate) schedules: Box<[Schedule]>,
    /// The default's spec: the chain, operand count and count mode every schedule shares.
    pub(crate) spec: FusedSpec,
}

/// Supplies and loads one module per distinct block of `geometries` (default first), each with
/// the scalar entry plus every width its block's schedules use.
///
/// A candidate block whose module the driver rejects, or whose functions cannot launch the
/// block's threads, drops its schedules (counted in the probe) and the rest still serve.
///
/// # Errors
/// Emission or load failure, or a thread limit below the block, of the default's module:
/// nothing stays loaded.
pub(crate) fn load_schedules(
    (context, probe): (&Arc<Context>, Option<&Arc<FusedProbe>>),
    (nodes, count): (&[FusedNode], Count),
    (geometries, supply): (Vec<(u32, u32)>, Supply<'_>),
) -> Result<Loaded, TensorError> {
    let mut modules: Vec<Arc<GeneratedModule>> = Vec::new();
    let mut blocks: Vec<u32> = Vec::new();
    let mut rejected: Vec<u32> = Vec::new();
    let mut schedules = Vec::new();
    let mut default_spec = None;

    for (position, &(block, width)) in geometries.iter().enumerate() {
        let module = match blocks.iter().position(|loaded| *loaded == block) {
            Some(module) => Some(module),
            None if rejected.contains(&block) => None,
            None => {
                let widths = widths_of(&geometries, block);
                let spec = FusedSpec::try_new(nodes, (block, &widths), count)?;

                let loaded =
                    load_block((context, probe), (&spec, &widths), supply).and_then(|module| {
                        if module.supports_block(block) {
                            Ok(module)
                        } else {
                            Err(crate::cuda::error(
                                "block exceeds the generated function's limit",
                            ))
                        }
                    });

                match loaded {
                    Ok(module) => {
                        if position == 0 {
                            default_spec = Some(spec);
                        }
                        blocks.push(block);
                        modules.push(module);
                        Some(modules.len() - 1)
                    }
                    // The default is the analytical fallback of everything else.
                    Err(error) if position == 0 => return Err(error),
                    Err(_) => {
                        rejected.push(block);
                        None
                    }
                }
            }
        };

        match module {
            Some(module) => schedules.push(Schedule {
                block,
                width,
                module,
            }),
            None => {
                if let Some(probe) = probe {
                    probe.schedules_pruned.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    Ok(Loaded {
        modules: modules.into_boxed_slice(),
        schedules: schedules.into_boxed_slice(),
        spec: default_spec.expect("the default module loaded or the load failed"),
    })
}

fn load_block(
    (context, probe): (&Arc<Context>, Option<&Arc<FusedProbe>>),
    (spec, widths): (&FusedSpec, &[u32]),
    supply: Supply<'_>,
) -> Result<Arc<GeneratedModule>, TensorError> {
    let ptx: Cow<'_, str> = match supply {
        Supply::Emit => {
            if let Some(probe) = probe {
                probe.emitted.fetch_add(1, Ordering::Relaxed);
            }

            let ptx = ptx::emit(spec);
            #[cfg(test)]
            let ptx = if probe.is_some_and(|probe| probe.inject.corrupt_ptx.load(Ordering::SeqCst))
            {
                ptx.replace("add.rn.f32", "add.rn.bogus")
            } else {
                ptx
            };

            Cow::Owned(ptx)
        }
        Supply::Artifact(artifact) => {
            let ptx = artifact.ptx_for(spec.block(), widths).ok_or_else(|| {
                crate::cuda::error("artifact lacks the module the schedules need")
            })?;

            if let Some(probe) = probe {
                probe.artifact_modules.fetch_add(1, Ordering::Relaxed);
            }

            Cow::Borrowed(ptx)
        }
    };

    GeneratedModule::load(context, (spec, &ptx), probe)
}

/// One core configuration per schedule: scalar-lane packed elementwise with the width and
/// block as tiles, replayable because a trial writes only its own fresh outputs.
pub(crate) fn configurations(
    schedules: &[Schedule],
    traffic: (u64, u64, u64, u64),
) -> Result<Box<[KernelConfiguration]>, TensorError> {
    schedules
        .iter()
        .map(|schedule| {
            KernelConfiguration::try_new(ConfigurationParts {
                identity: ConfigurationIdentity::new(
                    crate::cuda::fused::schedule::name(schedule.block, schedule.width)
                        .expect("options and neighbours are named"),
                    "1.0.0",
                ),
                resources: ResourceRequirements::new(1),
                isa: IsaLane::Scalar,
                tail: TailStrategy::ScalarCleanup,
                packing: PackingChoice::Direct,
                traversal: Traversal::PackedElementwise,
                replay: true,
                tiles: (schedule.width as u16, schedule.block as u16, 1),
                mr: 0,
                nr: 0,
                partition: PartitionMode::Static,
                work: WorkFacts::analytical(traffic, (4, 1, 1), false),
            })
        })
        .collect()
}
