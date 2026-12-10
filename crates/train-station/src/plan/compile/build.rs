//! Production of the requested variants within the count, byte, candidate and decline bounds.
use std::sync::Arc;

use crate::kernel::{CostInput, estimate_cost};
use crate::plan::cache::rounded;
use crate::plan::compile::report::{DeclineReason, Producer, VariantKind, VariantReport};
use crate::plan::compile::shape::{Evaluation, ShapeProgram};
use crate::plan::compile::tiles::{chain, class_floors};
use crate::plan::compile::variants::{
    Built, Declines, Guard, Variant, compiled_footprint, empty_set, root, slot_bytes, variant_bytes,
};
use crate::plan::generator::{Generation, GenerationKind, GenerationRequest, GeneratorDescriptor};
use crate::plan::region::bind_nodes;
use crate::plan::{CompileLimits, Executable, Extension, Fusion, Region};
use crate::{CPU_DEVICE, Runtime, TensorError, TensorSpec};

/// What `compile` resolved from the options.
pub(in crate::plan) struct Requests {
    pub(in crate::plan) exact: Vec<Box<[TensorSpec]>>,
    pub(in crate::plan) shape: bool,
}

struct Candidate {
    executable: Arc<Executable>,
    producer: Producer,
}

struct Kept {
    variant: Variant,
    report: VariantReport,
}

struct State<'a> {
    runtime: &'a Runtime,
    definition: &'a Arc<Fusion>,
    limits: CompileLimits,
    budget: usize,
    kept: Vec<Kept>,
    declines: Declines,
    program: Option<ShapeProgram>,
}

/// Builds every requested variant within the count, byte, candidate and decline bounds.
/// Variants are produced exact first, then shape classes from the fewest workers, so
/// saturation drops higher classes and lower classes remain legal for those sizes.
pub(in crate::plan) fn build(
    runtime: &Runtime,
    definition: &Arc<Fusion>,
    (requests, limits): (&Requests, CompileLimits),
) -> Result<Built, TensorError> {
    let base = compiled_footprint(&*root(runtime, definition, empty_set(definition))?)
        .map(|footprint| footprint.bytes)
        .ok_or_else(|| TensorError::catalog("compiled definition has unsized attributes"))?;

    if base > limits.bytes {
        return Err(TensorError::catalog(
            "compiled definition exceeds the byte limit before any variant",
        ));
    }

    let mut state = State {
        runtime,
        definition,
        limits,
        budget: limits.bytes - base,
        kept: Vec::new(),
        declines: Declines::new(limits.declined),
        program: None,
    };

    // Whole-region replacements do not carry a primitive kernel identity. Keep
    // forced calls on source dispatch, including requests for guarded variants.
    if runtime.dispatch_mode().is_automatic() {
        for specs in &requests.exact {
            state.exact(specs)?;
        }
        if requests.shape {
            state.shape()?;
        }
    } else {
        for kind in requests
            .exact
            .iter()
            .map(|_| VariantKind::Exact)
            .chain(requests.shape.then_some(VariantKind::Shape))
        {
            state.declines.push((kind, 1), DeclineReason::Target);
        }
    }

    state.kept.sort_by_key(|kept| match kept.variant.guard {
        Guard::Exact => (0, 0),
        Guard::Shape { floor, .. } => (1, usize::MAX - floor),
    });

    let (variants, reports) = state
        .kept
        .into_iter()
        .map(|kept| (kept.variant, kept.report))
        .unzip();

    Ok(Built {
        variants,
        reports,
        shape: state.program,
        declines: state.declines,
    })
}

impl State<'_> {
    fn exact(&mut self, specs: &[TensorSpec]) -> Result<(), TensorError> {
        let Ok(binding) = bind_nodes(self.definition, specs.to_vec()) else {
            self.declines
                .push((VariantKind::Exact, 1), DeclineReason::Ineligible);
            return Ok(());
        };
        let region = binding.region(self.definition);
        if self.produce(region, (GenerationKind::Exact, 1))? {
            let executable = &self
                .kept
                .last()
                .expect("admitted variant")
                .variant
                .executable;

            let configurations = match &executable.plan.extension {
                Extension::Structured(schedule) => schedule
                    .configurations
                    .iter()
                    .copied()
                    .filter(|configuration| *configuration != executable.plan.configuration)
                    .collect::<Vec<_>>(),
                _ => Vec::new(),
            };

            for configuration in configurations {
                if !self.has_room((VariantKind::Exact, configuration.workers())) {
                    break;
                }

                let mut plan = crate::plan::reduction::compile_structured(self.runtime, region)?
                    .expect("same structured region");
                plan.configuration = configuration;
                plan.cost = estimate_cost(CostInput::from_work(
                    configuration.workers(),
                    configuration.work(),
                    true,
                ));
                self.admit(
                    Candidate {
                        executable: plan.into_executable(self.runtime)?,
                        producer: Producer::Structured,
                    },
                    (GenerationKind::Exact, configuration.workers()),
                );
            }
        }
        Ok(())
    }

    fn shape(&mut self) -> Result<(), TensorError> {
        let minimum = self.limits.min_elements.max(1);
        let Some(program) = ShapeProgram::build(self.definition, self.limits.expressions)
            .filter(|program| program.agrees_with_inference(self.definition))
        else {
            self.declines
                .push((VariantKind::Shape, 1), DeclineReason::ShapeProgram);
            return Ok(());
        };

        // The shape table is retained with the artifact: reserve it before any class.
        let table = rounded(program.bytes());

        if table > self.budget {
            self.declines
                .push((VariantKind::Shape, 1), DeclineReason::Bytes);
            return Ok(());
        }

        self.budget -= table;

        let Some(specs) = representative(self.definition, &program, minimum) else {
            self.declines
                .push((VariantKind::Shape, 1), DeclineReason::Ineligible);
            return Ok(());
        };

        let probe = bind_nodes(self.definition, specs);
        let floors = match probe
            .as_ref()
            .ok()
            .map(|binding| chain(self.runtime, binding.region(self.definition)))
        {
            Some(Ok(Some(found))) => class_floors(&found, self.runtime, minimum),
            Some(Err(error)) => return Err(error),
            // Device code serves one class: its floor is the compile minimum, and only a
            // registered generator can build it.
            Some(Ok(None))
                if probe.as_ref().is_ok_and(|binding| {
                    binding
                        .region(self.definition)
                        .inputs()
                        .iter()
                        .all(|spec| spec.device != CPU_DEVICE)
                }) =>
            {
                vec![(1, minimum)]
            }
            _ => {
                self.declines
                    .push((VariantKind::Shape, 1), DeclineReason::Ineligible);
                return Ok(());
            }
        };

        // Equal floors keep the larger team: it is legal at the same sizes and its
        // candidate set still contains the serial schedule.
        let mut classes: Vec<(u32, usize)> = Vec::new();
        for (workers, floor) in floors {
            match classes.last_mut() {
                Some(last) if last.1 == floor => *last = (workers, floor),
                _ => classes.push((workers, floor)),
            }
        }

        for (workers, floor) in classes {
            let Some(specs) = representative(self.definition, &program, floor) else {
                self.declines
                    .push((VariantKind::Shape, workers), DeclineReason::Ineligible);
                continue;
            };
            let Ok(binding) = bind_nodes(self.definition, specs) else {
                self.declines
                    .push((VariantKind::Shape, workers), DeclineReason::Ineligible);
                continue;
            };

            let region = binding.region(self.definition);
            let kind = GenerationKind::Shape {
                min_elements: floor,
            };
            self.produce(region, (kind, workers))?;
        }

        self.program = Some(program);
        Ok(())
    }

    /// Registered generators by priority (capped), then lowerings and the physical
    /// schedule for exact requests, then the default interpreted tiles. Only an admitted
    /// executable ends the search; rejected candidates release their code immediately.
    fn produce(
        &mut self,
        region: Region<'_>,
        (kind, workers): (GenerationKind, u32),
    ) -> Result<bool, TensorError> {
        let label = match kind {
            GenerationKind::Exact => VariantKind::Exact,
            GenerationKind::Shape { .. } => VariantKind::Shape,
        };

        if !self.has_room((label, workers)) {
            return Ok(false);
        }

        let request = GenerationRequest {
            runtime: self.runtime,
            definition: self.definition,
            region,
            kind,
            workers,
        };
        let generators: &[GeneratorDescriptor] = &self.runtime.catalog().generators;
        for descriptor in generators.iter().take(self.limits.candidates) {
            let identity = descriptor.spec.identity;
            match descriptor.generator.generate(&request) {
                Ok(Generation::Built(executable)) => match self.validate(&executable, &request) {
                    Ok(()) => {
                        if self.admit(
                            Candidate {
                                executable,
                                producer: Producer::Generator(identity),
                            },
                            (kind, workers),
                        ) {
                            return Ok(true);
                        }
                    }
                    Err(error) => self.declines.push(
                        (label, workers),
                        DeclineReason::GeneratorFailed {
                            identity,
                            kind: error.kind(),
                        },
                    ),
                },
                Ok(Generation::Declined(reason)) => self.declines.push(
                    (label, workers),
                    DeclineReason::Generator { identity, reason },
                ),
                Err(error) => self.declines.push(
                    (label, workers),
                    DeclineReason::GeneratorFailed {
                        identity,
                        kind: error.kind(),
                    },
                ),
            }
        }

        if kind == GenerationKind::Exact && self.produce_exact(region)? {
            return Ok(true);
        }

        if let Generation::Built(executable) = request.interpreted_tiles()? {
            return Ok(self.admit(
                Candidate {
                    executable,
                    producer: Producer::InterpretedTiles,
                },
                (kind, workers),
            ));
        }

        let reason = if !self.runtime.catalog().fusion
            || !self.runtime.dispatch_mode().is_automatic()
            || region.numerics() != crate::Numerics::STRICT
        {
            DeclineReason::Target
        } else if chain(self.runtime, region)?.is_none() {
            DeclineReason::Ineligible
        } else {
            DeclineReason::Unprofitable
        };

        self.declines.push((label, workers), reason);
        Ok(false)
    }

    fn produce_exact(&mut self, region: Region<'_>) -> Result<bool, TensorError> {
        let registered = self.runtime.catalog().lowerings.len();
        let limits = region.limits();

        if registered > limits.candidates
            && self.runtime.catalog().fusion
            && region.effects().is_pure()
            && !region.outputs().is_empty()
            && region.identity().is_some()
            && limits.rewrites != 0
        {
            self.declines.push(
                (VariantKind::Exact, 1),
                DeclineReason::LoweringLimit {
                    registered,
                    limit: limits.candidates,
                },
            );
        }

        if let Some(plan) = self.definition.make_up(self.runtime, region)?
            && self.admit(
                Candidate {
                    executable: plan.into_executable(self.runtime)?,
                    producer: Producer::Lowering,
                },
                (GenerationKind::Exact, 1),
            )
        {
            return Ok(true);
        }

        if let Some(plan) = crate::plan::reduction::compile_structured(self.runtime, region)?
            && self.admit(
                Candidate {
                    executable: plan.into_executable(self.runtime)?,
                    producer: Producer::Structured,
                },
                (GenerationKind::Exact, 1),
            )
        {
            return Ok(true);
        }

        if let Some(plan) = crate::plan::layout::compile_physical(self.runtime, region)?
            && self.admit(
                Candidate {
                    executable: plan.into_executable(self.runtime)?,
                    producer: Producer::PhysicalLayout,
                },
                (GenerationKind::Exact, 1),
            )
        {
            return Ok(true);
        }

        Ok(false)
    }

    /// A built executable must implement this request's definition and guard kind.
    fn validate(
        &self,
        executable: &Arc<Executable>,
        request: &GenerationRequest<'_>,
    ) -> Result<(), TensorError> {
        if !Arc::ptr_eq(&executable.catalog, self.runtime.catalog()) {
            return Err(TensorError::catalog(
                "generated executable catalog mismatch",
            ));
        }

        self.definition
            .validate_generated(request.region, &executable.plan)?;

        let guarded = executable.plan.is_guarded();
        let packed_only = executable.plan.extension.packed_only();
        let output = &request.region.specs()[request.region.outputs()[0].index()].layout;
        let inputs_packed = request
            .region
            .inputs()
            .iter()
            .all(|spec| spec.layout.shape() == output.shape() && spec.layout.is_contiguous());

        match request.kind {
            GenerationKind::Shape { .. } if !guarded => Err(TensorError::catalog(
                "a shape variant must classify its operands at execution",
            )),
            GenerationKind::Exact if packed_only && !inputs_packed => Err(TensorError::catalog(
                "a packed-only entry cannot serve these exact layouts",
            )),
            _ => Ok(()),
        }
    }

    /// Stops before generation when no variant can be retained.
    fn has_room(&mut self, label: (VariantKind, u32)) -> bool {
        let reason = if self.kept.len() >= self.limits.variants {
            DeclineReason::Variants
        } else if self.budget == 0 {
            DeclineReason::Bytes
        } else {
            return true;
        };

        self.declines.push(label, reason);
        false
    }

    /// Keeps an affordable candidate after the pre-generation count check. Rejection
    /// leaves the byte budget unchanged.
    fn admit(&mut self, candidate: Candidate, (kind, workers): (GenerationKind, u32)) -> bool {
        let (kind, floor, workers, guard) = match kind {
            GenerationKind::Exact => (
                VariantKind::Exact,
                0,
                candidate.executable.plan.configuration.workers(),
                Guard::Exact,
            ),
            GenerationKind::Shape { min_elements } => (
                VariantKind::Shape,
                min_elements,
                workers,
                Guard::Shape {
                    floor: min_elements,
                    packed_only: candidate.executable.plan.extension.packed_only(),
                },
            ),
        };
        let bytes = variant_bytes(&candidate.executable, self.definition).bytes;
        // The variant, plus its slot in the variant and report slices.
        let slot = slot_bytes(self.kept.len() + 1) - slot_bytes(self.kept.len());
        let charge = bytes.checked_add(slot);

        if charge.is_none_or(|charge| charge > self.budget) {
            self.declines.push((kind, workers), DeclineReason::Bytes);
            return false;
        }
        self.budget -= charge.expect("admitted charge");
        self.kept.push(Kept {
            report: VariantReport {
                kind,
                producer: candidate.producer,
                floor,
                workers,
                bytes,
            },
            variant: Variant::new(candidate.executable, guard, self.runtime),
        });
        true
    }
}

/// Representative inputs with every runtime label equal and at least `floor` output elements.
fn representative(
    definition: &Fusion,
    program: &ShapeProgram,
    floor: usize,
) -> Option<Vec<TensorSpec>> {
    let mut extent = ((floor as f64).powf(1.0 / program.rank() as f64).ceil() as usize).max(1);
    loop {
        let specs = ShapeProgram::uniform_specs(definition, extent)?;
        let Evaluation::Shape(shape) = program.evaluate(|input| specs[input].shape()) else {
            return None;
        };

        if shape.as_slice().iter().product::<usize>() >= floor {
            return Some(specs);
        }

        extent = extent.checked_mul(2).filter(|&next| next <= 1 << 24)?;
    }
}
