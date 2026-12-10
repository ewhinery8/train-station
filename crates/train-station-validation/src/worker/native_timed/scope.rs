//! Timed LibTorch scope driver: resolves the request, stages the native cases and runs the clock.

use std::mem::size_of;

use native::{OwnedInputs, ShapePair, owned_ones_of, owned_selected};

use super::completed::output_bytes;
use super::{
    Clock, Scope, backward_only, establish_domain, measure, measure_alternating, measure_completed,
    measure_repeated_with_clock,
};
use crate::ValidationError;
use crate::worker::ffi::{ABI_VERSION, CaseDescriptor, NativeCase, NativeContext, RunDescriptor};
use crate::worker::wire::{TimingPattern, TimingTicket};
use crate::worker::{
    CandidateRegistry, CaseRequest, RecipeId, WorkerOutcome, native, native_device, timed,
    timed_paths, training_timing,
};

mod outcome;
use outcome::timed_outcome;

/// Facts resolved from the request before any native input is built.
struct ScopePlan<'a> {
    request: &'a CaseRequest,
    ticket: TimingTicket,
    scope: Scope,
    recipe: RecipeId,
    pair: ShapePair,
    tracking: u8,
    boolean: bool,
    completed_workload: bool,
    completed_mixed: bool,
    clock: Clock,
}

/// Prepared native cases and their inputs. Field order is drop order: the cases go before
/// their context, and the primary inputs go last.
struct StagedScope {
    alternate_case: Option<NativeCase>,
    _alternate_owned: Option<OwnedInputs>,
    case: NativeCase,
    _context: NativeContext,
    owned: OwnedInputs,
    seed: Option<OwnedInputs>,
    threads: u32,
}

impl StagedScope {
    fn prepare(&self, descriptor: RunDescriptor) -> RunDescriptor {
        self.seed.as_ref().map_or(descriptor, |seed| {
            descriptor.with_seed_descriptor(seed.descriptors.as_ptr())
        })
    }
}

pub(super) fn run_scope(
    request: &CaseRequest,
    track: bool,
    scope: Scope,
) -> Result<WorkerOutcome, ValidationError> {
    let ticket = request.timing().expect("timed ticket");
    validate_scope(request, ticket, scope)?;

    let recipe = RecipeId::from_contract(request.operation_name(), request.semantic_version())
        .ok_or_else(|| ValidationError::process("no native recipe for timed operation"))?;
    let pair = ShapePair {
        left: (ticket.rank_a(), ticket.dims_a()),
        right: (ticket.rank_b(), ticket.dims_b()),
    };
    let tracking = if track { ticket.tracking() } else { 0 };
    let (literal, completed_workload) = timed::native_fixture(request, ticket)?;
    let completed_mixed = literal.as_ref().is_some_and(|fixture| {
        timed::completes_mixed_floor(request, fixture)
            || timed::completes_half_floor(request, fixture)
    });

    // Only generated operands consult the candidate contract's Boolean flag. A literal row's
    // fixture carries its dtypes, which lets the native clock time `remainder` before the
    // candidate registers the operation.
    let boolean = literal.is_none()
        && timed::bool_operands(&CandidateRegistry::seed()?, request.operation_name())?;
    let plan = ScopePlan {
        request,
        ticket,
        scope,
        recipe,
        pair,
        tracking,
        boolean,
        completed_workload,
        completed_mixed,
        clock: Clock::for_request(request),
    };

    if plan.clock == Clock::Disabled && ticket.scope() == crate::worker::TimingScope::ForwardCold {
        return super::proof::cold(request, || {
            let owned = owned_inputs(&plan, literal.clone())?;
            let staged = prepare_case(&plan, owned)?;
            let result = staged.case.run(&RunDescriptor::forward_timed())?;
            let bytes = output_bytes(&result)?;
            drop(result);
            drop(staged);
            Ok(bytes)
        });
    }

    let owned = owned_inputs(&plan, literal)?;
    let staged = prepare_case(&plan, owned)?;
    let measured = measure_scope(&plan, &staged)?;

    if plan.clock == Clock::Disabled {
        return super::proof::outcome(request, measured.1);
    }

    Ok(timed_outcome(&plan, &staged, measured))
}

fn validate_scope(
    request: &CaseRequest,
    ticket: TimingTicket,
    scope: Scope,
) -> Result<(), ValidationError> {
    if !ticket
        .pattern()
        .supports_operation(request.operation_name())
    {
        return Err(ValidationError::process(
            "timing value pattern does not match the operation",
        ));
    }

    let finite_backward = matches!(scope, Scope::ForwardBackward)
        && matches!(
            ticket.pattern(),
            TimingPattern::PowVaried | TimingPattern::FmodVaried
        );

    if ticket.pattern() != TimingPattern::Repeated
        && !ticket.pattern().is_planned()
        && !ticket.pattern().is_select()
        && ticket.pattern() != TimingPattern::ConvChannelsLast
        && !matches!(scope, Scope::Forward)
        && !finite_backward
        && !(ticket.pattern() == TimingPattern::Transposed
            && (crate::developer::structured::request(
                request.operation_name(),
                request.attributes(),
            )
            .is_some()
                || training_timing::handles(request.operation_name())))
    {
        return Err(ValidationError::process(
            "non-repeated backward requires finite-varied forward_backward",
        ));
    }

    Ok(())
}

/// Picks the owned native inputs for the operation, in the recipe selection order.
fn owned_inputs(
    plan: &ScopePlan,
    literal: Option<crate::Fixture>,
) -> Result<OwnedInputs, ValidationError> {
    let request = plan.request;
    let ticket = plan.ticket;
    let pair = plan.pair;
    let tracking = plan.tracking;
    let boolean = plan.boolean;
    let transposed = matches!(
        ticket.pattern(),
        TimingPattern::Transposed | TimingPattern::PlannedTransposed
    );

    let mut owned = if let Some(fixture) = literal {
        native::owned_literal_inputs(&fixture, tracking)?
    } else if crate::contract::construction::is_construction(request.operation_name()) {
        OwnedInputs::default()
    } else if let Some((optimizer, _)) =
        crate::developer::optimizer::request(request.operation_name(), request.attributes())
    {
        native::owned_optimizer(optimizer, ticket.dims_a()[0] as usize)?
    } else if let Some(words) =
        crate::developer::structured::request(request.operation_name(), request.attributes())
    {
        if crate::developer::structured::is_row_fixture_pattern(words[0]) {
            native::owned_published_inputs(
                &crate::developer::structured::row_fixture(request, ticket)?,
                tracking,
            )?
        } else {
            native::owned_structured(
                &crate::developer::structured::leaves(words[0], ticket.dims_a(), ticket.dims_b()),
                (tracking, transposed),
            )?
        }
    } else if training_timing::handles(request.operation_name()) {
        native::owned_training(request, ticket, tracking)?
    } else if request.operation_name() == "conv2d" {
        native::owned_convolution_inputs(
            &pair,
            (
                tracking,
                ticket.pattern() == TimingPattern::ConvChannelsLast,
            ),
        )?
    } else if ticket.pattern().is_select() {
        owned_selected(
            &pair,
            (request.operation_name(), request.attributes()),
            (ticket.pattern(), tracking),
        )?
    } else if let Some(narrow) = timed::complex_fixture(request)? {
        native::owned_complex_inputs(&pair, (tracking, transposed), narrow)?
    } else if let Some(brain) = timed::half_fixture(request)? {
        native::owned_half_inputs(&pair, (tracking, transposed), brain)?
    } else if timed::integer_operands(request.operation_name()) {
        native::owned_integer_inputs(&pair, transposed)?
    } else if crate::developer::cuda::chain_request(request) {
        native_device::owned_chain(&pair, (boolean, tracking, transposed))?
    } else {
        owned_ones_of(
            &pair,
            (boolean, tracking, transposed),
            timed::wide_operands(request.operation_name()),
        )?
    };

    owned.set_value_pattern(ticket.pattern());
    Ok(owned)
}

/// Creates the native context, prepares the case and, for the alternating patterns, the
/// second case that the clock swaps in.
fn prepare_case(plan: &ScopePlan, owned: OwnedInputs) -> Result<StagedScope, ValidationError> {
    let request = plan.request;
    let threads = timed_paths::granted_workers(plan.ticket.workers());
    let configuration = native_device::configuration(request, Some(threads));
    let context = NativeContext::create(&configuration)?;
    let attributes = native::copy_attributes(request.operation_name(), request.attributes());

    let case_desc = CaseDescriptor {
        abi_version: ABI_VERSION,
        struct_size: size_of::<CaseDescriptor>() as u32,
        recipe_id: plan.recipe.as_u32(),
        input_count: owned.descriptors.len() as u32,
        inputs: owned.descriptors.as_ptr(),
        attributes: if attributes.is_empty() {
            std::ptr::null()
        } else {
            attributes.as_ptr()
        },
        attributes_bytes: attributes.len() as u64,
    };

    let case = context.prepare(&case_desc)?;
    let seed = super::seed::explicit(&case, request)?;
    let alternate_owned = alternate_inputs(plan)?;

    let alternate_case = if let Some(other) = alternate_owned.as_ref() {
        Some(context.prepare(&CaseDescriptor {
            input_count: other.descriptors.len() as u32,
            inputs: other.descriptors.as_ptr(),
            ..case_desc
        })?)
    } else {
        None
    };

    Ok(StagedScope {
        alternate_case,
        _alternate_owned: alternate_owned,
        case,
        _context: context,
        owned,
        seed,
        threads,
    })
}

fn alternate_inputs(plan: &ScopePlan) -> Result<Option<OwnedInputs>, ValidationError> {
    let pattern = plan.ticket.pattern();

    if !matches!(
        pattern,
        TimingPattern::AlternatingShape | TimingPattern::AlternatingEqualShape
    ) {
        return Ok(None);
    }

    let alternate = if pattern == TimingPattern::AlternatingShape {
        ShapePair {
            left: swapped_pair(plan.pair.left)?,
            right: swapped_pair(plan.pair.right)?,
        }
    } else {
        plan.pair
    };

    Ok(Some(owned_ones_of(
        &alternate,
        (plan.boolean, 0, false),
        timed::wide_operands(plan.request.operation_name()),
    )?))
}

/// Runs the scope's clock and returns `(kernel_ns, output_bytes, is_training)`.
fn measure_scope(
    plan: &ScopePlan,
    staged: &StagedScope,
) -> Result<(u64, u64, bool), ValidationError> {
    let request = plan.request;
    let ticket = plan.ticket;
    let case = &staged.case;
    let row = crate::developer::structured::request(request.operation_name(), request.attributes())
        .filter(|words| crate::developer::structured::is_row_fixture_pattern(words[0]));

    if row.is_some_and(|words| words[3] != 1) {
        return Err(ValidationError::process(
            "row-producer timing requires the terminal row stage",
        ));
    }

    let training = training_timing::handles(request.operation_name()) || row.is_some();
    let (kernel_ns, output_bytes) = if training {
        super::training::measure_training(
            case,
            (
                plan.scope,
                staged
                    .owned
                    .descriptors
                    .iter()
                    .filter(|input| input.requires_grad != 0)
                    .count() as u32,
                row.is_some_and(|words| words[2] != 0),
            ),
            ((ticket.warmup(), ticket.iterations()), plan.clock),
        )?
    } else {
        match plan.scope {
            Scope::Forward => measure_forward(plan, staged)?,
            Scope::ForwardBackward => measure_forward_backward(plan, staged)?,
            Scope::BackwardOnly => backward_only(
                case,
                (ticket.warmup(), ticket.iterations()),
                (
                    (
                        staged.prepare(RunDescriptor::backward_prepare()),
                        if staged.seed.is_some() {
                            plan.tracking.count_ones()
                        } else {
                            1
                        },
                    ),
                    plan.clock,
                ),
            )?,
            Scope::Retained => {
                drop(case.run(&staged.prepare(RunDescriptor::retained_prepare()))?);

                if staged.seed.is_some() {
                    measure_completed(
                        case,
                        (RunDescriptor::retained_timed(), plan.tracking.count_ones()),
                        ((ticket.warmup(), ticket.iterations()), plan.clock),
                    )?
                } else {
                    measure::<false>(
                        case,
                        RunDescriptor::retained_timed(),
                        ((ticket.warmup(), ticket.iterations()), plan.clock),
                    )?
                }
            }
        }
    };

    Ok((kernel_ns, output_bytes, training))
}

fn measure_forward(plan: &ScopePlan, staged: &StagedScope) -> Result<(u64, u64), ValidationError> {
    let ticket = plan.ticket;
    let case = &staged.case;

    if let Some(other) = staged.alternate_case.as_ref() {
        return measure_alternating(
            (case, other),
            (ticket.warmup(), ticket.iterations()),
            plan.clock,
        );
    }

    establish_domain(case)?;
    let counts = (ticket.warmup(), ticket.iterations());

    if native_device::cuda(plan.request)
        || plan.completed_workload
        || super::completed::handles_recipe(plan.recipe)
    {
        measure_completed(
            case,
            (
                RunDescriptor::forward_timed(),
                plan.recipe.output_count() as u32,
            ),
            (counts, plan.clock),
        )
    } else if plan.recipe == RecipeId::Copy {
        measure::<true>(case, RunDescriptor::forward_timed(), (counts, plan.clock))
    } else {
        measure::<false>(case, RunDescriptor::forward_timed(), (counts, plan.clock))
    }
}

fn measure_forward_backward(
    plan: &ScopePlan,
    staged: &StagedScope,
) -> Result<(u64, u64), ValidationError> {
    let request = plan.request;
    let ticket = plan.ticket;
    let case = &staged.case;
    let owned = &staged.owned;
    let prepared = case.run(&staged.prepare(RunDescriptor::prepare_tracked()))?;

    if staged.seed.is_some() && plan.completed_workload {
        drop(prepared);
        return measure_completed(
            case,
            (
                RunDescriptor::forward_backward_timed(),
                1 + plan.tracking.count_ones(),
            ),
            ((ticket.warmup(), ticket.iterations()), plan.clock),
        );
    }

    let published =
        crate::developer::structured::request(request.operation_name(), request.attributes())
            .filter(|words| matches!(words[0], 0 | 2));

    if native_device::cuda(request) {
        drop(prepared);
        let ordinals = 1 + owned
            .descriptors
            .iter()
            .filter(|input| input.requires_grad != 0)
            .count() as u32;

        measure_completed(
            case,
            (RunDescriptor::forward_backward_timed(), ordinals),
            ((ticket.warmup(), ticket.iterations()), plan.clock),
        )
    } else if timed::completes_div_trunc(request) {
        super::completed::trunc_backward(prepared, (case, owned, ticket), plan.clock)
    } else if timed::is_opt_in_literal_row(request) {
        super::completed::literal_backward(
            prepared,
            (case, owned, ticket),
            (plan.completed_mixed, plan.clock),
        )
    } else if let Some(words) = published {
        // These two F32 profiles use every selected logical leaf. Their
        // published gradient shapes equal the existing ticket leaf grammar.
        let gradient_bytes =
            crate::developer::structured::leaves(words[0], ticket.dims_a(), ticket.dims_b())
                .iter()
                .enumerate()
                .filter(|(ordinal, _)| ticket.tracks(*ordinal))
                .map(|(_, shape)| {
                    shape
                        .iter()
                        .fold(4u64, |bytes, &dim| bytes.saturating_mul(dim as u64))
                })
                .fold(0u64, u64::saturating_add);

        let bytes = output_bytes(&prepared)?.saturating_add(gradient_bytes);
        drop(prepared);

        // Every output/gradient handle, including the final iteration, drops
        // inside the clock, matching the public backward candidate profile.
        let (ns, ()) = measure_repeated_with_clock::<false, _>(
            || {
                drop(case.run(&RunDescriptor::forward_backward_timed())?);
                Ok(())
            },
            (ticket.warmup(), ticket.iterations()),
            plan.clock,
        )?;
        Ok((ns, bytes))
    } else {
        drop(prepared);
        measure::<false>(
            case,
            RunDescriptor::forward_backward_timed(),
            ((ticket.warmup(), ticket.iterations()), plan.clock),
        )
    }
}

fn swapped_pair(pair: (u8, [u32; 3])) -> Result<(u8, [u32; 3]), ValidationError> {
    if pair.0 != 2 || pair.1[0] == pair.1[1] {
        return Err(ValidationError::process(
            "alternating timing requires nonsquare rank-two inputs",
        ));
    }
    Ok((2, [pair.1[1], pair.1[0], 1]))
}
