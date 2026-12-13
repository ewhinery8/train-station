use train_station::runtime::HardwareProfile;

use super::census::Census;
use super::frozen::LIMITS;
use super::matrix::{Definition, Matrix};
use super::{ALL_SCOPES, PreflightRequest};
use crate::ValidationError;
use crate::benchmark::scopes::{self, WorkItem};
use crate::benchmark::timing;
use crate::worker::CaseRequest;

pub(super) fn resolve(
    request: &PreflightRequest,
    matrix: &Matrix,
    hardware: &HardwareProfile,
) -> Result<Census, ValidationError> {
    resolve_into((request, matrix), hardware, Census::new(request))
}

pub(super) fn resolve_into(
    (request, matrix): (&PreflightRequest, &Matrix),
    hardware: &HardwareProfile,
    mut census: Census,
) -> Result<Census, ValidationError> {
    for (producer, items) in scopes::preflight_groups(hardware, &ALL_SCOPES) {
        for item in items {
            let Some(request) = item_request(&census, &item) else {
                continue;
            };
            let origins = origins(&item, producer, &matrix.definitions);
            if origins.is_empty() {
                census.unresolved.insert(
                    format!("unfrozen:{}:{}", item.case_id, item.scope.as_str()),
                    format!("controller producer {producer} has no matching frozen definition"),
                );
                census.insert(&request, producer)?;
            } else {
                for origin in origins {
                    census.insert(&request, origin)?;
                }
            }
        }
    }
    resolve_child(&mut census, "literal-exports", literal_exports);
    resolve_child(&mut census, "adamw", adamw);
    resolve_child(
        &mut census,
        "frozen-recipes-and-iteration",
        super::frozen::resolve,
    );
    resolve_child(
        &mut census,
        "historical-tuning",
        super::tuning_manifest::resolve,
    );
    resolve_child(&mut census, "ppo64", super::ppo::resolve);
    resolve_child(
        &mut census,
        "lifecycle-controllers",
        super::lifecycle::resolve,
    );
    resolve_child(&mut census, "workload-export", |census| {
        super::workloads::resolve(request, census)
    });
    resolve_child(&mut census, "deferred-baselines", super::deferred::resolve);
    resolve_child(
        &mut census,
        "optional-cuda",
        super::device_bindings::resolve,
    );
    resolve_child(
        &mut census,
        "changing-selection",
        super::experiment::requests::resolve,
    );
    // Both checks certify whole inventories, including rows omitted from subset admission.
    if !census.is_subset() && !census.is_catalog() {
        super::experiment::bindings::admit(matrix, &mut census);
    }
    if !census.is_subset() {
        incomplete_definitions(matrix, &mut census);
    }
    Ok(census)
}

fn resolve_child(
    census: &mut Census,
    producer: &str,
    resolve: impl FnOnce(&mut Census) -> Result<(), ValidationError>,
) {
    if let Err(error) = resolve(census) {
        census.unresolved.insert(format!("resolver:{producer}"), format!("required producer failed: {error}; any emitted rows are partial diagnostics, not complete family coverage"));
    }
}

fn origins<'a>(item: &WorkItem, producer: &str, definitions: &'a [Definition]) -> Vec<&'a str> {
    let mut origins = Vec::new();
    for definition in definitions {
        let matched = match producer {
            "family-class" => definition
                .selector
                .strip_prefix("schedule:family_class_rows;case_name=")
                .is_some_and(|name| {
                    item.case_id
                        .strip_prefix(name)
                        .is_some_and(|suffix| suffix.starts_with('-'))
                }),
            "integer" => definition
                .selector
                .strip_prefix("schedule:integer::grid;case_prefix=")
                .is_some_and(|prefix| item.case_id.starts_with(prefix)),
            "warm-special" => match definition.id.as_str() {
                "panel-warm-special" => {
                    item.case_id.starts_with("add-")
                        || item.case_id.starts_with("relu-transposed64-")
                        || item.case_id.starts_with("softmax-axis-")
                }
                "panel-packed-gemm" => {
                    item.case_id.starts_with("matmul-sq")
                        || item.case_id.starts_with("matmul-skinny-")
                }
                "panel-projection" => {
                    item.case_id.starts_with("bmm-") || item.case_id.starts_with("linear-")
                }
                "panel-add-bandwidth" => item.case_id.starts_with("add-n4194304-"),
                _ => false,
            },
            "panel-convolution" if definition.id == "workload-conv-layouts" => {
                item.case_id.starts_with("conv2d-resnet-3x3-")
            }
            _ => definition.id == producer,
        };
        if matched {
            origins.push(definition.id.as_str());
        }
    }
    origins
}

fn literal_exports(census: &mut Census) -> Result<(), ValidationError> {
    type Producer = fn() -> Vec<WorkItem>;
    let producers: [(&str, Producer); 12] = [
        ("literal-arithmetic", scopes::arithmetic_items),
        ("literal-div-trunc", scopes::div_trunc_items),
        (
            "literal-div-trunc-backward",
            scopes::div_trunc_backward_items,
        ),
        ("literal-fmod", scopes::fmod_items),
        ("literal-remainder", scopes::remainder_items),
        ("literal-remainder-integer", scopes::remainder_integer_items),
        ("literal-remainder-half", || {
            scopes::floor_remainder_half::grid()
        }),
        ("literal-div-floor", scopes::div_floor_items),
        ("literal-div-floor-integer", scopes::div_floor_integer_items),
        (
            "literal-div-floor-mixed-backward",
            scopes::mixed_div_floor_backward_items,
        ),
        ("literal-div-floor-half", scopes::div_floor_half_items),
        ("literal-fmod-controls", scopes::fmod_control_items),
    ];
    for (origin, producer) in producers {
        for item in producer() {
            if let Some(request) = item_request(census, &item) {
                census.insert(&request, origin)?;
            }
        }
    }
    for scope in ALL_SCOPES {
        for epoch in [0, 1] {
            for item in scopes::training_items(&[scope]) {
                let ticket = timing::ticket(&item, budget_for(&item, (16, 4)));
                let metadata = CaseRequest::new(
                    format!("{}-epoch{epoch}", item.case_id),
                    (item.operation, "1.0.0"),
                    (item.attributes.to_vec(), vec![]),
                )
                .with_timing(ticket);
                census.insert_lazy((metadata, "panel-training-epochs"), |metadata| {
                    let fixture =
                        crate::worker::training_timing::fixture_epoch(&metadata, ticket, epoch)?;
                    Ok(CaseRequest::new(
                        metadata.case_id(),
                        (metadata.operation_name(), metadata.semantic_version()),
                        (metadata.attributes().to_vec(), fixture.encode_with(LIMITS)?),
                    )
                    .with_timing(ticket))
                })?;
            }
        }
    }
    Ok(())
}

fn adamw(census: &mut Census) -> Result<(), ValidationError> {
    for (variant, origin) in [
        "workload-adamw-separate",
        "workload-adamw-inplace",
        "workload-adamw-packed",
    ]
    .into_iter()
    .enumerate()
    {
        for control in 0..4 {
            let request = cold_adamw(variant as u32, control)?;
            census.insert(&request, origin)?;
            let request = adamw_request(
                variant as u32,
                control,
                crate::worker::TimingScope::ForwardWarm,
            )?;
            census.insert(&request, origin)?;
        }
    }
    Ok(())
}

pub(super) fn cold_adamw(
    variant: u32,
    control: u32,
) -> Result<crate::worker::CaseRequest, ValidationError> {
    adamw_request(variant, control, crate::worker::TimingScope::ForwardCold)
}

fn adamw_request(
    variant: u32,
    control: u32,
    scope: crate::worker::TimingScope,
) -> Result<crate::worker::CaseRequest, ValidationError> {
    let source = crate::developer::optimizer::frozen_adamw::request(variant, control)?;
    let stage = crate::worker::stages::Stage::new(
        source.attributes().to_vec(),
        crate::Fixture::decode_with(source.fixture(), LIMITS)?,
        None,
    );
    let stages = crate::worker::stages::StageSet::new(
        train_station::runtime::CpuThreading::CallerOnly,
        vec![stage],
    );
    let warm = scope == crate::worker::TimingScope::ForwardWarm;
    let ticket = crate::worker::TimingTicket::new(scope, 1, 1)
        .with_tracking(0)
        .with_warmup(u16::from(warm));
    let family = match variant {
        0 => "workload-adamw-separate",
        1 => "workload-adamw-inplace",
        2 => "workload-adamw-packed",
        _ => unreachable!("the numerical recipe validated the variant"),
    };
    let request = crate::worker::CaseRequest::new(
        format!(
            "{family}-control{control}-{}-dispatch-proof",
            if warm { "warm" } else { "cold" }
        ),
        (source.operation_name(), source.semantic_version()),
        (source.attributes().to_vec(), stages.encode(ticket, LIMITS)?),
    )
    .with_run_kind(crate::worker::RunKind::DispatchProof)
    .with_timing(ticket);
    Ok(request)
}

fn item_request(census: &Census, item: &WorkItem) -> Option<CaseRequest> {
    let budget = budget_for(item, (1, 0));
    if census.is_catalog() {
        let metadata = CaseRequest::new(
            &item.case_id,
            (item.operation, "1.0.0"),
            (item.attributes.to_vec(), vec![]),
        )
        .with_timing(timing::ticket(item, budget));
        return Some(metadata);
    }
    if !census.may_derive_from(&item.case_id, timing::ticket(item, budget)) {
        return None;
    }
    Some(timing::request(item, budget))
}

fn budget_for(item: &WorkItem, budget: (u32, u16)) -> (u32, u16, u32) {
    let owners = if item.fanout == u32::MAX {
        std::thread::available_parallelism().map_or(1, |count| count.get() as u32)
    } else {
        item.fanout
    };
    (budget.0, budget.1, owners)
}

fn incomplete_definitions(matrix: &Matrix, census: &mut Census) {
    for definition in &matrix.definitions {
        if census.unresolved.contains_key(&definition.id) {
            continue;
        }
        let has_rows = census
            .rows
            .values()
            .any(|row| row.aliases.contains(&definition.id));
        let reason = if !definition.references.is_empty()
            && !((matches!(
                definition.id.as_str(),
                "workload-retention" | "workload-inline-layer"
            ) || super::experiment::bindings::EXPERIMENTS.contains(&definition.id.as_str()))
                && has_rows)
        {
            Some(
                "definition references retain workload dependencies; this experiment's explicit variant/control binding has no real resolver",
            )
        } else if !has_rows {
            Some(if definition.selector.starts_with("memory:") {
                "candidate memory controller exists; matched native and Python numeric lifecycle adapters have no resolver"
            } else if definition.id == "optional-cuda" {
                "resident device and transfer selectors require real per-engine capability and completion recipes; no device absence is inferred"
            } else {
                "frozen selector has no production controller producer; supported recipes remain required implementation"
            })
        } else {
            None
        };
        if let Some(reason) = reason {
            census
                .unresolved
                .insert(definition.id.clone(), reason.into());
        }
    }
}
