//! The five frozen iteration mechanisms with explicit axes and reverse-layout diagnostics.

use super::census::Census;
use super::frozen::{BUDGETS, permission_name, seed_fixture, staged, values_fixture, words};
use crate::worker::stages::Stage;
use crate::worker::{TimingScope, TimingTicket};
use crate::{Fixture, FixtureTensor, TensorIdentity, TensorLayout, ValidationError, ViewRecipe};

pub(super) fn resolve(census: &mut Census) -> Result<(), ValidationError> {
    for (mode, origin) in [
        "iteration-short",
        "iteration-collect",
        "iteration-host-scan",
        "iteration-bulk",
        "iteration-sparse-backward",
    ]
    .into_iter()
    .enumerate()
    {
        for geometry in 0..8 {
            if mode == 3 && geometry == 0 {
                census.dispositions.insert(format!("{origin}-empty"), "excluded: empty Stack has no component output specification; no execution or completion claimed".into());
                continue;
            }

            for axis in axes(mode, geometry) {
                for dtype in ["f32", "f64"] {
                    let fixture = fixture(mode, geometry, dtype);
                    let attributes =
                        words(&[25, 1, mode as u32, geometry, axis.unwrap_or(u32::MAX)]);

                    for scope in [TimingScope::ForwardCold, TimingScope::ForwardWarm] {
                        for (permission, workers) in BUDGETS {
                            let layout = if geometry == 5 {
                                "reverse-materialized-diagnostic"
                            } else {
                                geometry_name(geometry)
                            };
                            let axis_name =
                                axis.map_or_else(|| "scalar".into(), |axis| format!("axis{axis}"));
                            let case_id = format!(
                                "{origin}-{layout}-{dtype}-{axis_name}-{}-{}-w{workers}",
                                scope.as_str(),
                                permission_name(permission)
                            );

                            let request = staged(
                                (case_id.clone(), "graph_probe"),
                                Stage::new(attributes.clone(), fixture.clone(), None),
                                (
                                    permission,
                                    TimingTicket::new(scope, 1, workers).with_tracking(0),
                                ),
                            )?;

                            census.insert(&request, origin)?;

                            if geometry == 5 {
                                census.dispositions.insert(case_id, "reference-layout-gap: native iteration_recipe and Python iteration.run explicitly reject reverse geometry; the legacy reverse-materialized-diagnostic case name does not establish materialization or a completed reference sample. Candidate negative-stride work remains a separate diagnostic, never equal-layout timing".into());
                            }
                        }
                    }
                }
            }
        }
    }

    functional(census)
}

pub(super) fn functional_request(
    slabs: bool,
    count: u32,
) -> Result<crate::worker::CaseRequest, ValidationError> {
    let fixture = super::frozen::literal_fixture(&[vec![512, 512]], ("f32", 0), |_, _| 0.0);
    staged(
        (
            format!(
                "functional-item-vjp-{}-k{count}-f32-caller-only",
                if slabs { "slab" } else { "scalar" }
            ),
            "graph_probe",
        ),
        Stage::new(words(&[36, 1, u32::from(slabs), count]), fixture, None),
        (
            train_station::runtime::CpuThreading::CallerOnly,
            TimingTicket::new(TimingScope::ForwardWarm, 2, 1)
                .with_warmup(1)
                .with_tracking(0),
        ),
    )
}

fn functional(census: &mut Census) -> Result<(), ValidationError> {
    for slabs in [false, true] {
        for count in [1, 8, 64] {
            census.insert(&functional_request(slabs, count)?, "functional-item-vjp")?;
        }
    }
    Ok(())
}

fn axes(mode: usize, geometry: u32) -> Vec<Option<u32>> {
    if mode == 2 {
        return vec![None];
    }
    match geometry {
        0 => vec![Some(0)],
        1 | 2 | 3 | 6 => vec![Some(0), Some(1)],
        4 | 5 => vec![None],
        7 => vec![None, Some(16)],
        _ => unreachable!(),
    }
}

fn fixture(mode: usize, geometry: u32, dtype: &str) -> Fixture {
    let shape = match geometry {
        0 => vec![0, 3],
        1 => vec![3, 5],
        2 => vec![1024, 1025],
        3 => vec![33, 17],
        4 => vec![18],
        5 => vec![17],
        6 => vec![1, 33],
        7 => {
            let mut shape = vec![1; 17];
            shape[15] = 3;
            shape[16] = 5;
            shape
        }
        _ => unreachable!(),
    };

    let fixture = values_fixture(std::slice::from_ref(&shape), (dtype, 0), true);

    if mode != 4 {
        return fixture;
    }

    let view_shape = match geometry {
        3 | 6 => vec![17, 33],
        4 => vec![17],
        _ => shape,
    };
    let seed = seed_fixture(&view_shape, dtype);

    let mut bases = fixture.bases().to_vec();
    bases.extend_from_slice(seed.bases());
    let mut tensors = fixture.tensors().to_vec();
    let source = &seed.tensors()[0];

    tensors.push(FixtureTensor::new(
        "seed",
        TensorLayout {
            shape: source.shape().to_vec(),
            byte_strides: source.byte_strides().to_vec(),
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "seed".into(),
            leaf_id: None,
            view_recipe: ViewRecipe::Identity,
        },
    ));

    Fixture::new(bases, tensors)
}

const fn geometry_name(geometry: u32) -> &'static str {
    match geometry {
        0 => "empty",
        1 => "tiny",
        2 => "throughput",
        3 => "transpose",
        4 => "offset",
        5 => "reverse",
        6 => "broadcast",
        7 => "heap-rank",
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests;
