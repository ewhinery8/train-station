//! Timing fixture artifacts and calibration serialization.

use std::path::Path;

use train_station::runtime::HardwareProfile;

use crate::ValidationError;
use crate::report::{JsonValue, write_json};

use super::write_artifact;
use crate::benchmark::json_util::{float, number, text};
use crate::benchmark::probe::{NOISE_RULE, ProbeReport};
use crate::benchmark::scopes::WorkItem;
use crate::benchmark::timing::BlockRow;
pub(in crate::benchmark) fn case_definition(
    context: (&Path, &WorkItem),
    row: &BlockRow,
    rows: &[BlockRow],
) -> Result<JsonValue, ValidationError> {
    let (root, item) = context;

    let directory = format!("cases/{}", row.case_id);
    let differentiable = rows.iter().any(|other| {
        other.case_id == row.case_id
            && matches!(
                other.scope.as_str(),
                "forward_backward" | "backward_only" | "retained_backward"
            )
    });

    let dtype = if (row.operation.ends_with("_int") || row.operation == "cast")
        && !matches!(row.operation.as_str(), "causal_mask_int" | "promote_int")
    {
        "i32"
    } else if row.boolean {
        "bool"
    } else if (row.operation.ends_with("_f64") && row.operation != "cast_f32_to_f64")
        || row.operation == "cast_f64_to_f32"
    {
        "f64"
    } else {
        "f32"
    };

    let contract = format!(
        "operation={}\nsemantic_version=1.0.0\ndtype={dtype}\nshape_class={}\n",
        row.operation, row.shape_class
    );

    let alternate_shapes = if matches!(
        row.pattern,
        crate::worker::TimingPattern::AlternatingShape
            | crate::worker::TimingPattern::AlternatingEqualShape
    ) {
        let mut shapes = Vec::with_capacity(row.inputs.len());

        for &(rank, dims) in &row.inputs {
            if rank != 2 {
                return Err(crate::ValidationError::new(
                    crate::ValidationErrorKind::Setup,
                    "alternating benchmark manifest requires rank two",
                ));
            }

            let shape = if row.pattern == crate::worker::TimingPattern::AlternatingShape {
                [dims[1], dims[0]]
            } else {
                [dims[0], dims[1]]
            };
            shapes.push(format!("{}x{}", shape[0], shape[1]));
        }

        shapes.join(",")
    } else {
        "none".to_string()
    };

    let mut fixture = format!(
        "fill={}\ninputs={}\ntracking={}\npattern={:?}\nalternate_shapes={alternate_shapes}\n",
        if row.pattern.has_value_pattern() {
            "periodic_f32_bits_v1"
        } else if row.pattern.is_select() {
            "select_leaves_v1"
        } else if dtype == "i32" {
            "integer_periodic_v1_lhs_1_to_17_rhs_1_to_3"
        } else if row.boolean {
            "true"
        } else {
            "1.0"
        },
        row.inputs.len(),
        row.tracking,
        row.pattern,
    );

    if row.pattern.has_value_pattern() {
        for operand in 0..row.inputs.len() {
            let bits = (0..row.pattern.input_period())
                .map(|index| format!("{:08x}", row.pattern.input_value(operand, index).to_bits()))
                .collect::<Vec<_>>()
                .join(",");
            fixture.push_str(&format!("input-{operand}-period-bits={bits}\n"));
        }
    }

    let mut recipe = row.path_ids.join("\n");
    recipe.push('\n');

    let artifact = |id: &str, name: &str, bytes: &[u8]| {
        let format = name.rsplit('.').next().unwrap_or("txt");
        write_artifact(root, (id, &format!("{directory}/{name}"), format), bytes)
    };

    let (canonical, seed_bytes) = crate::worker::fixture_snapshot(
        &crate::benchmark::timing::request(item, (1, 0, 0)),
        differentiable,
    )?;

    let inputs = canonical
        .tensors()
        .iter()
        .map(|tensor| {
            let base = canonical
                .bases()
                .iter()
                .find(|base| base.id() == tensor.base_id())
                .expect("snapshot base");
            crate::correctness::report_json::tensor_json(tensor, base)
        })
        .collect::<Result<Vec<_>, _>>()?;

    let names = canonical
        .tensors()
        .iter()
        .filter(|tensor| tensor.leaf_id().is_some())
        .map(|tensor| text(tensor.name()))
        .collect();

    let (order, gradients, seed) = if let Some(bytes) = seed_bytes {
        (1, names, artifact("seed", "seed.bin", &bytes)?)
    } else {
        (0, Vec::new(), JsonValue::Null)
    };

    let canonical_bytes =
        canonical.encode_with(crate::ProtocolLimits::scaled(256 * 1024 * 1024))?;
    artifact("fixture-description", "fixture.txt", fixture.as_bytes())?;

    JsonValue::pairs(&[
        ("case_id", JsonValue::String(row.case_id.clone())),
        ("operation", JsonValue::String(row.operation.clone())),
        ("semantic_version", text("1.0.0")),
        ("profile_id", text(&row.profile)),
        (
            "contract",
            artifact("contract", "contract.txt", contract.as_bytes())?,
        ),
        (
            "fixture",
            artifact("fixture", "fixture.bin", &canonical_bytes)?,
        ),
        (
            "attributes",
            artifact("attributes", "attributes.bin", &row.attributes)?,
        ),
        ("inputs", JsonValue::Array(inputs)),
        ("output_count", number(1)?),
        ("gradient_inputs", JsonValue::Array(gradients)),
        ("seed_fixture", seed),
        ("derivative_order", number(order)?),
        ("scenario", text("benchmark")),
        (
            "obligation_ids",
            JsonValue::Array(vec![JsonValue::String(format!("{}-bench", row.case_id))]),
        ),
        ("required_checks", JsonValue::Array(vec![text("timing")])),
        (
            "mappings",
            JsonValue::Array(vec![JsonValue::pairs(&[
                ("engine_id", text("candidate")),
                ("operation", JsonValue::String(row.operation.clone())),
                ("overload", text("Tensor")),
                ("equivalence", text("direct")),
                (
                    "recipe",
                    artifact("recipe", "recipe.txt", recipe.as_bytes())?,
                ),
            ])?]),
        ),
        (
            "replay",
            JsonValue::String(format!(
                "TS_BENCH_CASES={} train-station-validate benchmark --validated-run source --profile release-cpu --output bench",
                row.case_id
            )),
        ),
    ])
}

pub(super) fn calibration_bytes(
    probe: &ProbeReport,
    hardware: &HardwareProfile,
    budget: String,
) -> Result<Vec<u8>, ValidationError> {
    let mut bytes = Vec::new();
    let core = hardware.core_class().as_str();

    write_json(
        &JsonValue::pairs(&[
            ("core_class", text(core)),
            ("frequency_state", text("unpinned")),
            (
                "pinning",
                JsonValue::String(hardware.pinning().as_str().to_string()),
            ),
            ("clock_source", text("std::time::Instant")),
            ("noise_rule", text(NOISE_RULE)),
            ("budget", JsonValue::String(budget)),
            ("dispatch_floor_ns", float(probe.dispatch_floor_ns)?),
            ("dispatch_floor_selected_path", text(probe.floor_path)),
            (
                "dispatch_floor_selection",
                text(
                    "minimum of predeclared registry path medians; serial one-element eval and address-span fence",
                ),
            ),
            (
                "dispatch_floor_paths",
                JsonValue::Array(
                    probe
                        .floor_paths
                        .iter()
                        .map(|path| {
                            JsonValue::pairs(&[
                                ("operation", text(path.name)),
                                ("median_ns", float(path.median_ns)?),
                                (
                                    "samples_ns",
                                    JsonValue::Array(
                                        path.samples
                                            .iter()
                                            .map(|&sample| float(sample))
                                            .collect::<Result<_, _>>()?,
                                    ),
                                ),
                            ])
                        })
                        .collect::<Result<_, _>>()?,
                ),
            ),
            (
                "dispatch_floor_samples_ns",
                JsonValue::Array(
                    probe
                        .floor_samples
                        .iter()
                        .map(|&sample| float(sample))
                        .collect::<Result<_, _>>()?,
                ),
            ),
            ("repeat_variability", float(probe.variability)?),
            (
                "logical_processors",
                number(u64::from(hardware.logical_processor_count()))?,
            ),
            ("probe_repeats", number(u64::from(probe.repeats))?),
            (
                "bandwidth_samples",
                JsonValue::Array(
                    probe
                        .bandwidth
                        .iter()
                        .map(|band| {
                            JsonValue::pairs(&[
                                ("level", text(band.level)),
                                ("operation", text(band.op)),
                                ("working_set_bytes", number(band.working_set_bytes)?),
                                ("command", JsonValue::String(band.command.clone())),
                                ("median_bytes_per_second", float(band.bytes_per_second)?),
                                (
                                    "samples_bytes_per_second",
                                    JsonValue::Array(
                                        band.samples
                                            .iter()
                                            .map(|&rate| float(rate))
                                            .collect::<Result<_, _>>()?,
                                    ),
                                ),
                                (
                                    "per_cpu_samples",
                                    JsonValue::Array(
                                        band.per_cpu
                                            .iter()
                                            .map(|cpu| {
                                                JsonValue::pairs(&[
                                                    ("cpu_id", number(u64::from(cpu.cpu_id))?),
                                                    (
                                                        "median_bytes_per_second",
                                                        float(cpu.median_bytes_per_second)?,
                                                    ),
                                                    (
                                                        "samples_bytes_per_second",
                                                        JsonValue::Array(
                                                            cpu.samples
                                                                .iter()
                                                                .map(|&rate| float(rate))
                                                                .collect::<Result<_, _>>()?,
                                                        ),
                                                    ),
                                                ])
                                            })
                                            .collect::<Result<_, _>>()?,
                                    ),
                                ),
                            ])
                        })
                        .collect::<Result<_, _>>()?,
                ),
            ),
        ])?,
        &mut bytes,
    )?;

    Ok(bytes)
}
