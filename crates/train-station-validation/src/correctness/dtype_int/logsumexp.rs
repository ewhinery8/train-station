//! Integer-to-F32 promotion followed by the existing independent logsumexp accuracy oracle.

use train_station::ReduceOptions;
use train_station::kernel::{ConfigurationQuery, Kernel, KernelSignature};
use train_station::operation::{Numerics, TensorSpec};
use train_station::runtime::CPU_DEVICE;

use crate::correctness::dtype_int::structural::HOST_DTYPES;
use crate::correctness::dtype_int::values::{boundary, pattern};
use crate::correctness::dtype_int::{Expect, Operand, Scenario, promoted};
use crate::correctness::oracle::{
    ForceConfig, OracleStatus, evaluate_forward, keeps_every_schedule, listed_schedules,
    score_forward,
};
use crate::correctness::{CheckStatus, ObligationKind, SeedCase};
use crate::worker::EncodedTensor;

fn row(name: &str, input: Operand, options: ReduceOptions) -> Scenario {
    let dtype = input.dtype();
    let shape = input.view_shape();
    let rank = shape.len();

    let axes: Vec<usize> = if options.dims().is_empty() {
        (0..rank).collect()
    } else {
        options
            .dims()
            .iter()
            .map(|axis| axis.rem_euclid(rank.max(1) as isize) as usize)
            .collect()
    };
    let output_shape = shape
        .iter()
        .enumerate()
        .filter_map(|(axis, &extent)| {
            if axes.contains(&axis) {
                options.keepdim().then_some(1)
            } else {
                Some(extent)
            }
        })
        .collect();

    let attributes = options.encode();
    let oracle = evaluate_forward(
        "logsumexp",
        &[promoted::converted(&input)],
        &[shape],
        &attributes,
    )
    .expect("logsumexp oracle");
    let bytes = oracle
        .values
        .iter()
        .flat_map(|value| (*value as f32).to_le_bytes())
        .collect();

    let mut scenario = Scenario::new(
        (format!("{dtype}_{name}"), dtype),
        (vec![input], attributes),
        (
            Expect::Value {
                shape: output_shape,
                bytes,
            },
            !matches!(dtype, "i128" | "u128"),
        ),
    )
    .float_result(4)
    .invariant();

    if matches!(dtype, "i128" | "u128") {
        scenario.kind = ObligationKind::ReferenceGap;
    }

    scenario
}

pub(super) fn scenarios() -> Vec<Scenario> {
    let mut rows = Vec::new();
    for dtype in HOST_DTYPES {
        let make = |shape: &[usize]| {
            Operand::new(
                "input",
                dtype,
                shape,
                &pattern(dtype, shape.iter().product(), 3),
            )
        };

        for count in [0, 1, 3, 15, 17, 63, 65, 1025] {
            rows.push(row(
                &format!("tail_{count}"),
                make(&[count]),
                ReduceOptions::all(),
            ));
        }

        let edges = boundary(dtype);
        rows.push(row(
            "boundary",
            Operand::new("input", dtype, &[edges.len()], &edges),
            ReduceOptions::all(),
        ));
        rows.push(row("scalar", make(&[]), ReduceOptions::all()));
        rows.push(row(
            "zero_scalar",
            Operand::new(
                "input",
                dtype,
                &[],
                &[vec![0; crate::fixture::width_of_name(dtype)]],
            ),
            ReduceOptions::all(),
        ));
        rows.push(row("offset", make(&[17]).offset(3), ReduceOptions::all()));
        rows.push(row(
            "transposed",
            make(&[3, 5]).transposed(),
            ReduceOptions::new([1], false),
        ));
        rows.push(row(
            "expanded",
            make(&[1, 5]).expanded(&[4, 5]),
            ReduceOptions::new([0], true),
        ));
        rows.push(row(
            "multi_axis",
            make(&[3, 2, 5]),
            ReduceOptions::new([-1, 0], true),
        ));
        rows.push(row(
            "empty_domain",
            make(&[3, 0]),
            ReduceOptions::new([1], false),
        ));
        rows.push(row(
            "empty_output",
            make(&[0, 3]),
            ReduceOptions::new([1], false),
        ));
    }

    rows
}

pub(in crate::correctness) fn accuracy(
    case: &SeedCase,
    output: &EncodedTensor,
) -> (CheckStatus, Option<String>) {
    let scenario = super::scenarios("logsumexp_int")
        .into_iter()
        .find(|scenario| scenario.name == case.scenario)
        .expect("known logsumexp scenario");
    let Expect::Value { shape, bytes } = &scenario.expect else {
        unreachable!()
    };

    let wanted_shape: Vec<u64> = shape.iter().map(|&extent| extent as u64).collect();
    if output.shape() != wanted_shape || output.bytes().len() != bytes.len() {
        return (
            CheckStatus::Fail,
            Some("promoted logsumexp structure mismatch".to_string()),
        );
    }

    let input = &scenario.operands[0];
    let actual: Vec<f32> = output
        .bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect();

    if actual
        .iter()
        .zip(bytes.as_chunks::<4>().0)
        .any(|(&actual, expected)| {
            let expected = f32::from_le_bytes(*expected);
            actual == 0.0 && expected == 0.0 && actual.to_bits() != expected.to_bits()
        })
    {
        return (
            CheckStatus::Fail,
            Some("promoted logsumexp zero sign mismatch".to_string()),
        );
    }

    let report = score_forward(
        "logsumexp",
        &[promoted::converted(input)],
        &[input.view_shape()],
        &scenario.attributes,
        &actual,
        None,
    );
    let status = match report.status() {
        OracleStatus::Pass => CheckStatus::Pass,
        OracleStatus::Fail => CheckStatus::Fail,
        OracleStatus::Inconclusive => CheckStatus::Inconclusive,
    };

    (status, report.reason().map(str::to_string))
}

fn configs<K: Kernel<Attributes = ReduceOptions>>(
    kernel: K,
    case: &SeedCase,
    name: &str,
) -> Vec<ForceConfig> {
    let inputs = case.fixture.import().unwrap();
    let input = &inputs[0];
    let options = ReduceOptions::decode(&case.attributes).unwrap();
    let output = input.logsumexp_dims(&options).unwrap();

    let inputs = [TensorSpec::new(
        input.dtype().identity(),
        input.layout(),
        CPU_DEVICE,
    )];
    let outputs = [TensorSpec::new(
        output.dtype().identity(),
        output.layout(),
        CPU_DEVICE,
    )];

    let signature = KernelSignature {
        inputs: &inputs,
        outputs: &outputs,
        numerics: Numerics::STRICT,
    };

    if !kernel.supports(&options, signature) {
        return Vec::new();
    }
    let limit = if cfg!(feature = "parallel") { 4 } else { 1 };

    listed_schedules(
        &kernel,
        &options,
        ConfigurationQuery::new(signature, None, limit),
        keeps_every_schedule,
    )
    .into_iter()
    .map(|schedule| ForceConfig::scheduled(name, "1.0.0", schedule))
    .collect()
}

pub(super) fn force_configs(case: &SeedCase) -> Vec<ForceConfig> {
    let mut configurations = configs(
        train_station::kernels::LogSumExpCpuScalarKernel,
        case,
        "logsumexp_cpu_scalar",
    );

    for (feature, name, lane) in [
        ("sse2", "logsumexp_cpu_sse", 0),
        ("avx2", "logsumexp_cpu_avx2", 1),
        ("avx512f", "logsumexp_cpu_avx512", 2),
    ] {
        if !crate::correctness::cases_catalog::host_has_feature(Some(feature)) {
            configurations.push(ForceConfig::path(name, "1.0.0", false));
            continue;
        }

        configurations.extend(match lane {
            0 => configs(train_station::kernels::LogSumExpCpuSseKernel, case, name),
            1 => configs(train_station::kernels::LogSumExpCpuAvx2Kernel, case, name),
            _ => configs(train_station::kernels::LogSumExpCpuAvx512Kernel, case, name),
        });
    }

    configurations
}

#[cfg(test)]
mod tests;
