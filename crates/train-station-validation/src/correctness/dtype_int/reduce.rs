//! Definition-driven integer reduction oracle and fixtures. No production reduction helpers.
use train_station::kernel::{ConfigurationQuery, Kernel, KernelSignature};
use train_station::operation::{Numerics, TensorSpec};
use train_station::runtime::CPU_DEVICE;
use train_station::{ErrorKind, ReduceOptions};

use super::grid;
use super::{Expect, Operand, Scenario};
use crate::contract::libtorch_gaps::libtorch_answers;
use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_int::structural::HOST_DTYPES;
use crate::correctness::dtype_int::values::{boundary, pattern};
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::int_cast::{Mode, numeric, verdict};
use crate::correctness::oracle::int_exact::{IntSpec, Wide};
use crate::correctness::oracle::{ForceConfig, keeps_every_schedule, listed_schedules};

pub(super) fn is_family(family: &str) -> bool {
    matches!(
        family,
        "sum_int" | "sum_dims_int" | "product_int" | "mean_int"
    )
}

/// The dtype the total is wrapped in and published as. A sum or product of Bool and of every
/// integer up to 64 bits is `i64`, as in ATen (`ReduceOps.cpp` promotes them to `kLong`); the mean
/// of an unsigned integer divides the total of its unsigned accumulator (`u64`) and publishes
/// `f32`, so it wraps there.
fn accumulator(dtype: &str, family: &str) -> &'static str {
    match dtype {
        "i128" => "i128",
        "u128" => "u128",
        "bool" | "u8" | "u16" | "u32" | "u64" if family == "mean_int" => "u64",
        _ => "i64",
    }
}

#[allow(clippy::too_many_arguments)]
fn row(family: &str, name: &str, input: Operand, options: ReduceOptions) -> Scenario {
    let dtype = input.dtype();
    let shape = input.view_shape();
    let rank = shape.len();
    let axes: Vec<usize> = if options.dims().is_empty() {
        (0..rank).collect()
    } else {
        options
            .dims()
            .iter()
            .map(|axis| {
                if *axis < 0 {
                    (rank as isize + axis) as usize
                } else {
                    *axis as usize
                }
            })
            .collect()
    };

    let output_shape: Vec<usize> = shape
        .iter()
        .enumerate()
        .filter_map(|(axis, size)| {
            if !axes.contains(&axis) {
                Some(*size)
            } else {
                options.keepdim().then_some(1)
            }
        })
        .collect();

    let result = numeric(accumulator(dtype, family));
    let spec: IntSpec = result.int_spec().unwrap();
    let product = family == "product_int";
    let mut totals = vec![
        if product {
            Wide::from_u128(1)
        } else {
            Wide::ZERO
        };
        shape_numel(&output_shape)
    ];

    let logical = input.logical();
    for (position, element) in logical.iter().enumerate() {
        let coordinates = grid::unravel(position, &shape);
        let output: Vec<usize> = coordinates
            .iter()
            .enumerate()
            .filter_map(|(axis, coordinate)| {
                if !axes.contains(&axis) {
                    Some(*coordinate)
                } else {
                    options.keepdim().then_some(0)
                }
            })
            .collect();

        let index = grid::ravel(&output, &output_shape);
        let value = Wide::from_bytes(element, numeric(dtype).int_spec().unwrap().signed);
        totals[index] = if product {
            totals[index].mul(value)
        } else {
            totals[index].add(value)
        }
        .wrapped(spec);
    }

    let extent: usize = axes.iter().map(|axis| shape[*axis]).product();
    let mut bytes = Vec::new();
    for value in totals {
        let encoding = value.to_bytes(spec);
        if family == "mean_int" {
            let double = verdict(result, numeric("f64"), Mode::Exact, &encoding).unwrap();
            let total = f64::from_le_bytes(double.try_into().unwrap());
            bytes.extend(((total / extent as f64) as f32).to_le_bytes());
        } else {
            bytes.extend(encoding);
        }
    }

    // LibTorch answers `sum` and `prod` for Bool and every integer it has (not `mean`, and no
    // 128-bit dtype), with the dtype and the wrapped total the oracle states.
    let reference =
        family != "mean_int" && libtorch_answers(family.trim_end_matches("_int"), dtype);

    Scenario::new(
        (format!("{dtype}_{name}"), dtype),
        (
            vec![input],
            if family == "sum_int" {
                vec![]
            } else {
                options.encode()
            },
        ),
        (
            Expect::Value {
                shape: output_shape,
                bytes,
            },
            reference,
        ),
    )
}

pub(super) fn family(family: &str) -> Vec<Scenario> {
    let mut rows = Vec::new();
    for dtype in HOST_DTYPES {
        let make = |shape: &[usize], seed| {
            Operand::new(
                "input",
                dtype,
                shape,
                &pattern(dtype, shape_numel(shape), seed),
            )
        };

        for len in [0, 1, 3, 4, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
            rows.push(row(
                family,
                &format!("tail_{len}"),
                make(&[len], 3),
                ReduceOptions::all(),
            ));
        }

        let values = boundary(dtype);
        rows.push(row(
            family,
            "boundaries",
            Operand::new("input", dtype, &[values.len()], &values),
            ReduceOptions::all(),
        ));
        rows.push(row(
            family,
            "offset",
            make(&[17], 4).offset(3),
            ReduceOptions::all(),
        ));
        rows.push(row(
            family,
            "transposed",
            make(&[5, 7], 5).transposed(),
            ReduceOptions::all(),
        ));
        rows.push(row(
            family,
            "expanded",
            make(&[1, 5], 6).expanded(&[4, 5]),
            ReduceOptions::all(),
        ));
        rows.push(row(family, "large", make(&[100_003], 7), ReduceOptions::all()).invariant());
        rows.push(row(family, "scalar", make(&[], 8), ReduceOptions::all()));

        if family == "sum_int" {
            continue;
        }

        for axis in [0isize, 1, -1] {
            for keep in [false, true] {
                let options = ReduceOptions::new([axis], keep);
                rows.push(row(
                    family,
                    &format!("axis_{axis}_keep_{keep}"),
                    make(&[5, 7], 9).transposed(),
                    options,
                ));
            }
        }

        rows.push(row(
            family,
            "multi_axis",
            make(&[3, 2, 5], 10),
            ReduceOptions::new([0isize, 2], true),
        ));
        rows.push(row(
            family,
            "empty_domain",
            make(&[3, 0], 11),
            ReduceOptions::new([1isize], false),
        ));
        rows.push(row(
            family,
            "empty_output",
            make(&[3, 0], 12),
            ReduceOptions::new([0isize], false),
        ));
        rows.push(
            row(
                family,
                "many_rows",
                make(&[256, 1024], 13),
                ReduceOptions::new([1isize], false),
            )
            .invariant(),
        );

        for (name, axes, kind) in [
            ("duplicate", vec![0isize, 0], ErrorKind::Shape),
            ("outside", vec![2isize], ErrorKind::Index),
        ] {
            rows.push(
                Scenario::new(
                    (format!("{dtype}_{name}"), dtype),
                    (
                        vec![make(&[3, 5], 14)],
                        ReduceOptions::new(axes, false).encode(),
                    ),
                    (Expect::Error { kind, index: None }, false),
                )
                .agrees(),
            );
        }
    }

    if family == "mean_int" {
        // Divergence: modular integer mean publishes F32. The pinned refusal applies
        // to value and axis-error fixtures alike; a supported error row would otherwise
        // mask the ReferenceGap of the whole dtype cell in the generated ledger.
        for row in &mut rows {
            row.kind = crate::correctness::ObligationKind::ReferenceGap;
        }
    }

    rows
}

#[allow(clippy::too_many_arguments)]
fn configs<K: Kernel>(
    kernel: K,
    options: &K::Attributes,
    case: &SeedCase,
    name: &str,
) -> Vec<ForceConfig> {
    let inputs = case.fixture.import().unwrap();
    let input = &inputs[0];
    let options_full = if case.attributes.is_empty() {
        ReduceOptions::all()
    } else {
        ReduceOptions::decode(&case.attributes).unwrap()
    };

    let output = if case.family == "mean_int" {
        input.mean_dims(&options_full)
    } else if case.family == "product_int" {
        input.product_dims(&options_full)
    } else if case.family == "sum_int" {
        input.sum()
    } else {
        input.sum_dims(&options_full)
    }
    .unwrap();

    let ins = [TensorSpec::new(
        input.dtype().identity(),
        input.layout(),
        CPU_DEVICE,
    )];
    let outs = [TensorSpec::new(
        output.dtype().identity(),
        output.layout(),
        CPU_DEVICE,
    )];
    let signature = KernelSignature {
        inputs: &ins,
        outputs: &outs,
        numerics: Numerics::STRICT,
    };

    if !kernel.supports(options, signature) {
        return Vec::new();
    }

    let query = ConfigurationQuery::new(
        signature,
        None,
        if cfg!(feature = "parallel") { 4 } else { 1 },
    );

    listed_schedules(&kernel, options, query, keeps_every_schedule)
        .into_iter()
        .map(|schedule| ForceConfig::scheduled(name, "1.0.0", schedule))
        .collect()
}

pub(super) fn force_configs(case: &SeedCase) -> Vec<ForceConfig> {
    let options = if case.attributes.is_empty() {
        ReduceOptions::all()
    } else {
        ReduceOptions::decode(&case.attributes).unwrap()
    };

    let mut configs_all = Vec::new();
    macro_rules! check_typed_add {
        ($kernel:expr, $attributes:expr, $name:literal) => {{
            configs_all.extend(configs($kernel, $attributes, case, $name));
        }};
    }

    match case.family.as_str() {
        "sum_int" => {
            check_typed_add!(
                train_station::kernels::SumIntCpuPortableKernel,
                &(),
                "sum_int_cpu_portable"
            );
            check_typed_add!(
                train_station::kernels::SumIntCpuAvx2Kernel,
                &(),
                "sum_int_cpu_avx2"
            );
        }
        "sum_dims_int" => {
            check_typed_add!(
                train_station::kernels::SumDimsIntCpuPortableKernel,
                &options,
                "sum_dims_int_cpu_portable"
            );
            check_typed_add!(
                train_station::kernels::SumDimsIntCpuAvx2Kernel,
                &options,
                "sum_dims_int_cpu_avx2"
            );
        }
        "product_int" => check_typed_add!(
            train_station::kernels::ProductIntCpuPortableKernel,
            &options,
            "product_int_cpu_portable"
        ),
        _ => {
            check_typed_add!(
                train_station::kernels::MeanIntCpuPortableKernel,
                &options,
                "mean_int_cpu_portable"
            );
            check_typed_add!(
                train_station::kernels::MeanIntCpuAvx2Kernel,
                &options,
                "mean_int_cpu_avx2"
            );
        }
    }

    configs_all
}

#[cfg(test)]
mod tests;
