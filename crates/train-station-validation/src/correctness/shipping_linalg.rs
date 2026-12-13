//! Matrix product and linear-layer rows of the shipped F32 CPU ledger.

use super::LedgerRow;
use crate::correctness::seed_shapes::MATMUL_BENCHMARK_SHAPES;
use crate::correctness::shipping::{
    DISPATCH_CHECKS, ERROR_CHECKS, FORWARD_CHECKS, VJP_CHECKS, VJP_FD_CHECKS, supported,
};

pub(super) fn push_matmul(rows: &mut Vec<LedgerRow>) {
    let path = "matmul_cpu_scalar";

    rows.extend(matmul_benchmark_rows());

    for scenario in [
        "shape_heap_rank",
        "shape_expanded_leaf",
        "shape_empty_batch",
        "shape_huge_empty",
    ] {
        rows.push(supported(("matmul", 0, path, scenario), FORWARD_CHECKS));
        rows.push(supported(("matmul", 1, path, scenario), VJP_CHECKS));
    }

    for scenario in ["left_only", "right_only"] {
        rows.push(supported(("matmul", 1, path, scenario), VJP_CHECKS));
    }

    for scenario in [
        "dot",
        "matvec",
        "gemm",
        "batched_broadcast",
        "empty_contract",
        "rect_tile",
        "n16_tile",
        "batched_rhs_broadcast_k257_grad",
    ] {
        rows.push(supported(("matmul", 0, path, scenario), FORWARD_CHECKS));
    }

    rows.push(supported(
        ("matmul", 1, path, "batched_rhs_broadcast_k257_grad"),
        VJP_CHECKS,
    ));
    rows.push(supported(
        ("matmul", 0, path, "invalid_rank0"),
        ERROR_CHECKS,
    ));
    rows.push(supported(("matmul", 1, path, "gemm"), VJP_FD_CHECKS));
    rows.push(supported(("matmul", 0, path, "automatic"), DISPATCH_CHECKS));
}

pub(super) fn matmul_benchmark_rows() -> impl Iterator<Item = LedgerRow> {
    MATMUL_BENCHMARK_SHAPES.iter().map(|(scenario, _)| {
        supported(("matmul", 0, "matmul_cpu_scalar", scenario), FORWARD_CHECKS)
    })
}

pub(super) fn push_bmm(rows: &mut Vec<LedgerRow>) {
    let path = "bmm_cpu_scalar";

    for scenario in [
        "rectangular",
        "empty_batch",
        "empty_k",
        "tile_below",
        "tile_exact",
        "tile_above",
        "strided",
        "shared",
    ] {
        rows.push(supported(("bmm", 0, path, scenario), FORWARD_CHECKS));
    }

    rows.push(supported(("bmm", 1, path, "rectangular"), VJP_FD_CHECKS));
    for scenario in ["left_only", "right_only", "empty_k", "strided", "shared"] {
        rows.push(supported(("bmm", 1, path, scenario), VJP_CHECKS));
    }

    for scenario in ["unequal_batch", "rank"] {
        rows.push(supported(("bmm", 0, path, scenario), ERROR_CHECKS));
    }

    rows.push(supported(("bmm", 0, path, "automatic"), DISPATCH_CHECKS));
}

pub(super) fn push_linear(rows: &mut Vec<LedgerRow>) {
    let path = "linear_cpu_scalar";

    for scenario in [
        "matrix",
        "matrix_bias",
        "scalar_bias",
        "vector_weight",
        "scalar_out",
        "features",
        "empty_batch",
        "empty_k",
        "tile_below",
        "tile_exact",
        "tile_above",
        "strided_weight",
        "strided_input",
        "shared",
    ] {
        rows.push(supported(("linear", 0, path, scenario), FORWARD_CHECKS));
    }

    for scenario in ["matrix", "matrix_bias"] {
        rows.push(supported(("linear", 1, path, scenario), VJP_FD_CHECKS));
    }

    for scenario in [
        "scalar_bias",
        "vector_weight",
        "scalar_out",
        "features",
        "empty_k",
        "input_only",
        "weight_only",
        "bias_only",
        "strided_weight",
        "strided_input",
        "shared",
    ] {
        rows.push(supported(("linear", 1, path, scenario), VJP_CHECKS));
    }

    for scenario in ["batched_weight", "bad_bias"] {
        rows.push(supported(("linear", 0, path, scenario), ERROR_CHECKS));
    }

    rows.push(supported(("linear", 0, path, "automatic"), DISPATCH_CHECKS));
}
