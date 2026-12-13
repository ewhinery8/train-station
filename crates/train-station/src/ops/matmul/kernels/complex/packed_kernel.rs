//! Packed complex kernel registration and bounded schedule costs.

use crate::dtype::{C64, C64_DTYPE, C128};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, ConfigurationQuery, ConfigurationSet, IsaLane,
    Kernel, KernelCall, KernelConfiguration, KernelFeature, KernelIdentity, KernelOutcome,
    KernelSignature, KernelSpec, PackingChoice, PartitionMode, ResourceRequirements, TailStrategy,
    Traversal, WorkFacts, cap_workers,
};
use crate::ops::{
    matmul::Matmul,
    matmul::kernels::complex::packed::{
        COLUMN_BLOCK, INNER_BLOCK, ROW_BLOCK, ROWS, lane_count, run, scratch_bytes,
    },
    shared::simd::{CpuFeatures, Isa},
};
use crate::runtime::{BuiltinCpuProvider, ProviderIdentity, RuntimeBuilder};

/// Split-panel complex matmul: ISA 0 is scalar, 1 is 128-bit FMA, and 2 is AVX2/FMA.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MatmulComplexPackedCpuKernel<const ISA: u8>;

// SAFETY: the direct kernel proves the layouts and dtype; each ranked job exclusively owns
// its output column block and scratch panels, and all work joins before either lease ends.
unsafe impl<const ISA: u8> Kernel for MatmulComplexPackedCpuKernel<ISA> {
    type Attributes = Matmul;
    const DOMAIN: crate::kernel::KernelDomain = crate::kernel::KernelDomain::Complex;

    fn supports(&self, attributes: &Matmul, signature: KernelSignature<'_>) -> bool {
        let available = match ISA {
            0 => true,
            1 => Isa::Sse.host_available() && CpuFeatures::detect().fma(),
            2 => Isa::Avx2.host_available(),
            _ => false,
        };

        available && super::Cpu::<false>.supports(attributes, signature)
    }

    fn configurations(&self, _: &Matmul, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        configurations(query, ISA)
    }

    fn run(
        &self,
        attributes: &Matmul,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        if call.inputs()[0].spec().dtype == C64_DTYPE.identity() {
            run::<C64, ISA>(&mut call, attributes)?;
        } else {
            run::<C128, ISA>(&mut call, attributes)?;
        }

        Ok(KernelOutcome::Ready)
    }
}

pub(super) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register(
        builder,
        MatmulComplexPackedCpuKernel::<0>,
        ("matmul_complex_packed_cpu", 903),
    )?;
    register(
        builder,
        MatmulComplexPackedCpuKernel::<1>,
        ("matmul_complex_packed_sse", 905),
    )?;
    register(
        builder,
        MatmulComplexPackedCpuKernel::<2>,
        ("matmul_complex_packed_avx2", 906),
    )
}

fn register<const ISA: u8>(
    builder: &mut RuntimeBuilder,
    kernel: MatmulComplexPackedCpuKernel<ISA>,
    (name, priority): (&'static str, i32),
) -> Result<(), TensorError> {
    let identity = KernelIdentity {
        name,
        version: "1.0.0",
    };
    // The 128-bit body uses FMA3 too: SSE2 multiply/add would change the frozen chain.
    let features: &[KernelFeature] = if ISA == 0 {
        &[]
    } else {
        &[KernelFeature::new("fma")]
    };
    builder.register_kernel_with_features(
        KernelSpec {
            operation: crate::ops::matmul::MATMUL,
            identity,
            priority,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        kernel,
        features,
    )
}

fn work_facts(query: ConfigurationQuery<'_>, isa: u8) -> WorkFacts {
    let signature = query.signature();
    let output = signature.outputs[0].layout;
    let axes = crate::ops::matmul::axes::normalized_axes(
        signature.inputs[0].shape(),
        signature.inputs[1].shape(),
    );
    let prefix = axes.left_batch.len().max(axes.right_batch.len());
    let batches = output.shape()[..prefix]
        .iter()
        .fold(1u64, |total, &size| total.saturating_mul(size as u64));
    let (rows, columns, inner, width) = (
        axes.rows as u64,
        axes.n as u64,
        axes.k as u64,
        output.element_stride() as u64,
    );
    let lanes = match isa {
        0 => IsaLane::Scalar,
        1 => IsaLane::Sse,
        _ => IsaLane::Avx2,
    }
    .lanes(width as usize) as u64;
    let outputs = batches.saturating_mul(rows).saturating_mul(columns);
    let flops = outputs.saturating_mul(inner).saturating_mul(8);

    if outputs == 0 {
        return WorkFacts::analytical(
            (0, 0, 0, 0),
            (width as u16, lanes as u16, lanes as u16),
            false,
        );
    }

    let logical = width.saturating_mul(batches).saturating_mul(
        rows.saturating_mul(inner)
            .saturating_add(inner.saturating_mul(columns))
            .saturating_add(rows.saturating_mul(columns)),
    );
    let packing = rows
        .saturating_mul(inner)
        .saturating_mul(columns.div_ceil(COLUMN_BLOCK as u64))
        .saturating_add(inner.saturating_mul(columns))
        .saturating_mul(2);
    let full_columns = columns / lanes * lanes;
    let tail_columns = columns % lanes;
    let loads = rows
        .saturating_mul(inner)
        .saturating_mul((columns / lanes).saturating_add(tail_columns))
        .saturating_add(
            inner.saturating_mul(
                full_columns
                    .saturating_mul(if isa == 0 {
                        rows
                    } else {
                        rows.div_ceil(ROWS as u64)
                    })
                    .saturating_add(tail_columns.saturating_mul(rows)),
            ),
        );
    let stores = rows.saturating_mul(columns).saturating_mul(
        inner
            .div_ceil(INNER_BLOCK as u64)
            .saturating_mul(2)
            .saturating_sub(1)
            .max(1),
    );
    let issued = width
        .saturating_mul(batches)
        .saturating_mul(packing.saturating_add(loads).saturating_add(stores));
    let cache = if inner == 0 {
        0
    } else {
        scratch_bytes(width as usize, 1) as u64
    };

    WorkFacts::analytical(
        (flops, logical, issued, cache),
        (width as u16, lanes as u16, lanes as u16),
        false,
    )
}

fn configurations(query: ConfigurationQuery<'_>, isa: u8) -> ConfigurationSet {
    let work = work_facts(query, isa);
    let lanes = lane_count(isa, usize::from(work.dtype_bytes())) as u16;
    let names = match isa {
        0 => [
            "serial-complex-packed-scalar",
            "team2-complex-packed-scalar",
            "team4-complex-packed-scalar",
        ],
        1 => [
            "serial-complex-packed-sse",
            "team2-complex-packed-sse",
            "team4-complex-packed-sse",
        ],
        _ => [
            "serial-complex-packed-avx2",
            "team2-complex-packed-avx2",
            "team4-complex-packed-avx2",
        ],
    };
    let mut set = ConfigurationSet::EMPTY;

    for (workers, name) in [1, 2, 4].into_iter().zip(names) {
        if workers > cap_workers(query) {
            continue;
        }

        let scratch = work.cache_bytes().saturating_mul(u64::from(workers));
        let config = KernelConfiguration::try_new(ConfigurationParts {
            identity: ConfigurationIdentity::new(name, "1.0.0"),
            resources: ResourceRequirements::new(workers).with_scratch(scratch, false),
            isa: match isa {
                0 => IsaLane::Scalar,
                1 => IsaLane::Sse,
                _ => IsaLane::Avx2,
            },
            tail: TailStrategy::SmallerEdgeTile,
            packing: PackingChoice::PrivatePanel,
            traversal: Traversal::MatmulMnk,
            replay: false,
            tiles: (ROW_BLOCK as u16, COLUMN_BLOCK as u16, INNER_BLOCK as u16),
            mr: ROWS as u16,
            nr: lanes,
            partition: PartitionMode::Static,
            work,
        })
        .expect("fixed complex packed configuration");
        // Packed schedules are selected only by an explicit configuration; automatic selection is unchanged.
        let _ = set.push(config.for_force());
    }

    set
}
