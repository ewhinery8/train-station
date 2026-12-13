//! Complex live-layout contractions reuse the geometry walker without whole-image packs.

use super::gemm::Pointer;
use super::pack::{Bias, Cursor, Kind, Operand, Task, dimensions, output_indices};
use crate::TensorError;
use crate::dtype::{C64, C128, Complex, DtypeIdentity};
use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, ConfigurationQuery, ConfigurationSet, IsaLane,
    KernelCall, KernelConfiguration, PackingChoice, PartitionMode, ResourceRequirements,
    TailStrategy, Traversal, WorkFacts, cap_workers, signature_access,
};
use crate::ops::{conv::element::Element, conv::shape::Geometry, matmul::GemmElement};

const ROWS: usize = 2;
const COLUMNS: usize = 4;

#[inline]
pub(in crate::ops::conv) fn is_complex(dtype: Option<DtypeIdentity>) -> bool {
    matches!(dtype, Some(dtype) if dtype == crate::C64_DTYPE.identity() || dtype == crate::C128_DTYPE.identity())
}

pub(in crate::ops::conv) fn configurations(
    (geometry, kind, bias): (Geometry, Kind, bool),
    query: ConfigurationQuery<'_>,
) -> ConfigurationSet {
    let (rows, columns, depth) = dimensions(geometry, kind);
    let jobs = geometry.groups * rows.div_ceil(ROWS) * columns.div_ceil(COLUMNS);
    let signature = query.signature();
    let bytes = signature.inputs[0].layout.element_stride() as u64;
    let (logical, cache, _) = signature_access(signature);
    let issued = (geometry.groups as u64)
        .saturating_mul(rows as u64)
        .saturating_mul(columns as u64)
        .saturating_mul((depth as u64).saturating_mul(2) + 1 + u64::from(bias))
        .saturating_mul(bytes);
    let limit = cap_workers(query)
        .min(jobs.min(u32::MAX as usize) as u32)
        .max(1);

    let mut result = ConfigurationSet::EMPTY;
    for workers in [1, 2, 4].into_iter().filter(|workers| *workers <= limit) {
        let name = match workers {
            1 => "conv-complex-serial",
            2 => "conv-complex-team2",
            _ => "conv-complex-team4",
        };

        let configuration = KernelConfiguration::try_new(ConfigurationParts {
            identity: ConfigurationIdentity::new(name, "1.0.0"),
            resources: ResourceRequirements::new(workers),
            isa: IsaLane::Scalar,
            tail: TailStrategy::ScalarCleanup,
            packing: PackingChoice::Direct,
            traversal: Traversal::StridedDirect,
            replay: true,
            tiles: (ROWS as u16, COLUMNS as u16, 0),
            mr: ROWS as u16,
            nr: COLUMNS as u16,
            partition: PartitionMode::Static,
            work: WorkFacts::analytical(
                (
                    (geometry.groups as u64)
                        .saturating_mul(rows as u64)
                        .saturating_mul(columns as u64)
                        .saturating_mul(
                            (depth as u64).saturating_mul(12) + 10 + 3 * u64::from(bias),
                        ),
                    logical,
                    issued,
                    cache,
                ),
                (bytes as u16, 1, 1),
                false,
            ),
        })
        .expect("fixed complex convolution schedule");

        let configuration = if workers > 1 && issued < 64 * 1024 * u64::from(workers) {
            configuration.for_force()
        } else {
            configuration
        };

        let _ = result.push(configuration);
    }

    result
}

fn execute<const D: usize>(
    geometry: (Geometry, Kind, bool),
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError> {
    if call.inputs()[0].spec().dtype == crate::C64_DTYPE.identity() {
        run::<C64, D>(geometry, call)
    } else {
        run::<C128, D>(geometry, call)
    }
}

fn run<C: Complex + Element<Accumulator = C>, const D: usize>(
    (geometry, kind, bias): (Geometry, Kind, bool),
    call: &mut KernelCall<'_>,
) -> Result<(), TensorError>
where
    C::Real: Component,
{
    let task = Task::<C> {
        geometry,
        kind,
        left: Operand::new::<D>(call.inputs()[0], false),
        right: Operand::new::<D>(call.inputs()[1], kind != Kind::Weight),
        bias: bias.then(|| Bias::new(call.inputs()[2])),
    };
    let output = Pointer(call.outputs()[0].as_mut_ptr());
    let (rows, columns, depth) = task.dimensions();
    let column_tiles = columns.div_ceil(COLUMNS);
    let tiles = rows.div_ceil(ROWS) * column_tiles;
    let workers = call
        .configuration()
        .map_or(1, |config| config.workers().max(1) as usize);

    call.run_ranked(workers, |rank| {
        for job in (rank..geometry.groups * tiles).step_by(workers) {
            let group = job / tiles;
            let row = job % tiles / column_tiles * ROWS;
            let column = job % column_tiles * COLUMNS;
            let height = (rows - row).min(ROWS);
            let width = (columns - column).min(COLUMNS);
            let mut sums = [Gauss::<C::Real>::zero(); ROWS * COLUMNS];
            let mut inner = Cursor::new(0, task.k_shape());

            for _ in 0..depth {
                let mut right = [<C as Complex>::ZERO; COLUMNS];
                for (lane, value) in right.iter_mut().enumerate().take(width) {
                    *value = task.right_value(group, (inner.index, column + lane));
                }
                let mut position = Cursor::new(row, task.row_shape());
                for lane in 0..height {
                    if kind == Kind::Input
                        && task
                            .input_point(group, (position.index, inner.index))
                            .is_none()
                    {
                        position.advance();
                        continue;
                    }
                    let left = task.left_value(group, (position.index, inner.index));
                    for (channel, &right) in right.iter().enumerate().take(width) {
                        sums[lane * COLUMNS + channel].add(kind, (left, right));
                    }
                    position.advance();
                }
                inner.advance();
            }

            for lane in 0..height {
                let (base, stride) = output_indices((geometry, kind), group, row + lane);
                for channel in 0..width {
                    let bias = task
                        .bias
                        .map(|bias| bias.read(group * columns + column + channel));
                    let value = sums[lane * COLUMNS + channel].finish(kind, bias);
                    store(output, base + (column + channel) * stride, value);
                }
            }
        }
    })
}

trait Component:
    GemmElement
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Neg<Output = Self>
{
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
}
impl Component for f32 {
    #[inline]
    fn from_f64(value: f64) -> Self {
        value as Self
    }
    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}
impl Component for f64 {
    #[inline]
    fn from_f64(value: f64) -> Self {
        value
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
}

/// Three real chains preserve the native composite's overflow and nonfinite propagation.
#[derive(Clone, Copy)]
struct Gauss<F: Component> {
    real: F,
    imaginary: F,
    combined: F,
}
impl<F: Component> Gauss<F> {
    #[inline]
    fn zero() -> Self {
        Self {
            real: F::ZERO,
            imaginary: F::ZERO,
            combined: F::ZERO,
        }
    }

    #[inline]
    fn add<C: Complex<Real = F>>(&mut self, kind: Kind, factors: (C, C)) {
        let (left, right) = factors;
        let (left_real, left_imaginary) = left.parts();
        let (right_real, right_imaginary) = right.parts();
        let (left_real, left_imaginary) = (F::from_f64(left_real), F::from_f64(left_imaginary));
        let (right_real, right_imaginary) = (F::from_f64(right_real), F::from_f64(right_imaginary));

        let terms = match kind {
            Kind::Forward => [
                (left_real, right_real),
                (left_imaginary, right_imaginary),
                (left_real + left_imaginary, right_real + right_imaginary),
            ],
            Kind::Input => {
                let combined = F::from_f64(left.fused_product(C::from_parts(0.0, -1.0)).parts().0);
                [
                    (left_real - combined, right_real),
                    (-left_real - combined, right_imaginary),
                    (combined, right_real + right_imaginary),
                ]
            }
            Kind::Weight => {
                let combined = F::from_f64(right.fused_product(C::from_parts(0.0, -1.0)).parts().0);
                [
                    (left_real, right_real - combined),
                    (left_imaginary, -right_real - combined),
                    (left_real + left_imaginary, combined),
                ]
            }
        };

        self.real = terms[0].0.mul_add(terms[0].1, self.real);
        self.imaginary = terms[1].0.mul_add(terms[1].1, self.imaginary);
        self.combined = terms[2].0.mul_add(terms[2].1, self.combined);
    }

    #[inline]
    fn finish<C: Complex<Real = F>>(mut self, kind: Kind, bias: Option<C>) -> C {
        if kind != Kind::Forward {
            return C::from_parts(
                (self.real + self.combined).to_f64(),
                (self.imaginary + self.combined).to_f64(),
            );
        }

        if let Some(bias) = bias {
            let (real, imaginary) = bias.parts();
            self.real = self.real + F::from_f64(real);
            self.combined = self.combined + (F::from_f64(real) + F::from_f64(imaginary));
        }

        let real = self.real - self.imaginary;
        let imaginary = (self.combined - self.real) - self.imaginary;
        C::from_parts(real.to_f64(), 0.0)
            + C::from_parts(0.0, 1.0) * C::from_parts(imaginary.to_f64(), 0.0)
    }
}

#[inline]
fn store<C: Complex>(output: Pointer, index: usize, value: C) {
    // SAFETY: the tile driver owns this in-bounds output element until the rank joins.
    unsafe { output.0.cast::<C>().add(index).write(value) };
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct ForwardKernel<const D: usize>;
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct GradientKernel<const D: usize>;

// SAFETY: the shared signature proves complex CPU spans and exclusive output geometry.
unsafe impl<const D: usize> crate::kernel::Kernel for ForwardKernel<D> {
    type Attributes = crate::ops::conv::Conv<D>;
    const DOMAIN: crate::kernel::KernelDomain = crate::kernel::KernelDomain::Complex;

    fn supports(
        &self,
        attributes: &Self::Attributes,
        signature: crate::kernel::KernelSignature<'_>,
    ) -> bool {
        is_complex(signature.inputs.first().map(|input| input.dtype))
            && super::cpu::signature::<D>(
                (
                    attributes.geometry,
                    Kind::Forward,
                    2 + usize::from(attributes.bias),
                ),
                signature,
            )
    }

    fn configurations(
        &self,
        attributes: &Self::Attributes,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        configurations((attributes.geometry, Kind::Forward, attributes.bias), query)
    }

    fn run(
        &self,
        attributes: &Self::Attributes,
        mut call: KernelCall<'_>,
    ) -> Result<crate::kernel::KernelOutcome, TensorError> {
        execute::<D>(
            (attributes.geometry, Kind::Forward, attributes.bias),
            &mut call,
        )?;
        Ok(crate::kernel::KernelOutcome::Ready)
    }
}

// SAFETY: the shared adjoint signature proves the opposite primal and cotangent spans.
unsafe impl<const D: usize> crate::kernel::Kernel for GradientKernel<D> {
    type Attributes = crate::ops::conv::backward::ConvGradient<D>;
    const DOMAIN: crate::kernel::KernelDomain = crate::kernel::KernelDomain::Complex;

    fn supports(
        &self,
        attributes: &Self::Attributes,
        signature: crate::kernel::KernelSignature<'_>,
    ) -> bool {
        is_complex(signature.inputs.first().map(|input| input.dtype))
            && super::cpu::signature::<D>((attributes.geometry, attributes.kind, 2), signature)
    }

    fn configurations(
        &self,
        attributes: &Self::Attributes,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        configurations((attributes.geometry, attributes.kind, false), query)
    }

    fn run(
        &self,
        attributes: &Self::Attributes,
        mut call: KernelCall<'_>,
    ) -> Result<crate::kernel::KernelOutcome, TensorError> {
        execute::<D>((attributes.geometry, attributes.kind, false), &mut call)?;
        Ok(crate::kernel::KernelOutcome::Ready)
    }
}

pub(in crate::ops::conv) fn install<const D: usize>(
    builder: &mut crate::RuntimeBuilder,
) -> Result<(), TensorError> {
    let spec = |gradient| crate::kernel::KernelSpec {
        operation: super::cpu::identity::<D>(gradient),
        identity: crate::kernel::KernelIdentity {
            name: match (D, gradient) {
                (1, false) => "conv1d_complex_cpu_scalar",
                (1, true) => "conv1d_complex_adjoint_cpu_scalar",
                (2, false) => "conv2d_complex_cpu_scalar",
                _ => "conv2d_complex_adjoint_cpu_scalar",
            },
            version: "1.0.0",
        },
        priority: crate::kernel::DEFAULT_KERNEL_PRIORITY - 1,
        provider: crate::runtime::ProviderIdentity::of::<crate::runtime::BuiltinCpuProvider>(
            "1.0.0",
        ),
    };

    builder.register_kernel(spec(false), ForwardKernel::<D>)?;
    builder.register_kernel(spec(true), GradientKernel::<D>)
}

pub(in crate::ops::conv) fn bias<const D: usize>(
    seed: &crate::Tensor,
    channels: usize,
) -> Result<crate::Tensor, TensorError> {
    if seed.dtype().identity() == crate::C64_DTYPE.identity() {
        bias_typed::<C64, D>(seed, channels)
    } else {
        bias_typed::<C128, D>(seed, channels)
    }
}

fn bias_typed<C: Complex, const D: usize>(
    seed: &crate::Tensor,
    channels: usize,
) -> Result<crate::Tensor, TensorError> {
    use crate::ops::{
        shared::adjoint::schedule::{RowWork, checkout_for, for_rows, publish_checked},
        shared::span::ReadSpan,
    };

    let runtime = seed.value().runtime();
    let lease = crate::execution::Value::realize(seed.value())?;
    let source = ReadSpan::<C>::new(lease.as_ptr(), seed.layout());
    let mut checked = checkout_for::<C>(runtime, &[channels], seed.value().dtype())?;
    let output = Pointer(checked.allocation.as_mut_ptr());
    let count = if seed.numel() == 0 {
        0
    } else {
        seed.numel() / channels
    };
    let spatial: usize = seed.shape()[seed.rank() - D..].iter().product();

    for_rows(
        RowWork {
            runtime,
            jobs: channels,
            elements: seed.numel(),
            bytes: (seed.numel() as u64).saturating_mul(size_of::<C>() as u64),
            flops_per_element: 2,
            kernel_name: "conv_bias_complex_cpu_scalar",
        },
        |channel| {
            let total = C::reduce(count, |index| {
                source.get((index / spatial * channels + channel) * spatial + index % spatial)
            });
            store(output, channel, total);
        },
    )?;

    Ok(publish_checked(runtime, checked))
}
