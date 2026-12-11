//! Out-of-place product along named axes. Matches `torch.prod` for one axis or a full reduce.
//!
//! A multi-axis product is one canonical tree over the reduced subspace. ATen has
//! no multi-axis `prod`; the reference flattens those axes and calls `prod` there.

use crate::dtype::{F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{Differentiation, SaveRequirements, SaveSet, SavedValue};
use crate::layout::Layout;
use crate::operation::{
    FailureBehavior, InferredOutputs, Operation, OperationIdentity, OperationKey, TensorSpec,
};
use crate::ops::shared::attr_unary::UnaryAttrNames;
use crate::ops::shared::reduction::family::{
    first_cotangent, install_reduction, reduced_output, single_f32_cpu_input,
};
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

mod backward;

pub use kernels::complex::ProductComplexCpuKernel;
pub(crate) mod tree;

pub use kernels::cpu::{
    ProductCpuAvx2Kernel, ProductCpuAvx512Kernel, ProductCpuScalarKernel, ProductCpuSseKernel,
};

/// Product along the axes in [`ReduceOptions`] (`torch.prod`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Product {
    options: ReduceOptions,
}

const PRODUCT: OperationIdentity = OperationIdentity {
    name: "product",
    version: "1.0.0",
};

impl Product {
    #[inline]
    /// The product reduction with the axes, keep-dimension flag and dtype in `options`.
    pub fn new(options: ReduceOptions) -> Self {
        Self { options }
    }

    #[inline]
    /// The options this operation was built with.
    pub const fn options(&self) -> &ReduceOptions {
        &self.options
    }
}

impl Operation for Product {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ReduceOptions;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        &self.options
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        if let Some(dtype) = attributes.dtype() {
            let request = crate::ops::sum::kernels::dtyped::Request::new(attributes, dtype, 0.0);
            return crate::ops::sum::kernels::dtyped::infer::<
                { crate::ops::sum::kernels::dtyped::PRODUCT },
            >(&request, inputs);
        }

        if let [input] = inputs
            && crate::ops::shared::complex::dtype(input.dtype).is_some()
        {
            return crate::ops::mean::kernels::complex::infer(input, attributes);
        }

        if let [input] = inputs
            && let Some(dtype) = crate::ops::shared::half_reduce::result_dtype(input.dtype)
        {
            return crate::ops::shared::half_reduce::infer_output(
                input, attributes, dtype, "product",
            );
        }

        if let [input] = inputs
            && input.dtype == F64_DTYPE.identity()
        {
            if input.device != CPU_DEVICE {
                return Err(TensorError::new(ErrorKind::Device, "product requires cpu"));
            }
            let plan = Reduction::prepare(input.shape(), attributes)?;
            return reduced_output(&plan, &F64_DTYPE);
        }

        if let [input] = inputs
            && input.dtype != F32_DTYPE.identity()
        {
            return crate::ops::shared::int::reduce::infer(input, attributes, false);
        }

        let input = single_f32_cpu_input(inputs, "product")?;
        let plan = Reduction::prepare(input.shape(), attributes)?;
        reduced_output(&plan, &F32_DTYPE)
    }

    fn key(attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new(attributes.encode()))
    }
}

impl Differentiation for Product {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(1);

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        if let Some(dtype) = attributes.dtype() {
            let request = crate::ops::sum::kernels::dtyped::Request::new(attributes, dtype, 0.0);
            return crate::ops::sum::backward::dtype::vjp::<
                { crate::ops::sum::kernels::dtyped::PRODUCT },
            >(&request, saved, cotangents);
        }

        if saved[0].dtype() == F64_DTYPE.identity() {
            let request = crate::ops::sum::kernels::dtyped::Request::new(
                attributes,
                F64_DTYPE.identity(),
                0.0,
            );
            return crate::ops::sum::backward::dtype::vjp::<
                { crate::ops::sum::kernels::dtyped::PRODUCT },
            >(&request, saved, cotangents);
        }

        let cotangent = first_cotangent(cotangents, "product")?;
        let input = saved[0].tensor()?;
        backward::product_vjp(cotangent, &input, attributes).map(|grad| vec![grad])
    }
}

pub(crate) fn install_product(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_reduction::<Product>(
        builder,
        PRODUCT,
        crate::ops::shared::predicate::NUMERIC_DTYPES,
        UnaryAttrNames {
            scalar: "product_cpu_scalar",
            sse: "product_cpu_sse",
            avx2: "product_cpu_avx2",
            avx512: "product_cpu_avx512",
            version: "1.0.0",
        },
        (
            kernels::cpu::ProductCpuScalarKernel,
            kernels::cpu::ProductCpuSseKernel,
            kernels::cpu::ProductCpuAvx2Kernel,
            kernels::cpu::ProductCpuAvx512Kernel,
        ),
    )?;

    crate::ops::sum::kernels::dtyped::install_options::<
        _,
        { crate::ops::sum::kernels::dtyped::PRODUCT },
    >(
        builder,
        (PRODUCT, "product_options_dtype_cpu_scalar"),
        crate::ops::sum::kernels::dtyped::reduction_request,
    )?;
    kernels::complex::install(builder)?;
    crate::ops::sum::kernels::f64_native::register::<{ crate::ops::sum::kernels::dtyped::PRODUCT }>(
        builder,
        PRODUCT,
        "product_f64_cpu",
    )
}

impl Tensor {
    /// Product of every element (`torch.prod`).
    ///
    /// # Errors
    ///
    /// As for [`Self::product_dims`].
    pub fn product(&self) -> Result<Self, TensorError> {
        self.product_dims(&ReduceOptions::all())
    }

    /// Product along one axis (`torch.prod` with `dim`).
    ///
    /// Use [`Self::product_dims`] for several axes or a dtype.
    ///
    /// # Errors
    ///
    /// As for [`Self::product_dims`].
    pub fn product_dim(&self, dim: isize, keepdim: bool) -> Result<Self, TensorError> {
        self.product_dims(&ReduceOptions::new([dim], keepdim))
    }

    /// Product along the axes in `options` (`torch.prod`).
    ///
    /// Empty `dims` reduces every axis. An empty reduced domain gives `1`.
    /// Floating and complex outputs use the canonical multiply tree. Half inputs
    /// accumulate in F32 and round once to that half; `dtype=F32` keeps the F32
    /// total. Complex output keeps the input dtype. Integers of at most 64 bits,
    /// Bool included, widen to I64 as ATen promotes them to `kLong` (128-bit
    /// integers keep their width) and multiply modulo the result width.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Index`] for an axis outside the rank. [`ErrorKind::Shape`] for a
    /// duplicate axis. [`ErrorKind::Dtype`] or [`ErrorKind::Device`] for an unsupported
    /// dtype or device.
    pub fn product_dims(&self, options: &ReduceOptions) -> Result<Self, TensorError> {
        if let Some(dtype) = options.dtype() {
            return crate::ops::sum::kernels::dtyped::apply::<
                { crate::ops::sum::kernels::dtyped::PRODUCT },
            >(self, (options, dtype), 0.0);
        }

        self.apply(Product::new(options.clone()))
    }
}

mod kernels;
#[cfg(test)]
mod tests;
