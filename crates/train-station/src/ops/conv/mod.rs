//! Implicit-GEMM floating-point CPU convolution on live NCW/NCHW layouts.
use crate::operation::{InferredOutputs, Operation, OperationKey, TensorSpec};
use crate::tensor::Layout;
use crate::{ErrorKind, RuntimeBuilder, Tensor, TensorError};

mod backward;
mod configuration;
mod element;
mod kernels;
mod shape;
mod sparse;
#[cfg(test)]
mod tests;
pub use kernels::cpu::ConvCpuKernel;
use shape::{Geometry, INVALID_GEOMETRY};

/// Padding of a convolution's spatial axes: explicit zero padding, `same` or `valid`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ConvPadding<const D: usize> {
    /// Symmetric zero padding on each spatial axis.
    Zeros([usize; D]),
    /// Preserve spatial sizes; requires stride one. Extra padding is on the right.
    Same,
    /// No padding.
    Valid,
}

/// Stride, dilation, groups and zero padding for a D-dimensional convolution.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ConvOptions<const D: usize> {
    pub(crate) stride: [usize; D],
    pub(crate) padding: ConvPadding<D>,
    pub(crate) dilation: [usize; D],
    pub(crate) groups: usize,
}

impl<const D: usize> ConvOptions<D> {
    #[inline]
    /// Unit stride and dilation, valid padding and one channel group.
    pub const fn new() -> Self {
        Self {
            stride: [1; D],
            padding: ConvPadding::Valid,
            dilation: [1; D],
            groups: 1,
        }
    }

    #[inline]
    /// Output-window step on each spatial axis.
    pub const fn stride(self) -> [usize; D] {
        self.stride
    }

    #[inline]
    /// Sets the output-window step on each spatial axis.
    pub const fn with_stride(mut self, stride: [usize; D]) -> Self {
        self.stride = stride;
        self
    }

    #[inline]
    /// Boundary-padding policy.
    pub const fn padding(self) -> ConvPadding<D> {
        self.padding
    }

    #[inline]
    /// Selects the boundary-padding policy.
    pub const fn with_padding(mut self, padding: ConvPadding<D>) -> Self {
        self.padding = padding;
        self
    }

    #[inline]
    /// Spacing of kernel samples on each spatial axis.
    pub const fn dilation(self) -> [usize; D] {
        self.dilation
    }

    #[inline]
    /// Sets kernel-sample spacing on each spatial axis.
    pub const fn with_dilation(mut self, dilation: [usize; D]) -> Self {
        self.dilation = dilation;
        self
    }

    #[inline]
    /// Number of independent input/output channel groups.
    pub const fn groups(self) -> usize {
        self.groups
    }

    #[inline]
    /// Sets the number of independent channel groups.
    pub const fn with_groups(mut self, groups: usize) -> Self {
        self.groups = groups;
        self
    }
}

impl<const D: usize> Default for ConvOptions<D> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Cross-correlation bound to fixed input and weight shapes
/// (`torch.nn.functional.conv1d` and `conv2d`).
///
/// Padding is literal zero. F64 computes in F64; half dtypes compute in F32 and round once after
/// the bias is added. Results do not depend on layout, tiling or worker count. Only first
/// derivatives are supported. Applied through [`Tensor::conv1d`] and [`Tensor::conv2d`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Conv<const D: usize> {
    geometry: Geometry,
    bias: bool,
}

impl<const D: usize> Conv<D> {
    /// Binds the logical input and weight shapes of `input` and `weight` to `options`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] for an invalid rank, channel or group count, spatial parameter, or
    /// extent that overflows.
    pub fn new(
        input: &Layout,
        weight: &Layout,
        options: ConvOptions<D>,
    ) -> Result<Self, TensorError> {
        Ok(Self {
            geometry: Geometry::new(input.shape(), weight.shape(), options)?,
            bias: false,
        })
    }

    /// Sets whether application takes a third, vector bias operand.
    #[inline]
    pub const fn with_bias(mut self, bias: bool) -> Self {
        self.bias = bias;
        self
    }

    /// Whether application requires a third, vector bias operand.
    #[inline]
    pub const fn has_bias(self) -> bool {
        self.bias
    }
}

impl<const D: usize> Operation for Conv<D> {
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;
    type Attributes = Self;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self {
        self
    }

    fn infer(
        attributes: &Self,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        if inputs.len() != 2 + usize::from(attributes.bias) {
            return Err(TensorError::shape(INVALID_GEOMETRY));
        }
        check_operands(inputs)?;

        let geometry = attributes.geometry;
        let (input, rank) = geometry.logical::<D>(1);
        let (weight, weight_rank) = geometry.logical::<D>(2);

        if inputs[0].shape() != &input[..rank]
            || inputs[1].shape() != &weight[..weight_rank]
            || (attributes.bias && inputs[2].shape() != [geometry.weight[0]])
        {
            return Err(TensorError::shape(INVALID_GEOMETRY));
        }

        Ok(InferredOutputs::one(TensorSpec::new(
            inputs[0].dtype,
            geometry.layout::<D>(0, inputs[0].layout.element_stride())?,
            crate::runtime::CPU_DEVICE,
        )))
    }

    fn key(attributes: &Self) -> Option<OperationKey> {
        Some(geometry_key(
            attributes.geometry,
            usize::from(attributes.bias),
        ))
    }
}

fn geometry_key(geometry: Geometry, tag: usize) -> OperationKey {
    let mut bytes = [0u8; 21 * 8];
    let values = geometry
        .input
        .into_iter()
        .chain(geometry.weight)
        .chain(geometry.output)
        .chain(geometry.stride)
        .chain(geometry.dilation)
        .chain(geometry.padding)
        .chain([geometry.groups, geometry.rank, tag]);

    for (slot, value) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(values) {
        slot.copy_from_slice(&(value as u64).to_le_bytes());
    }

    OperationKey::new(bytes)
}

pub(super) fn conv_stride(dtype: crate::dtype::DtypeIdentity) -> Option<usize> {
    if dtype == crate::C128_DTYPE.identity() {
        Some(16)
    } else if dtype == crate::C64_DTYPE.identity()
        || dtype == crate::F64_DTYPE.identity()
        || dtype == crate::I64_DTYPE.identity()
    {
        Some(8)
    } else if dtype == crate::F32_DTYPE.identity() || dtype == crate::I32_DTYPE.identity() {
        Some(4)
    } else if dtype == crate::I16_DTYPE.identity()
        || dtype == crate::F16_DTYPE.identity()
        || dtype == crate::BF16_DTYPE.identity()
    {
        Some(2)
    } else if dtype == crate::I8_DTYPE.identity() || dtype == crate::U8_DTYPE.identity() {
        Some(1)
    } else {
        None
    }
}

fn check_operands(inputs: &[TensorSpec<&Layout>]) -> Result<(), TensorError> {
    for input in inputs {
        let bytes = conv_stride(input.dtype).unwrap_or(0);
        if !kernels::cpu::DTYPES.contains(&input.dtype)
            || input.dtype != inputs[0].dtype
            || input.layout.element_stride() != bytes
        {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "convolution requires matching floating-point operands",
            ));
        }

        if input.device != crate::runtime::CPU_DEVICE {
            return Err(TensorError::new(
                ErrorKind::Device,
                "convolution requires CPU",
            ));
        }
    }
    Ok(())
}

impl Tensor {
    /// 1-D cross-correlation of `[N,C,L]` (or `[C,L]`) with weight `[O,C/groups,K]`
    /// and an optional bias of length `O` (`torch.nn.functional.conv1d`).
    ///
    /// Operands may have any storage strides; the result is a fresh contiguous tensor.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if the operand shapes or `options` are inconsistent.
    /// [`ErrorKind::Dtype`] if the operands do not share one supported dtype.
    /// [`ErrorKind::Device`] for a non-CPU operand.
    #[allow(clippy::too_many_arguments)] // Input, weight, optional bias and spatial options form the operation.
    pub fn conv1d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        options: ConvOptions<1>,
    ) -> Result<Self, TensorError> {
        self.convolution(weight, bias, options)
    }

    /// 2-D cross-correlation of `[N,C,H,W]` (or `[C,H,W]`) with weight
    /// `[O,C/groups,Kh,Kw]` and an optional bias of length `O` (`torch.nn.functional.conv2d`).
    ///
    /// Channels-last input storage keeps logical NCHW axes; the result is contiguous NCHW.
    ///
    /// # Errors
    ///
    /// As [`Tensor::conv1d`].
    #[allow(clippy::too_many_arguments)] // Input, weight, optional bias and spatial options form the operation.
    pub fn conv2d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        options: ConvOptions<2>,
    ) -> Result<Self, TensorError> {
        self.convolution(weight, bias, options)
    }

    #[allow(clippy::too_many_arguments)] // Input, weight, optional bias and spatial options form the operation.
    fn convolution<const D: usize>(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        options: ConvOptions<D>,
    ) -> Result<Self, TensorError> {
        let attributes =
            Conv::<D>::new(self.layout(), weight.layout(), options)?.with_bias(bias.is_some());
        match bias {
            Some(bias) => self.apply_inputs(attributes, &[weight, bias]),
            None => self.apply_inputs(attributes, &[weight]),
        }
    }
}

pub(crate) fn install_conv(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    kernels::cpu::install::<1>(builder)?;
    kernels::cpu::install::<2>(builder)
}

#[cfg(feature = "validation")]
thread_local! {
    static NCHW_RUN_PACKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(feature = "validation")]
pub(crate) fn with_nchw_run_packing<T>(enabled: bool, body: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            NCHW_RUN_PACKING.set(self.0);
        }
    }
    let _restore = Restore(NCHW_RUN_PACKING.replace(enabled));
    body()
}

#[cfg(feature = "validation")]
#[inline]
fn nchw_run_packing() -> bool {
    NCHW_RUN_PACKING.get()
}
