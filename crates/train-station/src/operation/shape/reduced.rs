use crate::error::TensorError;
use crate::ops::shared::reduction::Reduction;
use crate::ops::sum::ReduceOptions;

/// Normalized reduction axes, output shape and cached domain sizes.
///
/// Follows the builtin reduction rules, including those for scalars and empty domains.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReducedShape {
    plan: Reduction,
}

impl ReducedShape {
    /// Empty `dims` reduces all axes. Negative dimensions wrap once; duplicates
    /// after wrapping fail. `keepdim` preserves reduced axes as singleton extents;
    /// a scalar remains rank zero.
    ///
    /// # Errors
    /// [`ErrorKind::Index`](crate::ErrorKind::Index) for an out-of-range dimension;
    /// [`ErrorKind::Shape`](crate::ErrorKind::Shape) for duplicates or overflow.
    pub fn prepare(shape: &[usize], options: &ReduceOptions) -> Result<Self, TensorError> {
        Ok(Self {
            plan: Reduction::prepare(shape, options)?,
        })
    }

    /// Sorted input axes that are reduced.
    #[inline]
    pub fn reduced(&self) -> &[usize] {
        self.plan.reduced()
    }

    /// Input axes retained in row-major order.
    #[inline]
    pub fn kept(&self) -> &[usize] {
        self.plan.kept()
    }

    #[inline]
    /// Logical output extents after reducing the selected axes.
    pub fn output_shape(&self) -> &[usize] {
        self.plan.output_shape()
    }

    /// Product of reduced extents, saturated when no outputs are published.
    #[inline]
    pub const fn reduced_extent(&self) -> usize {
        self.plan.reduced_extent()
    }

    #[inline]
    /// Number of logical elements in the output.
    pub const fn output_count(&self) -> usize {
        self.plan.output_count()
    }

    #[inline]
    /// Whether reduced axes remain as singleton dimensions.
    pub const fn keepdim(&self) -> bool {
        self.plan.keepdim()
    }

    /// Whether published output elements reduce an empty domain.
    #[inline]
    pub const fn empty_domain(&self) -> bool {
        self.plan.empty_domain()
    }
}
