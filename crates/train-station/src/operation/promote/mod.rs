//! Dtype promotion and cast rules: the catalog tables behind [`Promotion::Pairwise`].

use crate::dtype::{
    BOOL_DTYPE, C64_DTYPE, C128_DTYPE, CatalogDtypeId, DtypeCaps, DtypeIdentity, F32_DTYPE,
    U16_DTYPE, U32_DTYPE, U64_DTYPE,
};
use crate::error::{ErrorKind, TensorError};
use crate::operation::{Operation, Promotion};
use crate::ops::CastMode;
use crate::runtime::{Catalog, RuntimeBuilder};
use crate::tensor::Tensor;

/// An operation that converts one installed dtype to another.
///
/// Registered with [`RuntimeBuilder::register_cast`]; promotion applies it to the
/// operand that is not already the result dtype.
pub trait CastOperation: Operation<Output = Tensor> + Default {}

/// Rank of the real floats among the categories of ATen's `result_type`.
const REAL_FLOAT: u8 = 2;

/// The category of a dtype in ATen's `result_type` (bool 0, integer 1, real float 2, complex 3),
/// or `None` for a downstream dtype that declares none of them.
const fn category(caps: DtypeCaps) -> Option<u8> {
    if caps.complex {
        Some(3)
    } else if caps.real_float {
        Some(REAL_FLOAT)
    } else if caps.integer {
        Some(1)
    } else if caps.boolean {
        Some(0)
    } else {
        None
    }
}

/// Unordered operand pair and the dtype both promote to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PromotionRule {
    pair: (DtypeIdentity, DtypeIdentity),
    result: DtypeIdentity,
}

/// Cast entry point stored in the dense cast table: converts the tensor to the dtype under the
/// mode. A cast that has only one target and no modes (the F32/F64 pair) ignores the last two.
pub(crate) type CastApply = fn(&Tensor, DtypeIdentity, CastMode) -> Result<Tensor, TensorError>;

/// Dense `from * dtypes + to` table of installed casts.
pub(crate) type CastTable = Box<[Option<CastApply>]>;

/// The installed cast from one dtype to another.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CastRule {
    from: DtypeIdentity,
    to: DtypeIdentity,
    apply: CastApply,
}

impl PromotionRule {
    #[inline]
    fn matches(self, left: DtypeIdentity, right: DtypeIdentity) -> bool {
        self.pair == (left, right) || self.pair == (right, left)
    }
}

fn apply_cast<O: CastOperation>(
    tensor: &Tensor,
    _to: DtypeIdentity,
    _mode: CastMode,
) -> Result<Tensor, TensorError> {
    tensor.apply(O::default())
}

impl RuntimeBuilder {
    /// Declares that the two dtypes of `pair` (in either order) promote to `result`.
    ///
    /// The pair may be registered once; `build` fails unless `result` is installed and a
    /// cast from each operand to it is registered.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] for an equal pair or a pair already registered.
    pub fn register_promotion(
        &mut self,
        pair: (DtypeIdentity, DtypeIdentity),
        result: DtypeIdentity,
    ) -> Result<(), TensorError> {
        let (first, second) = pair;
        if first == second {
            return Err(TensorError::catalog(
                "a promotion pair needs two different dtypes",
            ));
        }
        if self
            .promotions
            .iter()
            .any(|rule| rule.matches(first, second))
        {
            return Err(TensorError::catalog("duplicate promotion pair"));
        }

        self.promotions.push(PromotionRule {
            pair: (first, second),
            result,
        });
        Ok(())
    }

    /// Registers `O` as the cast from `from` to `to`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Catalog`] for an equal pair or a cast already registered.
    pub fn register_cast<O: CastOperation>(
        &mut self,
        from: DtypeIdentity,
        to: DtypeIdentity,
    ) -> Result<(), TensorError> {
        self.register_cast_rule((from, to), apply_cast::<O>)
    }

    /// Registers `apply` as the cast between the two dtypes of `pair` (source, target).
    pub(crate) fn register_cast_rule(
        &mut self,
        pair: (DtypeIdentity, DtypeIdentity),
        apply: CastApply,
    ) -> Result<(), TensorError> {
        let (from, to) = pair;
        if from == to {
            return Err(TensorError::catalog("a cast needs two different dtypes"));
        }
        if self
            .casts
            .iter()
            .any(|rule| rule.from == from && rule.to == to)
        {
            return Err(TensorError::catalog("duplicate cast rule"));
        }

        self.casts.push(CastRule { from, to, apply });
        Ok(())
    }
}

/// Freeze-time check: every promotion result is installed and reachable by a cast from each
/// operand.
pub(crate) fn validate_promotions(
    promotions: &[PromotionRule],
    casts: &[CastRule],
    dtypes: &[crate::dtype::Dtype],
) -> Result<(), TensorError> {
    for rule in promotions {
        if !dtypes.iter().any(|dtype| dtype.identity() == rule.result) {
            return Err(TensorError::catalog(
                "promotion result dtype is not installed",
            ));
        }

        for operand in [rule.pair.0, rule.pair.1] {
            if operand != rule.result
                && !casts
                    .iter()
                    .any(|cast| cast.from == operand && cast.to == rule.result)
            {
                return Err(TensorError::catalog(
                    "promotion needs a cast from each operand to the result",
                ));
            }
        }
    }
    Ok(())
}

/// Dense promotion and cast tables indexed `from * dtypes + to` by catalog dtype index.
pub(crate) fn dense_tables(
    promotions: &[PromotionRule],
    casts: &[CastRule],
    dtypes: &[crate::dtype::Dtype],
) -> (Box<[Option<u32>]>, CastTable) {
    let count = dtypes.len();
    let position =
        |identity: DtypeIdentity| dtypes.iter().position(|dtype| dtype.identity() == identity);

    let mut promoted = vec![None; count * count];
    for (index, slot) in promoted.iter_mut().enumerate().step_by(count + 1) {
        *slot = Some((index / count) as u32);
    }

    for rule in promotions {
        if let (Some(first), Some(second), Some(result)) = (
            position(rule.pair.0),
            position(rule.pair.1),
            position(rule.result),
        ) {
            promoted[first * count + second] = Some(result as u32);
            promoted[second * count + first] = Some(result as u32);
        }
    }

    let mut converted: Vec<Option<CastApply>> = vec![None; count * count];
    for rule in casts {
        if let (Some(from), Some(to)) = (position(rule.from), position(rule.to)) {
            converted[from * count + to] = Some(rule.apply);
        }
    }

    (promoted.into_boxed_slice(), converted.into_boxed_slice())
}

impl Catalog {
    /// The dtype a mixed pair promotes to, if a rule is installed.
    pub fn promoted_dtype(
        &self,
        first: DtypeIdentity,
        second: DtypeIdentity,
    ) -> Option<DtypeIdentity> {
        if first == second {
            return Some(first);
        }

        let (first, second) = (self.lookup_dtype(first)?, self.lookup_dtype(second)?);
        let result = self.promoted_index(first, second)?;
        Some(self.dtypes()[result as usize].identity())
    }

    /// Promotion result index for two installed dtypes of this catalog.
    #[inline]
    fn promoted_index(&self, first: CatalogDtypeId, second: CatalogDtypeId) -> Option<u32> {
        let count = self.dtypes().len();
        self.promotion_table[first.index() as usize * count + second.index() as usize]
    }

    /// The dtype a binary operation of `promotion` converts a pair of operands to, each given as a
    /// dtype and whether the operand is rank zero: ATen's `result_type` for two tensors.
    ///
    /// When exactly one operand is rank zero it does not outrank the dimensioned one inside a
    /// category (bool < integer < real float < complex): the dimensioned dtype wins, so `F32`
    /// with an `F64` scalar is `F32` and `I32` with an `I64` scalar is `I32`. A rank-zero
    /// operand of a higher category promotes as the table does, except that a `C128` scalar
    /// with a real float below `F64` gives the complex dtype of that float's precision. Two
    /// operands of the same rank class use the table alone (`F32` with `F64` is `F64`).
    /// [`Promotion::PairwiseQuotient`] converts a Bool or integer result of a mixed pair to
    /// `F32`; two operands of one dtype give that dtype.
    ///
    /// `None` when no rule is installed for the pair (use [`Catalog::promoted_dtype`] for the
    /// rank-agnostic table).
    pub fn result_dtype(
        &self,
        promotion: Promotion,
        operands: [(DtypeIdentity, bool); 2],
    ) -> Option<DtypeIdentity> {
        let [first, second] = operands;
        if first.0 == second.0 {
            return Some(first.0);
        }

        let ids = (self.lookup_dtype(first.0)?, self.lookup_dtype(second.0)?);
        let result = self.result_index(promotion, [(ids.0, first.1), (ids.1, second.1)])?;
        Some(self.dtypes()[result as usize].identity())
    }

    /// Result index of two installed dtypes: [`Self::result_dtype`] on catalog ids.
    fn result_index(
        &self,
        promotion: Promotion,
        operands: [(CatalogDtypeId, bool); 2],
    ) -> Option<u32> {
        // `promoteTypes` forms an unsigned 16-, 32- or 64-bit integer with a float but not with
        // another integer or Bool, so only a comparison of two non-floats refuses the pair.
        let refusing = match promotion {
            Promotion::PairwiseShift => true,
            Promotion::PairwiseComparison => !operands
                .iter()
                .any(|&(id, _)| self.is_real_float(self.dtypes()[id.index() as usize].identity())),
            _ => false,
        };
        if refusing && self.aten_refuses(operands) {
            return None;
        }

        let result = self.ranked_index(operands)?;
        if promotion != Promotion::PairwiseQuotient {
            return Some(result);
        }

        // A true division converts a Bool or integer pair to F32 directly.
        let caps = self.dtypes()[result as usize].caps();
        if caps.integer || caps.boolean {
            return self
                .lookup_dtype(F32_DTYPE.identity())
                .map(CatalogDtypeId::index);
        }

        Some(result)
    }

    /// Whether ATen's `promoteTypes` is asked for the two different dtypes and refuses them (it
    /// has no promotion for `u16`, `u32` and `u64`): the operands are of one rank class, or the
    /// dimensioned one is Bool, where `result_type` calls it; a rank-zero operand beside a
    /// dimensioned integer never reaches it.
    fn aten_refuses(&self, operands: [(CatalogDtypeId, bool); 2]) -> bool {
        let [left, right] = operands;
        let identity = |id: CatalogDtypeId| self.dtypes()[id.index() as usize].identity();
        let unsigned = |id: CatalogDtypeId| {
            [U16_DTYPE, U32_DTYPE, U64_DTYPE]
                .iter()
                .any(|dtype| dtype.identity() == identity(id))
        };

        if !(unsigned(left.0) || unsigned(right.0)) {
            return false;
        }

        let dimensioned = if left.1 { right.0 } else { left.0 };
        left.1 == right.1 || identity(dimensioned) == BOOL_DTYPE.identity()
    }

    fn ranked_index(&self, operands: [(CatalogDtypeId, bool); 2]) -> Option<u32> {
        let [left, right] = operands;
        if left.1 != right.1 {
            let (dimensioned, zero) = if left.1 {
                (right.0, left.0)
            } else {
                (left.0, right.0)
            };
            let caps = |id: CatalogDtypeId| self.dtypes()[id.index() as usize].caps();
            if let (Some(wins), Some(scalar)) = (category(caps(dimensioned)), category(caps(zero)))
            {
                if scalar <= wins {
                    return Some(dimensioned.index());
                }
                let complex_scalar = self.dtypes()[zero.index() as usize].identity();
                if complex_scalar == C128_DTYPE.identity() && wins == REAL_FLOAT {
                    let narrow = self.lookup_dtype(C64_DTYPE.identity())?;
                    return self.promoted_index(dimensioned, narrow);
                }
            }
        }

        self.promoted_index(left.0, right.0)
    }

    /// Applies the installed cast from `tensor`'s dtype to dtype `to` of this catalog.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] if no cast is installed between the two dtypes.
    pub(crate) fn cast_tensor(
        &self,
        tensor: &Tensor,
        target: (CatalogDtypeId, CastMode),
    ) -> Result<Tensor, TensorError> {
        let (to, mode) = target;
        let count = self.dtypes().len();
        let from = tensor.value().dtype();

        match self.cast_table[from.index() as usize * count + to.index() as usize] {
            Some(apply) => apply(tensor, self.dtypes()[to.index() as usize].identity(), mode),
            None => Err(TensorError::new(
                ErrorKind::Dtype,
                "no cast is installed between these dtypes",
            )),
        }
    }
}

/// The refusal of a difference with a Bool operand (ATen's `sub_check`).
#[cold]
fn bool_difference() -> TensorError {
    TensorError::new(
        ErrorKind::Dtype,
        "subtraction with a bool operand is not supported; use bitwise_xor or logical_xor, or cast the bool tensor",
    )
}

/// Applies a pairwise operation to operands of two dtypes: the operand that is not the
/// result dtype is cast through the installed cast operation, then the call re-enters with a
/// matching pair.
///
/// The result dtype is [`Catalog::result_dtype`]: a rank-zero operand does not outrank a
/// dimensioned one inside a category. The casts use [`CastMode::Truncate`]: every promotion
/// widens and is defined for each value except a rank-zero operand cast down to the
/// dimensioned dtype, which wraps (integer) or rounds (float) as ATen does and must not raise.
///
/// Cold path: a call whose operands already share a dtype never reaches it.
#[cold]
#[inline(never)]
pub(super) fn promote_then_apply<O: Operation>(
    operation: O,
    tensors: &[&Tensor],
) -> Result<O::Output, TensorError>
where
    O::Output: crate::operation::FromTensors,
{
    debug_assert!(O::PROMOTION != Promotion::Exact && tensors.len() == 2);
    let catalog = tensors[0].value().runtime().catalog();

    if O::PROMOTION == Promotion::PairwiseDifference
        && tensors
            .iter()
            .any(|tensor| tensor.dtype().identity() == BOOL_DTYPE.identity())
    {
        return Err(bool_difference());
    }

    let (left, right) = (tensors[0].value().dtype(), tensors[1].value().dtype());
    let zero = (tensors[0].rank() == 0, tensors[1].rank() == 0);
    let Some(result) = catalog.result_index(O::PROMOTION, [(left, zero.0), (right, zero.1)]) else {
        return Err(TensorError::new(
            ErrorKind::Dtype,
            if matches!(
                O::PROMOTION,
                Promotion::PairwiseShift | Promotion::PairwiseComparison
            ) {
                "no promotion exists for these dtypes (an unsigned 16-, 32- or 64-bit integer with another dtype)"
            } else {
                "no promotion rule is installed for these dtypes"
            },
        ));
    };

    let result = CatalogDtypeId::new(catalog.token(), result);

    if O::PROMOTION.integral_only()
        && catalog.is_real_float(catalog.dtypes()[result.index() as usize].identity())
    {
        let both_float = tensors
            .iter()
            .all(|tensor| catalog.is_real_float(tensor.dtype().identity()));
        return Err(TensorError::new(
            ErrorKind::Dtype,
            if both_float {
                "operands of different floating dtypes need an explicit cast"
            } else {
                "an integer with a float needs an explicit cast for this operation"
            },
        ));
    }

    let mut converted: [Option<Tensor>; 2] = [None, None];
    for (slot, tensor) in converted.iter_mut().zip(tensors) {
        if tensor.value().dtype() != result {
            *slot = Some(catalog.cast_tensor(tensor, (result, CastMode::Truncate))?);
        }
    }

    let first = converted[0].as_ref().unwrap_or(tensors[0]);
    let second = converted[1].as_ref().unwrap_or(tensors[1]);
    super::apply_operation(operation, &[first, second])
}

#[cfg(test)]
mod tests;
