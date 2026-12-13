//! `seed - exp(y) * sum(seed)` with a canonical row sum of the seed.

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::SavedOrigin;
use crate::ops::softmax::backward::vjp::SavedLog;
use crate::tensor::Tensor;

pub(super) fn log_softmax_vjp(
    dim: i64,
    saved: &[crate::gradtrack::SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let seed = cotangents
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "log_softmax cotangent is missing"))?;
    let output = saved
        .iter()
        .find(|value| value.origin() == SavedOrigin::output(0))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "log_softmax output is missing"))?
        .tensor()?;

    Ok(vec![from_saved_output(dim, seed, (&output, None))?])
}

pub(super) fn statistics_vjp(
    dim: i64,
    saved: &[crate::gradtrack::SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let seed = cotangents
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "log_softmax cotangent is missing"))?;

    let find = |origin| {
        saved
            .iter()
            .find(|value| value.origin() == origin)
            .ok_or_else(|| {
                TensorError::new(
                    ErrorKind::Gradient,
                    "log_softmax statistics save is missing",
                )
            })?
            .tensor()
    };

    let input = find(SavedOrigin::input(0))?;
    let statistics = find(SavedOrigin::output(1))?;

    Ok(vec![from_saved_output(
        dim,
        seed,
        (&input, Some(&statistics)),
    )?])
}

pub(crate) fn from_saved_output(
    dim: i64,
    seed: &Tensor,
    saved: (&Tensor, Option<&Tensor>),
) -> Result<Tensor, TensorError> {
    let (output, statistics) = saved;
    if output.dtype().identity() != crate::F32_DTYPE.identity() {
        return crate::ops::softmax::backward::vjp::vjp::<true>(seed, output, dim);
    }
    crate::ops::softmax::backward::vjp::f32_log(seed, output, SavedLog { dim, statistics })
}
