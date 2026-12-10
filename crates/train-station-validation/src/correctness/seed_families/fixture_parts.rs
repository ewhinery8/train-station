//! Fixture parts and value generators shared by the gather, mask, scatter and join seed
//! families: the scenario carrier, tracked and untracked tensors, the strided views and the
//! automatic-dispatch and negative-stride cases.

use super::{dispatch_case, negative_stride_gap};
use crate::contract::ValidationOperation;
use crate::correctness::cases::SeedCase;
use crate::correctness::f32_bytes;
use crate::correctness::operand_view::Read;
use crate::correctness::seed_graphs::{packed, packed_bool};
use crate::{Fixture, FixtureTensor, StorageBase, ValidationError, ViewRecipe};

pub(super) type Part = (StorageBase, FixtureTensor);

/// Values that exercise `NaN`, both infinities, a negative zero and a subnormal.
pub(super) const NONFINITE: [f32; 6] = [
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    -0.0,
    1.0e-40,
    3.0,
];

/// One scenario before it is matched against the matrix.
pub(super) struct Built {
    pub scenario: &'static str,
    pub fixture: Fixture,
    pub attributes: Vec<u8>,
    /// Cotangent of the output; `Some` exactly for gradient scenarios.
    pub seed: Option<Vec<f32>>,
}

#[allow(clippy::too_many_arguments)] // the four fields of one scenario
pub(super) fn built(
    scenario: &'static str,
    parts: Vec<Part>,
    attributes: Vec<u8>,
    seed: Option<Vec<f32>>,
) -> Built {
    let (bases, tensors) = parts.into_iter().unzip();
    Built {
        scenario,
        fixture: Fixture::new(bases, tensors),
        attributes,
        seed,
    }
}

/// A tracked F32 leaf.
pub(super) fn f32_leaf(id: &str, shape: &[usize], values: &[f32]) -> Result<Part, ValidationError> {
    packed(id, (shape, values), (true, ViewRecipe::Identity))
}

/// An untracked F32 tensor (an index or mask of the wrong dtype).
pub(super) fn f32_plain(
    id: &str,
    shape: &[usize],
    values: &[f32],
) -> Result<Part, ValidationError> {
    packed(id, (shape, values), (false, ViewRecipe::Identity))
}

/// The little-endian bytes of `values`: the attribute words and the I64 storage.
pub(super) fn words(values: &[i64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// A packed untracked I64 tensor.
pub(super) fn i64_tensor(
    id: &str,
    shape: &[usize],
    values: &[i64],
) -> Result<Part, ValidationError> {
    if shape.iter().product::<usize>() != values.len() {
        return Err(ValidationError::setup("i64 fixture numel mismatch"));
    }
    Ok(viewed(
        (id, "i64", 8, false),
        (shape.to_vec(), words(values)),
        (Read::Identity, shape),
    ))
}

/// A packed untracked Bool tensor.
pub(super) fn bool_tensor(
    id: &str,
    shape: &[usize],
    values: &[u8],
) -> Result<Part, ValidationError> {
    packed_bool(id, (shape, values))
}

/// A base named `id` stored as `dtype` (`width` bytes per element, a tracked leaf if `leaf`)
/// and the view that reads `own` shape from it through `read`.
fn viewed(
    stored: (&str, &str, usize, bool),
    base: (Vec<usize>, Vec<u8>),
    view: (Read, &[usize]),
) -> Part {
    let (id, dtype, width, leaf) = stored;
    let (read, own) = view;
    let storage = StorageBase::typed(id, dtype, base);
    let tensor = read.tensor((own, width), (id, id, leaf.then(|| format!("leaf-{id}"))));
    (storage, tensor)
}

/// The `[cols, rows]` transpose of a stored `[rows, cols]` base.
fn transposed(stored: (&str, &str, usize, bool), base: ((usize, usize), Vec<u8>)) -> Part {
    let ((rows, cols), bytes) = base;
    viewed(
        stored,
        (vec![rows, cols], bytes),
        (Read::Transposed, &[cols, rows]),
    )
}

pub(super) fn transposed_f32(id: &str, base: (usize, usize), values: &[f32]) -> Part {
    transposed((id, "f32", 4, true), (base, f32_bytes(values)))
}

pub(super) fn transposed_i64(id: &str, base: (usize, usize), values: &[i64]) -> Part {
    transposed((id, "i64", 8, false), (base, words(values)))
}

pub(super) fn transposed_bool(id: &str, base: (usize, usize), values: &[u8]) -> Part {
    transposed((id, "bool", 1, false), (base, values.to_vec()))
}

/// Elements `span` of a stored vector: a view with an offset, as `Tensor::slice` makes.
fn sliced(stored: (&str, &str, usize, bool), base: (usize, Vec<u8>), span: (usize, usize)) -> Part {
    let (start, end) = span;
    let (len, bytes) = base;
    viewed(
        stored,
        (vec![len], bytes),
        (Read::Offset(start), &[end - start]),
    )
}

/// Elements `span` of a stored F32 vector as a tracked leaf. The gradient reaches the whole
/// stored vector.
pub(super) fn sliced_f32(id: &str, values: &[f32], span: (usize, usize)) -> Part {
    sliced(
        (id, "f32", 4, true),
        (values.len(), f32_bytes(values)),
        span,
    )
}

pub(super) fn sliced_i64(id: &str, values: &[i64], span: (usize, usize)) -> Part {
    sliced((id, "i64", 8, false), (values.len(), words(values)), span)
}

pub(super) fn sliced_bool(id: &str, values: &[u8], span: (usize, usize)) -> Part {
    sliced(
        (id, "bool", 1, false),
        (values.len(), values.to_vec()),
        span,
    )
}

/// One stored element expanded to `shape`: a view with stride zero on every axis, so a
/// source longer than `2^24` costs a few bytes of fixture.
fn expanded(stored: (&str, &str, usize, bool), element: Vec<u8>, shape: &[usize]) -> Part {
    viewed(
        stored,
        (vec![1], element),
        (Read::Expanded(shape.to_vec()), &[1]),
    )
}

pub(super) fn expanded_f32(id: &str, value: f32, len: usize) -> Part {
    expanded((id, "f32", 4, false), value.to_le_bytes().to_vec(), &[len])
}

pub(super) fn expanded_bool(id: &str, value: u8, len: usize) -> Part {
    expanded((id, "bool", 1, false), vec![value], &[len])
}

/// One tracked F32 value expanded to `shape`.
pub(super) fn expanded_leaf(id: &str, value: f32, shape: &[usize]) -> Part {
    expanded((id, "f32", 4, true), value.to_le_bytes().to_vec(), shape)
}

/// Distinct positive source values.
pub(super) fn ramp(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| 1.0 + (index % 251) as f32 * 0.5 + (index / 251) as f32 * 0.03125)
        .collect()
}

/// A nonuniform cotangent, so a permuted or merged map cannot pass.
pub(super) fn seed(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| 0.25 + (index % 7) as f32 * 0.125)
        .collect()
}

/// A nonuniform cotangent of both signs with dyadic values, so every sum is exact.
pub(super) fn signed_seed(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| (index % 12) as f32 * 0.25 - 1.375)
        .collect()
}

/// Deterministic indices in `0..bound`.
pub(super) fn scattered(count: usize, bound: usize, salt: u64) -> Vec<i64> {
    let mut state = salt.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((state >> 33) % bound as u64) as i64
        })
        .collect()
}

/// A mask of `count` positions that is true every `period`-th position from `phase`.
pub(super) fn periodic(count: usize, period: usize, phase: usize) -> Vec<u8> {
    (0..count)
        .map(|index| u8::from(index % period == phase))
        .collect()
}

/// The automatic-dispatch case of `family` (kernel path `path`): the path chosen without a
/// force.
pub(super) fn automatic<V: ValidationOperation>(names: (&str, &str), case: Built) -> SeedCase {
    dispatch_case(V::contract(), names, (case.fixture, case.attributes))
}

/// The negative-stride reference gap of `family` (kernel path `path`): its first operand read
/// backwards. LibTorch has no negative strides, so only the candidate runs and the alias is
/// inspected.
pub(super) fn negative_stride<V: ValidationOperation>(
    names: (&str, &str),
    case: Built,
) -> SeedCase {
    let mut gap = negative_stride_gap(V::contract(), names, case.fixture);
    gap.attributes = case.attributes;
    gap
}
