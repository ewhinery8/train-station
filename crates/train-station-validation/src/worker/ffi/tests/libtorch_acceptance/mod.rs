//! LibTorch dtype-acceptance probes: every operation of a family on every dtype, forward and
//! seeded backward, against the running shim. The tables in `contract::libtorch_gaps` keep only
//! what these probes observed LibTorch to refuse.

use crate::ValidationErrorKind;
use crate::contract::libtorch_refusals::can_require_grad;
use crate::fixture::{FIXTURE_DTYPES, FixtureDtype};
use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::{Packed, packed, run_shaped_in, run_vjp_in};
use crate::worker::ffi::{ConfigurationDescriptor, NativeContext};

mod attention;
mod elementwise;
mod mask_reduce;
mod reductions;
mod structural;

/// The shape of every elementwise probe operand: the operation reads in-domain elements, so a
/// refusal is a dtype refusal and never a value one (ATen gives the IEEE result outside a domain).
const ELEMENTWISE_SHAPE: &[i64] = &[4];

/// One input of a probed operation.
#[derive(Clone, Copy)]
pub(in super::super) enum Operand {
    /// A tensor of the probed dtype that the backward pass tracks.
    Like(&'static [i64]),
    /// A tensor of the probed dtype that is never a gradient leaf (an index or a mask under test).
    Selector(&'static [i64]),
    /// A tensor of one fixed dtype: a gradient leaf when PyTorch lets that dtype require one (an
    /// `i64` class index or a `bool` mask is not).
    Fixed(&'static str, &'static [i64]),
}

/// One operation of a family: its recipe, operands and the attribute bytes the recipe reads.
pub(in super::super) struct Probe {
    pub(in super::super) name: &'static str,
    pub(in super::super) recipe: RecipeId,
    pub(in super::super) operands: Vec<Operand>,
    pub(in super::super) attributes: Vec<u8>,
    /// The dtypes the probe runs on; empty means every dtype LibTorch represents. A recipe that
    /// builds its result without an operand (a constructor) fixes its own dtype.
    pub(in super::super) dtypes: &'static [&'static str],
    /// The attribute bytes for a recipe that names the probed dtype in them.
    pub(in super::super) attributes_for: Option<fn(&str) -> Vec<u8>>,
}

impl Probe {
    /// An elementwise operation of `arity` operands.
    pub(in super::super) fn elementwise(
        name: &'static str,
        recipe: RecipeId,
        arity: usize,
    ) -> Self {
        Self::new(name, recipe, vec![Operand::Like(ELEMENTWISE_SHAPE); arity])
    }

    /// An operation over `operands` whose recipe reads no attributes.
    pub(in super::super) fn new(
        name: &'static str,
        recipe: RecipeId,
        operands: Vec<Operand>,
    ) -> Self {
        Self {
            name,
            recipe,
            operands,
            attributes: Vec::new(),
            dtypes: &[],
            attributes_for: None,
        }
    }

    /// The same probe restricted to `dtypes`.
    pub(in super::super) fn on(mut self, dtypes: &'static [&'static str]) -> Self {
        self.dtypes = dtypes;
        self
    }

    /// The same probe whose attribute bytes name the probed dtype.
    pub(in super::super) fn attributes_for(mut self, attributes: fn(&str) -> Vec<u8>) -> Self {
        self.attributes_for = Some(attributes);
        self
    }

    /// How many observations the probe yields where the shim declines none.
    pub(in super::super) fn observation_count(&self) -> usize {
        if self.dtypes.is_empty() {
            FIXTURE_DTYPES.len() - 2
        } else {
            self.dtypes.len()
        }
    }

    /// The same probe with the attribute bytes its recipe reads.
    pub(in super::super) fn attributes(mut self, attributes: &[u8]) -> Self {
        self.attributes = attributes.to_vec();
        self
    }
}

/// What LibTorch did with the seeded backward pass of one operation on one dtype.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum Backward {
    Answered,
    Refused,
    /// A refusal that depends on the host CPU (oneDNN declines half backward where
    /// `avx2_vnni_2` exists), so it is neither an answer nor a LibTorch refusal.
    HostDependent,
}

/// What LibTorch did with one operation on one dtype.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) struct Observation {
    pub(in super::super) operation: &'static str,
    pub(in super::super) dtype: &'static str,
    pub(in super::super) forward_refused: bool,
    /// Meaningful only where the forward pass answered; a refused forward pass reads `Refused`.
    pub(in super::super) backward: Backward,
}

/// The little-endian bytes of one `1` of `dtype`.
fn one(dtype: &str) -> Vec<u8> {
    match dtype {
        "f16" => 0x3C00u16.to_le_bytes().to_vec(),
        "bf16" => 0x3F80u16.to_le_bytes().to_vec(),
        "f32" => 1.0f32.to_le_bytes().to_vec(),
        "f64" => 1.0f64.to_le_bytes().to_vec(),
        "c64" => [1.0f32, 0.0]
            .iter()
            .flat_map(|part| part.to_le_bytes())
            .collect(),
        "c128" => [1.0f64, 0.0]
            .iter()
            .flat_map(|part| part.to_le_bytes())
            .collect(),
        integer => packed(integer, &[1]).bytes,
    }
}

/// A contiguous tensor of ones.
fn ones(dtype: &str, shape: &[i64]) -> Packed {
    let dtype = FixtureDtype::named(dtype).expect("built-in dtype");
    let count: i64 = shape.iter().product();

    let mut strides = vec![dtype.width as i64; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }

    Packed {
        code: dtype.code,
        shape: shape.to_vec(),
        strides,
        bytes: one(dtype.name).repeat(count as usize),
    }
}

/// Observe `probe` on `dtype`. A setup rejection yields no observation. The census in each
/// acceptance test checks that all 15 LibTorch dtypes were probed where applicable.
fn observe(context: &NativeContext, probe: &Probe, dtype: &'static str) -> Option<Observation> {
    let inputs: Vec<Packed> = probe
        .operands
        .iter()
        .map(|operand| match *operand {
            Operand::Like(shape) | Operand::Selector(shape) => ones(dtype, shape),
            Operand::Fixed(fixed, shape) => ones(fixed, shape),
        })
        .collect();

    let tracked: Vec<bool> = probe
        .operands
        .iter()
        .map(|operand| match *operand {
            Operand::Like(_) => true,
            Operand::Selector(_) => false,
            Operand::Fixed(fixed, _) => can_require_grad(fixed),
        })
        .collect();

    let attributes = probe
        .attributes_for
        .map_or_else(|| probe.attributes.clone(), |attributes| attributes(dtype));
    let request = (probe.recipe, inputs.as_slice(), attributes.as_slice());
    let (code, shape, forward_refused) = match run_shaped_in(context, request) {
        Ok((code, shape, _)) => (code, shape, false),
        Err(error) if error.kind() == ValidationErrorKind::Setup => return None,
        Err(_) => (0, Vec::new(), true),
    };

    if !forward_refused
        && matches!(
            probe.recipe,
            RecipeId::Linspace | RecipeId::Uniform | RecipeId::Normal
        )
    {
        assert_eq!(
            code,
            FixtureDtype::named(dtype).expect("probed dtype").code,
            "{} output dtype for {dtype}",
            probe.name
        );
    }

    let backward = if forward_refused {
        Backward::Refused
    } else {
        let output = FixtureDtype::coded(code).expect("output dtype");
        match run_vjp_in(context, request, (&tracked, &ones(output.name, &shape))) {
            Ok(()) => Backward::Answered,
            Err(error) if error.message().contains("DNNL does not support") => {
                Backward::HostDependent
            }
            Err(_) => Backward::Refused,
        }
    };

    Some(Observation {
        operation: probe.name,
        dtype,
        forward_refused,
        backward,
    })
}

/// Every probe on every dtype LibTorch can represent, in table order.
pub(in super::super) fn observe_all(probes: &[Probe]) -> Vec<Observation> {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).expect("shim context");
    let mut observations = Vec::new();

    for probe in probes {
        for dtype in FIXTURE_DTYPES {
            if !probe.dtypes.is_empty() && !probe.dtypes.contains(&dtype.name) {
                continue;
            }

            observations.extend(observe(&context, probe, dtype.name));
        }
    }

    observations
}
