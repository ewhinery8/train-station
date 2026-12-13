//! Retained first-order item VJPs: preparation is outside each repeated request.

use train_station::runtime::CPU_DEVICE;
use train_station::{F32_DTYPE, GradientOptions, Tensor};

use crate::ValidationError;
use crate::contract::{GraphWords, operation_error};

pub(super) const OPCODE: u32 = 36;

pub(crate) fn validate_functional_recipe(words: &GraphWords) -> Result<(), ValidationError> {
    if words.len() != 4
        || words.get(0)? != OPCODE
        || words.get(1)? != 1
        || words.get(2)? > 1
        || !matches!(words.get(3)?, 1 | 8 | 64)
    {
        return Err(ValidationError::setup(
            "functional-item-vjp requires revision1, scalar/slab and K=1,8,64",
        ));
    }
    Ok(())
}

#[derive(Debug)]
pub(crate) struct PreparedFunctional {
    parent: Tensor,
    items: Vec<Tensor>,
    seeds: Vec<Tensor>,
    slabs: bool,
    gradient: Option<Tensor>,
    packet: Option<Tensor>,
}

impl PreparedFunctional {
    pub(crate) fn new(inputs: &[Tensor], words: &GraphWords) -> Result<Self, ValidationError> {
        validate_functional_recipe(words)?;
        let [input] = inputs else {
            return Err(ValidationError::setup(
                "functional-item-vjp requires one parent",
            ));
        };

        if input.shape() != [512, 512]
            || input.dtype().identity() != F32_DTYPE.identity()
            || input.device().identity() != CPU_DEVICE
            || !input.layout().is_contiguous()
            || input.layout().byte_offset() != 0
            || input.tracks_grad()
            || input
                .to_vec::<f32>()
                .map_err(operation_error)?
                .iter()
                .any(|value| value.to_bits() != 0)
        {
            return Err(ValidationError::setup(
                "functional-item-vjp requires an untracked packed F32 CPU zero parent[512,512]",
            ));
        }

        let _record = train_station::enable_grad();
        let parent = input
            .detach()
            .requires_grad(true)
            .map_err(operation_error)?;

        let slabs = words.get(2)? == 1;
        let count = words.get(3)? as usize;
        let mut items = Vec::with_capacity(count);
        let mut seeds = Vec::with_capacity(count);

        for index in 0..count {
            let item = if slabs {
                parent.iter_axis(1).map_err(operation_error)?.nth(index * 7)
            } else {
                parent.iter().nth(index * 4093)
            }
            .expect("frozen functional item index");
            let seed = Tensor::from_iter(
                std::iter::repeat_n(index as f32 + 2.0, item.numel()),
                item.shape(),
            )
            .map_err(operation_error)?;
            items.push(item);
            seeds.push(seed);
        }

        Ok(Self {
            parent,
            items,
            seeds,
            slabs,
            gradient: None,
            packet: None,
        })
    }

    pub(crate) fn reset(&mut self) {
        self.gradient = None;
        self.packet = None;
    }

    pub(crate) fn invoke(&mut self, capture: bool) -> Result<(), ValidationError> {
        let outputs: Vec<_> = self.items.iter().collect();
        let mut result = Tensor::gradients(
            &outputs,
            &[&self.parent],
            GradientOptions::new().with_seeds(self.seeds.clone()),
        )
        .map_err(operation_error)?;

        let gradient = result.remove(0).expect("requested parent is used");
        gradient.eval().map_err(operation_error)?;

        if capture {
            if self.parent.grad().is_some() || self.items.iter().any(|item| item.grad().is_some()) {
                return Err(ValidationError::setup(
                    "functional-item-vjp changed an implicit slot",
                ));
            }

            let mut packet = vec![
                1i64,
                i64::from(self.slabs),
                self.items.len() as i64,
                512,
                512,
                0,
                0,
            ];

            packet.extend(
                gradient
                    .to_vec::<f32>()
                    .map_err(operation_error)?
                    .into_iter()
                    .map(|value| i64::from(value.to_bits())),
            );
            let count = packet.len();
            self.packet = Some(Tensor::from_iter(packet, &[count]).map_err(operation_error)?);
        }

        self.gradient = Some(gradient);
        Ok(())
    }

    pub(crate) fn publications(&mut self) -> Vec<Tensor> {
        self.gradient.take().into_iter().collect()
    }

    pub(crate) fn observe(&self) -> Result<Tensor, ValidationError> {
        self.packet
            .clone()
            .ok_or_else(|| ValidationError::setup("functional-item-vjp capture absent"))
    }
}

pub(super) fn apply(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    let mut owner = PreparedFunctional::new(inputs, words)?;
    owner.invoke(true)?;
    owner.observe()
}
