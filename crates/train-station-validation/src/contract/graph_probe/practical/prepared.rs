use train_station::{BackwardOptions, Tensor};

use crate::ValidationError;
use crate::contract::{GraphWords, operation_error};

/// Invocation-owned rotating slots or a snapshot destination, reset before warm compute.
#[derive(Debug)]
pub(crate) struct PreparedPractical {
    inputs: Vec<Tensor>,
    words: GraphWords,
    slots: Vec<Tensor>,
    outputs: Vec<Tensor>,
    alias: Option<Tensor>,
    saved: Option<Tensor>,
    seed: Option<Tensor>,
    packet: Option<Tensor>,
}

impl PreparedPractical {
    pub(crate) fn new(inputs: &[Tensor], words: &GraphWords) -> Result<Self, ValidationError> {
        super::validate_inputs(inputs)?;
        let opcode = words.get(0)?;
        if words.get(1)? != 1 || !matches!(opcode, 32 | 33) {
            return Err(ValidationError::setup(
                "prepared practical recipe requires revision 1",
            ));
        }

        let count = words.get(if opcode == 32 { 4 } else { 3 })? as usize;
        if opcode == 32 {
            if words.len() != 7
                || words.get(2)? > 1
                || words.get(3)? > 1
                || !matches!(words.get(4)?, 16 | 8192 | 16_777_216)
                || words.get(5)? != 6
                || words.get(6)? != 1 << 30
                || inputs.len() != 6
                || inputs.iter().any(|input| input.shape() != [count])
            {
                return Err(ValidationError::setup(
                    "rotating slots require three input pairs, six rounds and the 1 GiB budget",
                ));
            }
        } else if words.len() != 4
            || words.get(2)? > 3
            || !matches!(words.get(3)?, 16 | 8192 | 65_536 | 1_048_576)
            || inputs.len() != 2
            || inputs.iter().any(|input| input.shape() != [count])
        {
            return Err(ValidationError::setup(
                "destination requires unique/shared/saved/offset mode and frozen count",
            ));
        }

        let mut owner = Self {
            inputs: inputs.to_vec(),
            words: words.clone(),
            slots: Vec::new(),
            outputs: Vec::new(),
            alias: None,
            saved: None,
            seed: None,
            packet: None,
        };

        owner.reset()?;
        Ok(owner)
    }

    pub(crate) fn reset(&mut self) -> Result<(), ValidationError> {
        self.packet = None;
        self.retire();

        let count = self.inputs[0].numel();
        if self.words.get(0)? == 32 {
            for _ in 0..3 {
                self.slots
                    .push(Tensor::zeros(&[count]).map_err(operation_error)?);
            }
            return Ok(());
        }

        let source = self.inputs[0].to_vec::<f32>().map_err(operation_error)?;
        let mode = self.words.get(2)?;
        let target = if mode == 3 {
            let mut backing = Vec::with_capacity(count + 2);
            backing.push(0.0f32);
            backing.extend_from_slice(&source);
            backing.push(0.0);
            let base = Tensor::from_slice(&backing).map_err(operation_error)?;
            self.alias = Some(base.clone());
            base.narrow(0, 1, count).map_err(operation_error)?
        } else {
            Tensor::from_slice(&source).map_err(operation_error)?
        };

        let target = if mode == 2 {
            let _record = train_station::enable_grad();
            let target = target.requires_grad(true).map_err(operation_error)?;
            self.alias = Some(target.clone());
            self.saved = Some(target.square().map_err(operation_error)?);
            self.seed = Some(
                Tensor::from_iter(
                    (0..count).map(|index| ((index % 7) as f32 - 3.0) / 8.0),
                    &[count],
                )
                .map_err(operation_error)?,
            );
            // Mutate a storage snapshot while the saved graph keeps its leaf generation.
            target.detach()
        } else {
            if mode == 1 {
                self.alias = Some(target.clone());
            }
            target
        };

        self.slots.push(target);
        Ok(())
    }

    pub(crate) fn invoke(&mut self, capture: bool) -> Result<(), ValidationError> {
        self.outputs.clear();
        if self.words.get(0)? == 32 {
            let _guard = train_station::no_grad();
            let operation = self.words.get(2)?;
            let consumed = self.words.get(3)? != 0;
            let mut sums: Vec<Option<Tensor>> = (0..3).map(|_| None).collect();

            for round in 0..6 {
                let slot = round % 3;
                if operation == 0 {
                    self.slots[slot] = self.inputs[2 * slot]
                        .add(&self.inputs[2 * slot + 1])
                        .map_err(operation_error)?;
                } else {
                    self.slots[slot]
                        .copy_(&self.inputs[2 * slot])
                        .map_err(operation_error)?;
                }
                self.slots[slot].eval().map_err(operation_error)?;
                if consumed {
                    let sum = self.slots[slot].sum().map_err(operation_error)?;
                    sum.eval().map_err(operation_error)?;
                    sums[slot] = Some(sum);
                }
            }

            self.outputs = if consumed {
                sums.into_iter()
                    .map(|value| value.expect("each slot consumed twice"))
                    .collect()
            } else {
                self.slots.clone()
            };

            return self.finish(capture);
        }

        {
            let _guard = train_station::no_grad();
            crate::experiment::destination::add(&mut self.slots[0], &self.inputs[1])
                .map_err(operation_error)?;
            self.slots[0].eval().map_err(operation_error)?;
        }

        self.outputs.push(self.slots[0].clone());
        if let Some(alias) = &self.alias {
            self.outputs.push(alias.clone());
        }

        if let Some(saved) = &self.saved {
            saved
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(self.seed.as_ref().expect("saved seed").clone())
                        .with_retain(false),
                )
                .map_err(operation_error)?;
            self.outputs.push(
                self.alias
                    .as_ref()
                    .expect("saved leaf")
                    .grad()
                    .ok_or_else(|| ValidationError::setup("saved destination gradient absent"))?,
            );
        }

        self.finish(capture)
    }

    fn finish(&mut self, capture: bool) -> Result<(), ValidationError> {
        for output in &self.outputs {
            output.eval().map_err(operation_error)?;
        }

        self.packet = if capture {
            let packet = self.pack()?;
            packet.eval().map_err(operation_error)?;
            Some(packet)
        } else {
            None
        };

        self.retire();
        Ok(())
    }

    fn retire(&mut self) {
        self.outputs.clear();
        self.slots.clear();
        self.alias = None;
        self.saved = None;
        self.seed = None;
    }

    #[inline]
    pub(crate) fn publications(&self) -> Vec<Tensor> {
        self.packet.iter().cloned().collect()
    }

    pub(crate) fn observe(&self) -> Result<Tensor, ValidationError> {
        self.packet.clone().ok_or_else(|| {
            ValidationError::setup("practical observation requires captured invocation")
        })
    }

    fn pack(&self) -> Result<Tensor, ValidationError> {
        let _guard = train_station::no_grad();
        let flat = self
            .outputs
            .iter()
            .map(|output| output.reshape(&[output.numel()]))
            .collect::<Result<Vec<_>, _>>()
            .map_err(operation_error)?;

        Tensor::concatenate(&flat.iter().collect::<Vec<_>>(), 0).map_err(operation_error)
    }
}
