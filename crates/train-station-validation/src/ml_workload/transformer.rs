//! Candidate side of the `transformer_adam` workload: the examples' `Embedding`, `LayerNorm`,
//! `MultiheadAttention` (integer-`arange` causal mask, the fused causal option or an explicit Bool mask
//! with unequal query and key lengths through `cross`), `ResidualFeedforward`, `mse` and
//! `AdamW` (Adam is `AdamW` with no decay).
use train_station::Tensor;
use train_station_examples::layers::Activation;
use train_station_examples::layers::attention::{AttentionMask, MultiheadAttention, causal_mask};
use train_station_examples::layers::embedding::Embedding;
use train_station_examples::layers::feedforward::ResidualFeedforward;
use train_station_examples::layers::linear::Linear;
use train_station_examples::layers::norm::LayerNorm;
use train_station_examples::losses::mse_loss;
use train_station_examples::optimizers::AdamW;
use train_station_examples::store::{Builder, Initializer, Parameters, checked_copy};

use super::{Packer, lift};
use crate::ValidationError;
use crate::contract::operation_error;
use crate::ml_workload::transformer_spec::{
    GATE_UPDATES, MaskKind, TiedTableFault, TransformerSpec,
};

pub(super) struct Run {
    spec: TransformerSpec,
    embedding: Embedding,
    norm: LayerNorm,
    attention: MultiheadAttention,
    block: ResidualFeedforward,
    store: Parameters,
    optimizer: AdamW,
    data: Vec<Tensor>,
}

impl Run {
    /// `inputs` are the initial parameters, then per update the token ids, the context ids and
    /// the Bool mask (explicit masks only) and the target.
    ///
    /// # Errors
    /// A setup error for the reference-only attributes: the mask polarity flip, masking after
    /// the softmax, an omitted score scale or a missing shared-table gradient contribution.
    pub(super) fn new(spec: &TransformerSpec, inputs: &[Tensor]) -> Result<Self, ValidationError> {
        if spec.flip_mask
            || spec.mask_after_softmax
            || spec.omit_scale
            || spec.table_fault != TiedTableFault::None
        {
            return Err(ValidationError::setup(
                "the transformer preserves mask polarity, pre-softmax masking, score scaling and both table gradients",
            ));
        }

        let mut builder = Builder::new(Initializer::Blank);
        let embedding =
            Embedding::new(&mut builder, "emb", (spec.vocabulary, spec.width)).map_err(lift)?;
        let norm = LayerNorm::new(&mut builder, "ln1", spec.width).map_err(lift)?;
        let attention = MultiheadAttention::new(&mut builder, "attn", (spec.width, spec.heads))
            .map_err(lift)?;
        let block = ResidualFeedforward::new(
            &mut builder,
            "block",
            (spec.width, spec.hidden, Activation::Gelu),
        )
        .map_err(lift)?;

        if spec.zero_gate {
            builder
                .constant("gate", (&[super::transformer_spec::GATE_LENGTH], 0.0))
                .map_err(lift)?;
        }

        let mut store = builder.finish();

        if store.entry_shapes() != spec.parameter_shapes() {
            return Err(ValidationError::setup(
                "the examples layers disagree with the workload shapes",
            ));
        }

        let count = store.parameters().len();
        let initial = inputs[..count]
            .iter()
            .map(checked_copy)
            .collect::<Result<Vec<_>, _>>()
            .map_err(operation_error)?;
        store.assign(initial).map_err(operation_error)?;

        let optimizer = AdamW::new(spec.settings, store.parameters()).map_err(operation_error)?;

        Ok(Self {
            spec: spec.clone(),
            embedding,
            norm,
            attention,
            block,
            store,
            optimizer,
            data: inputs[count..].to_vec(),
        })
    }

    #[inline]
    pub(super) fn publications(&self) -> Vec<Tensor> {
        self.store.parameters().to_vec()
    }

    /// One update: forward, backward, the optimizer step, then the values in layout order.
    pub(super) fn update(
        &mut self,
        step: usize,
        capture: bool,
    ) -> Result<Vec<f32>, ValidationError> {
        let spec = &self.spec;
        let per_update = spec.inputs_per_update();
        let cursor = step * per_update;
        let store = &self.store;
        let ids = &self.data[cursor];
        let target = &self.data[cursor + per_update - 1];

        let embedded = self
            .embedding
            .forward(store, ids)
            .map_err(operation_error)?;
        let queries = self
            .norm
            .forward(store, &embedded)
            .map_err(operation_error)?;

        let (context, mask) = match spec.mask {
            MaskKind::Explicit => {
                let context = self
                    .embedding
                    .forward(store, &self.data[cursor + 1])
                    .map_err(operation_error)?;
                (
                    self.norm
                        .forward(store, &context)
                        .map_err(operation_error)?,
                    Some(self.data[cursor + 2].clone()),
                )
            }
            MaskKind::Causal => (
                queries.clone(),
                Some(causal_mask(spec.queries).map_err(operation_error)?),
            ),
            MaskKind::FusedCausal => (queries.clone(), None),
        };

        let selection = match (&mask, spec.mask) {
            (Some(mask), _) => AttentionMask::Explicit(mask),
            (None, _) => AttentionMask::Causal,
        };

        let attended = self
            .attention
            .cross(store, (&queries, &context, selection))
            .map_err(operation_error)?;
        let hidden = embedded.add(&attended).map_err(operation_error)?;
        let block = self
            .block
            .forward(store, &hidden)
            .map_err(operation_error)?;

        let (output, block) = if spec.tied_output {
            let output = Linear {
                weight: self.embedding.table,
                bias: None,
            }
            .forward(store, &block)
            .map_err(operation_error)?;
            (output, Some(block))
        } else {
            (block, None)
        };

        let mut loss = mse_loss(&output, target).map_err(operation_error)?;
        if spec.zero_gate {
            let gate = store
                .parameters()
                .last()
                .expect("the gate is the last parameter");
            let coefficient = Tensor::scalar(if step < GATE_UPDATES { 1.0f32 } else { 0.0 })
                .map_err(operation_error)?;
            let term = gate
                .sum()
                .and_then(|sum| sum.mul(&coefficient))
                .map_err(operation_error)?;
            loss = loss.add(&term).map_err(operation_error)?;
        }

        loss.backward().map_err(operation_error)?;

        let mut pack = Packer::with_capture(capture);
        pack.push_tensors(&[loss])?;
        let gradients = self.store.gradients();
        pack.push_gradients(self.store.parameters(), &gradients)?;
        pack.push_tensors(&[output, attended])?;
        if let Some(block) = block {
            pack.push_tensors(&[block, embedded])?;
        }

        self.optimizer
            .step(self.store.parameters_mut(), &gradients)
            .map_err(operation_error)?;
        pack.push_tensors(self.store.parameters())?;
        pack.push_tensors(self.optimizer.first_moment())?;
        pack.push_tensors(self.optimizer.second_moment())?;
        pack.push_tensors(self.optimizer.second_moment_max())?;
        let counts: Vec<f32> = self
            .optimizer
            .steps()
            .iter()
            .map(|count| *count as f32)
            .collect();
        pack.push(&counts);
        self.store.zero_gradients().map_err(operation_error)?;

        Ok(pack.finish())
    }
}
