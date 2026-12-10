//! The `transformer_adam` workload: one pre-normalized attention block with an embedding, a
//! residual feed-forward sublayer and Adam or AdamW (optionally AMSGrad).
//!
//! `ids -> embedding -> x`; `h = x + attention(norm(x), norm(context), mask)`;
//! `block = h + feedforward(norm(h))`; `out = block`, or `linear(block, embedding_table)`
//! for a tied output; loss `mse(out, target)`, plus an optional gate term
//! `coefficient * sum(gate)` whose coefficient is 1 for the first two updates and exactly 0
//! afterwards, so the gate parameter has a present but all-zero gradient from the third update.
//!
//! The mask is either the causal mask built from an integer `arange` (self-attention, equal
//! lengths) or an imported Bool mask `[B, 1, queries, keys]` over a separate context sequence
//! (unequal lengths). A Bool `true` takes part.
use train_station_examples::optimizers::AdamWSettings;

use crate::ValidationError;
use crate::ml_workload::layout::{Builder, ELEMENTWISE_STAGES, Group};
use crate::ml_workload::spec::{
    AMSGRAD, Cursor, ElementType, FLIP_MASK, InputSpec, KIND_TRANSFORMER, MASK_AFTER_SOFTMAX,
    OMIT_SCALE, ZERO_GATE, push_f32,
};

/// Length of the gate parameter.
pub const GATE_LENGTH: usize = 3;
/// Updates that carry the gate term; the term is exactly zero afterwards.
pub const GATE_UPDATES: usize = 2;

/// Attention mask form of a transformer workload.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum MaskKind {
    /// Self-attention with `i >= j` from integer `arange`s (a Bool mask built by the block's
    /// helper), no imported mask.
    Causal,
    /// Self-attention with the library's fused causal option instead of a mask Tensor.
    FusedCausal,
    /// A context sequence of its own and an imported Bool mask.
    Explicit,
}

/// Reference-only omission of one contribution to the shared table gradient.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum TiedTableFault {
    None,
    OmitProjection,
    OmitLookup,
}

/// One transformer-block workload: shapes, mask, output tying and optimizer.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformerSpec {
    pub vocabulary: usize,
    pub width: usize,
    pub heads: usize,
    pub hidden: usize,
    pub batch: usize,
    pub queries: usize,
    pub keys: usize,
    pub mask: MaskKind,
    /// Project the block output through the input embedding table, without a bias.
    pub tied_output: bool,
    pub table_fault: TiedTableFault,
    /// Adam (no decay) when set, AdamW otherwise; `settings.weight_decay` is zero for Adam.
    pub adam: bool,
    pub settings: AdamWSettings,
    pub zero_gate: bool,
    /// Reference only: the mask has the opposite polarity.
    pub flip_mask: bool,
    /// Reference only: probabilities are masked after the softmax and not renormalized.
    pub mask_after_softmax: bool,
    /// Reference only: scores are not scaled by `1 / sqrt(head_width)`.
    pub omit_scale: bool,
}

impl TransformerSpec {
    pub(super) fn words(&self) -> (u32, u32, u32, Vec<u32>) {
        let mut flags = AMSGRAD * u32::from(self.settings.amsgrad);
        flags |= ZERO_GATE * u32::from(self.zero_gate);
        flags |= FLIP_MASK * u32::from(self.flip_mask);
        flags |= MASK_AFTER_SOFTMAX * u32::from(self.mask_after_softmax);
        flags |= OMIT_SCALE * u32::from(self.omit_scale);

        let optimizer = if self.adam {
            super::spec::OPTIMIZER_ADAM
        } else {
            super::spec::OPTIMIZER_ADAMW
        };

        let mut tail = vec![
            self.vocabulary as u32,
            self.width as u32,
            self.heads as u32,
            self.hidden as u32,
            self.batch as u32,
            self.queries as u32,
            self.keys as u32,
            match self.mask {
                MaskKind::Causal => 0,
                MaskKind::Explicit => 1,
                MaskKind::FusedCausal => 2,
            },
            u32::from(self.tied_output),
            match self.table_fault {
                TiedTableFault::None => 0,
                TiedTableFault::OmitProjection => 1,
                TiedTableFault::OmitLookup => 2,
            },
        ];

        let settings = self.settings;
        push_f32(
            &mut tail,
            &[
                settings.learning_rate,
                settings.beta1,
                settings.beta2,
                settings.epsilon,
                settings.weight_decay,
            ],
        );

        (KIND_TRANSFORMER, optimizer, flags, tail)
    }

    pub(super) fn decode(
        cursor: &mut Cursor<'_>,
        (flags, adam): (u32, bool),
    ) -> Result<Self, ValidationError> {
        if flags & !(AMSGRAD | ZERO_GATE | FLIP_MASK | MASK_AFTER_SOFTMAX | OMIT_SCALE) != 0 {
            return Err(ValidationError::setup(
                "flag does not belong to the transformer workload",
            ));
        }

        let (vocabulary, width, heads, hidden) = (
            cursor.count()?,
            cursor.count()?,
            cursor.count()?,
            cursor.count()?,
        );
        let (batch, queries, keys) = (cursor.count()?, cursor.count()?, cursor.count()?);

        let mask = match cursor.word()? {
            0 => MaskKind::Causal,
            1 => MaskKind::Explicit,
            2 => MaskKind::FusedCausal,
            _ => return Err(ValidationError::setup("unknown attention mask kind")),
        };

        let tied_output = match cursor.word()? {
            0 => false,
            1 => true,
            _ => return Err(ValidationError::setup("unknown transformer output kind")),
        };

        let table_fault = match cursor.word()? {
            0 => TiedTableFault::None,
            1 if tied_output => TiedTableFault::OmitProjection,
            2 if tied_output => TiedTableFault::OmitLookup,
            _ => return Err(ValidationError::setup("invalid tied-table fault")),
        };

        let settings = AdamWSettings {
            amsgrad: flags & AMSGRAD != 0,
            learning_rate: cursor.real()?,
            beta1: cursor.real()?,
            beta2: cursor.real()?,
            epsilon: cursor.real()?,
            weight_decay: cursor.real()?,
        };

        let sizes = [vocabulary, width, heads, hidden, batch, queries, keys];
        let valid = !sizes.contains(&0)
            && width.is_multiple_of(heads)
            && (mask == MaskKind::Explicit || queries == keys)
            && !(adam && settings.weight_decay != 0.0);

        if !valid {
            return Err(ValidationError::setup(
                "the transformer workload shape is not valid",
            ));
        }

        Ok(Self {
            vocabulary,
            width,
            heads,
            hidden,
            batch,
            queries,
            keys,
            mask,
            tied_output,
            table_fault,
            adam,
            settings,
            zero_gate: flags & ZERO_GATE != 0,
            flip_mask: flags & FLIP_MASK != 0,
            mask_after_softmax: flags & MASK_AFTER_SOFTMAX != 0,
            omit_scale: flags & OMIT_SCALE != 0,
        })
    }

    /// Name and shape of every parameter, in the order the candidate's store builds them.
    pub fn parameter_shapes(&self) -> Vec<(String, Vec<usize>)> {
        let (width, hidden) = (self.width, self.hidden);
        let mut shapes = vec![
            ("emb".to_owned(), vec![self.vocabulary, width]),
            ("ln1.gain".to_owned(), vec![width]),
            ("ln1.shift".to_owned(), vec![width]),
        ];

        for part in ["query", "key", "value", "output"] {
            shapes.push((format!("attn.{part}.weight"), vec![width, width]));
            shapes.push((format!("attn.{part}.bias"), vec![width]));
        }

        shapes.extend([
            ("block.norm.gain".to_owned(), vec![width]),
            ("block.norm.shift".to_owned(), vec![width]),
            ("block.inner.0.weight".to_owned(), vec![hidden, width]),
            ("block.inner.0.bias".to_owned(), vec![hidden]),
            ("block.inner.1.weight".to_owned(), vec![width, hidden]),
            ("block.inner.1.bias".to_owned(), vec![width]),
        ]);

        if self.zero_gate {
            shapes.push(("gate".to_owned(), vec![GATE_LENGTH]));
        }

        shapes
    }

    pub(super) fn input_specs(&self, steps: usize) -> Vec<InputSpec> {
        let input = |element, shape: Vec<usize>| InputSpec { element, shape };

        let mut inputs: Vec<InputSpec> = self
            .parameter_shapes()
            .into_iter()
            .map(|(_, shape)| input(ElementType::F32, shape))
            .collect();

        for _ in 0..steps {
            inputs.push(input(ElementType::I64, vec![self.batch, self.queries]));

            if self.mask == MaskKind::Explicit {
                inputs.push(input(ElementType::I64, vec![self.batch, self.keys]));
                inputs.push(input(
                    ElementType::Bool,
                    vec![self.batch, 1, self.queries, self.keys],
                ));
            }

            inputs.push(input(
                ElementType::F32,
                vec![self.batch, self.queries, self.output_width()],
            ));
        }

        inputs
    }

    /// Number of inputs one update consumes.
    #[inline]
    pub const fn inputs_per_update(&self) -> usize {
        match self.mask {
            MaskKind::Causal | MaskKind::FusedCausal => 2,
            MaskKind::Explicit => 4,
        }
    }

    /// Last dimension of the observed output and regression target.
    #[inline]
    pub const fn output_width(&self) -> usize {
        if self.tied_output {
            self.vocabulary
        } else {
            self.width
        }
    }

    pub(super) fn layout(&self, builder: &mut Builder) {
        let (width, hidden, heads) = (self.width as u64, self.hidden as u64, self.heads as u64);
        let keys = self.keys as u64;
        let stages = 2 * ELEMENTWISE_STAGES;

        // Layer norm, projection, scores, softmax normalization, weighted sum, output
        // projection: the attention branch.
        let attention = width + width + width / heads + keys + keys + width;
        let block = attention + width + width + hidden;
        let forward = block + if self.tied_output { width } else { 0 };
        let positions = (self.batch * self.queries.max(self.keys)) as u64;
        let projection = if self.tied_output {
            width + self.vocabulary as u64
        } else {
            0
        };
        let gradient = 2 * block + projection + positions + stages;

        let shapes = self.parameter_shapes();
        let numel = |shape: &[usize]| shape.iter().product::<usize>();
        let elements = self.batch * self.queries * self.output_width();
        let hidden_elements = self.batch * self.queries * self.width;

        builder.push(
            ("loss", Group::Loss),
            (1, forward + elements as u64 + stages),
        );
        builder.push(("flags", Group::Flags), (shapes.len(), 0));

        for (name, shape) in &shapes {
            builder.push((name, Group::Gradient), (numel(shape), gradient));
        }

        builder.push(("output", Group::Output), (elements, forward + stages));
        builder.push(
            ("attention", Group::Activation),
            (hidden_elements, attention + stages),
        );

        if self.tied_output {
            builder.push(
                ("block", Group::Activation),
                (hidden_elements, block + stages),
            );
            builder.push(("embedding", Group::Activation), (hidden_elements, stages));
        }

        let state = [
            Group::Parameter,
            Group::FirstMoment,
            Group::SecondMoment,
            Group::SecondMomentMax,
        ];
        for group in state {
            if group == Group::SecondMomentMax && !self.settings.amsgrad {
                continue;
            }

            for (name, shape) in &shapes {
                builder.push((name, group), (numel(shape), gradient));
            }
        }

        for (name, _) in &shapes {
            builder.push((name, Group::Count), (1, 0));
        }
    }
}
