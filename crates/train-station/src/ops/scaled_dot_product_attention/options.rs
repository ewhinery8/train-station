use crate::{ErrorKind, GeneratorState, TensorError};

/// Causal, scaling, dropout and grouped-query options for
/// [`Tensor::scaled_dot_product_attention_with`](crate::Tensor::scaled_dot_product_attention_with).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct AttentionOptions {
    packed: PackedOptions,
    dropout_bits: u64,
    generator: GeneratorState,
    enable_gqa: bool,
}

impl AttentionOptions {
    #[inline]
    /// Noncausal attention with default scaling, no dropout and no grouped-query expansion.
    pub const fn new() -> Self {
        Self {
            packed: PackedOptions {
                causal: false,
                scale_bits: None,
                grouped: false,
            },
            dropout_bits: 0,
            generator: GeneratorState {
                seed: 0,
                counter: 0,
            },
            enable_gqa: false,
        }
    }

    #[inline]
    /// Whether attention excludes keys after the query position.
    pub const fn causal(self) -> bool {
        self.packed.causal()
    }

    #[inline]
    /// Explicit score scale; `None` uses the inverse square root of query depth.
    pub const fn scale(self) -> Option<f64> {
        self.packed.scale()
    }

    #[inline]
    /// Probability of dropping each attention score.
    pub const fn dropout_p(self) -> f64 {
        f64::from_bits(self.dropout_bits)
    }

    #[inline]
    /// Stateless random stream coordinates used for dropout.
    pub const fn generator(self) -> GeneratorState {
        self.generator
    }

    #[inline]
    /// Whether key/value heads may be repeated to match query heads.
    pub const fn enable_gqa(self) -> bool {
        self.enable_gqa
    }

    #[inline]
    /// Enables or disables the causal mask.
    pub const fn with_causal(mut self, causal: bool) -> Self {
        self.packed.causal = causal;
        self
    }

    #[inline]
    /// Overrides score scaling, or restores depth-based scaling with `None`.
    pub const fn with_scale(mut self, scale: Option<f64>) -> Self {
        self.packed.scale_bits = match scale {
            Some(value) => Some(value.to_bits()),
            None => None,
        };
        self
    }

    /// Probability of dropping a score, checked in [0, 1] when attention is called.
    #[inline]
    pub const fn with_dropout_p(mut self, dropout_p: f64) -> Self {
        self.dropout_bits = dropout_p.to_bits();
        self
    }

    /// Explicit stream coordinates; defaults to seed 0, counter 0. Calls do not advance it.
    #[inline]
    pub const fn with_generator(mut self, generator: GeneratorState) -> Self {
        self.generator = generator;
        self
    }

    #[inline]
    /// Enables or disables grouped-query head expansion.
    pub const fn with_enable_gqa(mut self, enable_gqa: bool) -> Self {
        self.enable_gqa = enable_gqa;
        self
    }

    pub(super) fn validate(self) -> Result<(), TensorError> {
        if !(0.0..=1.0).contains(&self.dropout_p()) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "attention dropout_p must be in [0, 1]",
            ));
        }

        Ok(())
    }

    #[inline]
    pub(super) const fn packed(self) -> PackedOptions {
        PackedOptions {
            grouped: self.enable_gqa,
            ..self.packed
        }
    }
}

impl Default for AttentionOptions {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

// Packed F32 calls cannot use dropout. Keep unused stream coordinates out of their
// persistent attributes and preserve the original operation key.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct PackedOptions {
    causal: bool,
    scale_bits: Option<u64>,
    /// Whether each key and value head serves a run of consecutive query heads.
    grouped: bool,
}

impl PackedOptions {
    #[inline]
    pub(super) const fn causal(self) -> bool {
        self.causal
    }

    #[inline]
    pub(super) const fn grouped(self) -> bool {
        self.grouped
    }

    #[inline]
    pub(super) const fn scale(self) -> Option<f64> {
        match self.scale_bits {
            Some(bits) => Some(f64::from_bits(bits)),
            None => None,
        }
    }

    /// The score scale as the one F32 every query element is multiplied by.
    #[inline]
    pub(super) fn factor(self, depth: usize) -> f32 {
        self.scale().unwrap_or_else(|| 1.0 / (depth as f64).sqrt()) as f32
    }
}
