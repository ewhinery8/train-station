//! Recurrent cells: one step of a loop the application writes. The parameters are [`Param`] handles, so
//! calling a cell at every time step reuses one set of leaves and the backward pass sums their
//! gradients over time. Gate parameters are stored fused (`gates * hidden` rows) and split with
//! `narrow` on the last axis; each cell documents its gate order.
use train_station::{ErrorKind, Tensor, TensorError};

use crate::ExampleError;
use crate::store::{Builder, Param, Parameters};

/// Input width and hidden width of a cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CellShape {
    pub input: usize,
    pub hidden: usize,
}

/// `[batch, hidden]` zeros, the usual initial state.
pub fn zero_state(batch: usize, hidden: usize) -> Result<Tensor, TensorError> {
    Tensor::zeros(&[batch, hidden])
}

/// Gate `index` of a fused `[..., gates * hidden]` Tensor.
fn gate(fused: &Tensor, (index, hidden): (usize, usize)) -> Result<Tensor, TensorError> {
    fused.narrow(-1, (index * hidden) as i64, hidden)
}

/// A step takes `x [B, I]` and states `[B, H]` of one batch: a rank-one input or a batch of one
/// would otherwise broadcast against the state and run without error.
fn check_batch(input: &Tensor, states: &[&Tensor]) -> Result<(), TensorError> {
    let is_one_batch = input.rank() == 2
        && states
            .iter()
            .all(|state| state.rank() == 2 && state.shape()[0] == input.shape()[0]);
    if is_one_batch {
        return Ok(());
    }

    Err(TensorError::new(
        ErrorKind::Shape,
        "a recurrent step needs a rank-2 input and states with the same batch size",
    ))
}

/// Fused parameters `input_weight [gates*H, I]`, `hidden_weight [gates*H, H]` and biases.
fn fused_parameters(
    builder: &mut Builder,
    name: &str,
    (shape, gates): (CellShape, usize),
) -> Result<(Param, Param), ExampleError> {
    if shape.hidden == 0 {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "a recurrent cell needs a nonzero hidden width",
        )
        .into());
    }

    let scale = (shape.hidden as f32).sqrt().recip();
    let rows = gates * shape.hidden;
    Ok((
        builder.normal(
            &format!("{name}.input_weight"),
            (&[rows, shape.input], scale),
        )?,
        builder.normal(
            &format!("{name}.hidden_weight"),
            (&[rows, shape.hidden], scale),
        )?,
    ))
}

/// `torch.nn.RNNCell`: `h' = tanh(x Wxᵀ + h Whᵀ + b)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RnnCell {
    pub input_weight: Param,
    pub hidden_weight: Param,
    pub bias: Param,
}

impl RnnCell {
    pub fn new(builder: &mut Builder, name: &str, shape: CellShape) -> Result<Self, ExampleError> {
        let (input_weight, hidden_weight) = fused_parameters(builder, name, (shape, 1))?;
        let bias = builder.constant(&format!("{name}.bias"), (&[shape.hidden], 0.0))?;
        Ok(Self {
            input_weight,
            hidden_weight,
            bias,
        })
    }

    /// `x [B, I], h [B, H] -> h' [B, H]`.
    pub fn forward(
        &self,
        store: &Parameters,
        (input, hidden): (&Tensor, &Tensor),
    ) -> Result<Tensor, TensorError> {
        check_batch(input, &[hidden])?;

        let from_input = input.linear(
            &store.value(self.input_weight),
            Some(&store.value(self.bias)),
        )?;
        let from_hidden = hidden.linear(&store.value(self.hidden_weight), None)?;
        from_input.add(&from_hidden)?.tanh()
    }
}

/// `torch.nn.GRUCell` with PyTorch's gate order `(reset, update, new)`:
///
/// `r = σ(Wxr x + bxr + Whr h + bhr)`, `z = σ(Wxz x + bxz + Whz h + bhz)`,
/// `n = tanh(Wxn x + bxn + r ⊙ (Whn h + bhn))`, `h' = (1 - z) ⊙ n + z ⊙ h`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct GruCell {
    pub input_weight: Param,
    pub hidden_weight: Param,
    pub input_bias: Param,
    pub hidden_bias: Param,
    pub hidden: usize,
}

impl GruCell {
    pub fn new(builder: &mut Builder, name: &str, shape: CellShape) -> Result<Self, ExampleError> {
        let (input_weight, hidden_weight) = fused_parameters(builder, name, (shape, 3))?;
        let rows = 3 * shape.hidden;
        Ok(Self {
            input_weight,
            hidden_weight,
            input_bias: builder.constant(&format!("{name}.input_bias"), (&[rows], 0.0))?,
            hidden_bias: builder.constant(&format!("{name}.hidden_bias"), (&[rows], 0.0))?,
            hidden: shape.hidden,
        })
    }

    /// `x [B, I], h [B, H] -> h' [B, H]`; the fused gate Tensors are `[B, 3H]`.
    pub fn forward(
        &self,
        store: &Parameters,
        (input, hidden): (&Tensor, &Tensor),
    ) -> Result<Tensor, TensorError> {
        check_batch(input, &[hidden])?;

        let size = self.hidden;
        let from_input = input.linear(
            &store.value(self.input_weight),
            Some(&store.value(self.input_bias)),
        )?;
        let from_hidden = hidden.linear(
            &store.value(self.hidden_weight),
            Some(&store.value(self.hidden_bias)),
        )?;

        let reset = gate(&from_input, (0, size))?
            .add(&gate(&from_hidden, (0, size))?)?
            .sigmoid()?;
        let update = gate(&from_input, (1, size))?
            .add(&gate(&from_hidden, (1, size))?)?
            .sigmoid()?;
        let candidate = gate(&from_input, (2, size))?
            .add(&reset.mul(&gate(&from_hidden, (2, size))?)?)?
            .tanh()?;

        let keep = Tensor::scalar(1.0f32)?.sub(&update)?;
        keep.mul(&candidate)?.add(&update.mul(hidden)?)
    }
}

/// Hidden and cell state of an LSTM, each `[batch, hidden]`.
#[derive(Clone)]
pub struct LstmState {
    pub hidden: Tensor,
    pub cell: Tensor,
}

impl LstmState {
    pub fn zeros(batch: usize, hidden: usize) -> Result<Self, TensorError> {
        Ok(Self {
            hidden: zero_state(batch, hidden)?,
            cell: zero_state(batch, hidden)?,
        })
    }

    /// Cuts the history: both states keep their values but forget how they were computed.
    pub fn detach(&self) -> Self {
        Self {
            hidden: self.hidden.detach(),
            cell: self.cell.detach(),
        }
    }
}

/// `torch.nn.LSTMCell` with gate order `(input, forget, cell candidate, output)`:
///
/// `c' = f ⊙ c + i ⊙ g`, `h' = o ⊙ tanh(c')`, with `i, f, o = σ(...)` and `g = tanh(...)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct LstmCell {
    pub input_weight: Param,
    pub hidden_weight: Param,
    pub bias: Param,
    pub hidden: usize,
}

impl LstmCell {
    pub fn new(builder: &mut Builder, name: &str, shape: CellShape) -> Result<Self, ExampleError> {
        let (input_weight, hidden_weight) = fused_parameters(builder, name, (shape, 4))?;
        Ok(Self {
            input_weight,
            hidden_weight,
            bias: builder.constant(&format!("{name}.bias"), (&[4 * shape.hidden], 0.0))?,
            hidden: shape.hidden,
        })
    }

    /// `x [B, I], state -> state'`; the fused gate Tensor is `[B, 4H]`.
    pub fn forward(
        &self,
        store: &Parameters,
        (input, state): (&Tensor, &LstmState),
    ) -> Result<LstmState, TensorError> {
        check_batch(input, &[&state.hidden, &state.cell])?;

        let size = self.hidden;
        let fused = input
            .linear(
                &store.value(self.input_weight),
                Some(&store.value(self.bias)),
            )?
            .add(
                &state
                    .hidden
                    .linear(&store.value(self.hidden_weight), None)?,
            )?;

        let input_gate = gate(&fused, (0, size))?.sigmoid()?;
        let forget_gate = gate(&fused, (1, size))?.sigmoid()?;
        let candidate = gate(&fused, (2, size))?.tanh()?;
        let output_gate = gate(&fused, (3, size))?.sigmoid()?;

        let cell = forget_gate
            .mul(&state.cell)?
            .add(&input_gate.mul(&candidate)?)?;
        let hidden = output_gate.mul(&cell.tanh()?)?;

        Ok(LstmState { hidden, cell })
    }
}
