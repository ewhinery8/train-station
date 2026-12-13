//! Who owns a model's numbers. A [`Parameters`] is a plain application struct holding
//! every trainable leaf and every non-trainable buffer Tensor (such as running statistics) under
//! a unique name. Layers hold [`Param`] and [`Buffer`] handles into it, not Tensors, so:
//!
//! - the optimizer receives one contiguous `&mut [Tensor]` of leaves ([`Parameters::parameters_mut`]);
//! - a shared parameter is one [`Param`] used by two layers, and its gradients accumulate in one leaf;
//! - a frozen parameter is read through `detach`, so it never receives a gradient and an
//!   optimizer skips it (absent, not zero);
//! - an archive is the list of names and Tensors the container exposes.
//!
//! This is bookkeeping for the examples, not `torch.nn.Module`: no forward method, no traversal
//! of a user graph, nothing the Tensor core depends on.
use train_station::{Tensor, TensorError, no_grad};

use crate::ExampleError;
use crate::data::Stream;

/// An independent, untracked copy of `tensor`: a new buffer written by the checked snapshot
/// `copy_` (same shape, dtype and device or it fails), evaluated at once so no deferred read of
/// the source remains. The copy has no gradient identity.
pub fn checked_copy(tensor: &Tensor) -> Result<Tensor, TensorError> {
    let _guard = no_grad();
    let mut copy = Tensor::zeros(tensor.shape())?;
    copy.copy_(&tensor.detach())?;
    copy.eval()?;
    Ok(copy)
}

/// Handle of one trainable parameter in a [`Parameters`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Param(usize);

/// Handle of one non-trainable buffer Tensor (running statistics) in a [`Parameters`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Buffer(usize);

/// Source of initial values: a seeded stream, or zeros when the values are about to be
/// overwritten by a load. Both build identical shapes, so a layer is constructed by one code
/// path whether it is trained or reloaded.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Initializer {
    Random(Stream),
    Blank,
}

impl Initializer {
    #[inline]
    pub const fn random(seed: u64) -> Self {
        Self::Random(Stream::new(seed))
    }

    /// Normal values with standard deviation `scale` (zeros when blank).
    pub fn normal(&mut self, shape: &[usize], scale: f32) -> Result<Tensor, TensorError> {
        match self {
            Self::Random(stream) => stream.normal(shape, scale),
            Self::Blank => Tensor::zeros(shape),
        }
    }
}

/// Collects a model's parameters while its layers are constructed: every layer takes
/// `&mut Builder` and a name prefix, draws initial values from one [`Initializer`], and keeps the
/// returned handles. [`Builder::finish`] hands the filled [`Parameters`] to the application.
pub struct Builder {
    store: Parameters,
    init: Initializer,
}

impl Builder {
    #[inline]
    pub fn new(init: Initializer) -> Self {
        Self {
            store: Parameters::new(),
            init,
        }
    }

    /// A trainable parameter with normal initial values of standard deviation `scale`.
    pub fn normal(
        &mut self,
        name: &str,
        (shape, scale): (&[usize], f32),
    ) -> Result<Param, ExampleError> {
        let value = self.init.normal(shape, scale)?;
        self.store.add(name, value)
    }

    /// A trainable parameter filled with `value` (zero biases, unit gains).
    pub fn constant(
        &mut self,
        name: &str,
        (shape, value): (&[usize], f32),
    ) -> Result<Param, ExampleError> {
        self.store.add(name, Tensor::full(shape, value)?)
    }

    /// A non-trainable buffer Tensor filled with `value` (running statistics).
    pub fn buffer(
        &mut self,
        name: &str,
        (shape, value): (&[usize], f32),
    ) -> Result<Buffer, ExampleError> {
        self.store.add_buffer(name, Tensor::full(shape, value)?)
    }

    #[inline]
    pub fn finish(self) -> Parameters {
        self.store
    }
}

/// Named leaves and buffers. Names are unique across both kinds.
#[derive(Default)]
pub struct Parameters {
    names: Vec<String>,
    parameters: Vec<Tensor>,
    frozen: Vec<bool>,
    buffer_names: Vec<String>,
    buffers: Vec<Tensor>,
}

impl Parameters {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    fn check_name(&self, name: &str) -> Result<(), ExampleError> {
        let taken = self
            .names
            .iter()
            .chain(&self.buffer_names)
            .any(|have| have == name);

        if taken || name.is_empty() {
            return Err(ExampleError::Check(format!(
                "store name `{name}` is empty or already used"
            )));
        }

        Ok(())
    }

    /// Adds `value` as a new trainable leaf. A value that already carries history is
    /// detached first, so the store always owns a fresh leaf.
    pub fn add(&mut self, name: &str, value: Tensor) -> Result<Param, ExampleError> {
        self.check_name(name)?;
        self.parameters.push(value.detach().requires_grad(true)?);
        self.names.push(name.to_owned());
        self.frozen.push(false);
        Ok(Param(self.parameters.len() - 1))
    }

    /// Adds a non-trainable buffer Tensor (never differentiated, never given to an optimizer).
    pub fn add_buffer(&mut self, name: &str, value: Tensor) -> Result<Buffer, ExampleError> {
        self.check_name(name)?;
        self.buffers.push(value.detach());
        self.buffer_names.push(name.to_owned());
        Ok(Buffer(self.buffers.len() - 1))
    }

    /// The parameter as the forward pass should read it: the live leaf, or a detached view
    /// when the parameter is frozen. Both are cheap handles to the same storage.
    pub fn value(&self, param: Param) -> Tensor {
        let tensor = &self.parameters[param.0];
        if self.frozen[param.0] {
            tensor.detach()
        } else {
            tensor.clone()
        }
    }

    #[inline]
    pub fn buffer(&self, buffer: Buffer) -> &Tensor {
        &self.buffers[buffer.0]
    }

    #[inline]
    pub fn buffer_mut(&mut self, buffer: Buffer) -> &mut Tensor {
        &mut self.buffers[buffer.0]
    }

    pub fn set_frozen(&mut self, param: Param, frozen: bool) {
        self.frozen[param.0] = frozen;
    }

    #[inline]
    pub fn is_frozen(&self, param: Param) -> bool {
        self.frozen[param.0]
    }

    /// The leaves in registration order, the list an optimizer is built over and steps.
    #[inline]
    pub fn parameters(&self) -> &[Tensor] {
        &self.parameters
    }

    #[inline]
    pub fn parameters_mut(&mut self) -> &mut [Tensor] {
        &mut self.parameters
    }

    #[inline]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    #[inline]
    pub fn buffer_names(&self) -> &[String] {
        &self.buffer_names
    }

    /// Gradients in registration order; `None` for a parameter the loss never used (unused or frozen).
    pub fn gradients(&self) -> Vec<Option<Tensor>> {
        crate::optimizers::gradients_of(&self.parameters)
    }

    pub fn zero_gradients(&self) -> Result<(), TensorError> {
        crate::optimizers::zero_gradients(&self.parameters)
    }

    /// Total number of elements over all trainable parameters, counting a shared one once.
    pub fn parameter_elements(&self) -> usize {
        self.parameters.iter().map(Tensor::numel).sum()
    }

    /// Parameters then buffers, as `(name, tensor)`: the entries of a model archive.
    pub fn entries(&self) -> Vec<(&str, &Tensor)> {
        let parameters = self.names.iter().zip(&self.parameters);
        let buffers = self.buffer_names.iter().zip(&self.buffers);
        parameters
            .chain(buffers)
            .map(|(name, tensor)| (name.as_str(), tensor))
            .collect()
    }

    /// Expected `(name, shape)` of every entry, the shape contract a load validates.
    pub fn entry_shapes(&self) -> Vec<(String, Vec<usize>)> {
        self.entries()
            .into_iter()
            .map(|(name, tensor)| (name.to_owned(), tensor.shape().to_vec()))
            .collect()
    }

    /// Replaces every value with `loaded`, given in [`Self::entries`] order. Parameters become
    /// new leaves (an old leaf is never revived); freezing flags are kept. The caller has
    /// validated the shapes, so this cannot fail halfway.
    pub fn assign(&mut self, loaded: Vec<Tensor>) -> Result<(), TensorError> {
        let mut loaded = loaded.into_iter();
        let mut parameters = Vec::with_capacity(self.parameters.len());

        for _ in 0..self.parameters.len() {
            let tensor = loaded.next().expect("one loaded tensor per parameter");
            parameters.push(tensor.detach().requires_grad(true)?);
        }

        let buffers: Vec<Tensor> = loaded.collect();
        assert_eq!(
            buffers.len(),
            self.buffers.len(),
            "one loaded tensor per buffer"
        );

        self.parameters = parameters;
        self.buffers = buffers;

        Ok(())
    }

    /// A store with the same names, shapes and values whose tensors are independent: every
    /// parameter and buffer tensor is a [`checked_copy`], untracked (no leaf, no gradient) and
    /// frozen. This is how a DQN target network is made; cloning the handles of a tracked
    /// store would share the originals' gradient identity instead.
    pub fn frozen_copy(&self) -> Result<Self, TensorError> {
        Ok(Self {
            names: self.names.clone(),
            parameters: self
                .parameters
                .iter()
                .map(checked_copy)
                .collect::<Result<_, _>>()?,
            frozen: vec![true; self.parameters.len()],
            buffer_names: self.buffer_names.clone(),
            buffers: self
                .buffers
                .iter()
                .map(checked_copy)
                .collect::<Result<_, _>>()?,
        })
    }

    /// The same names and values as detached views of this store's own buffers (no copy): no
    /// tensor of the view has a gradient identity, so a graph built from it holds the values as
    /// constants. This is how a critic is read while the actor is trained through it: the
    /// critic's values are frozen for the pass, and the computation that consumes the actor's
    /// action stays differentiable. The view tracks the live values, so it must be dropped
    /// before the viewed store changes.
    pub fn frozen_view(&self) -> Self {
        Self {
            names: self.names.clone(),
            parameters: self.parameters.iter().map(Tensor::detach).collect(),
            frozen: vec![true; self.parameters.len()],
            buffer_names: self.buffer_names.clone(),
            buffers: self.buffers.iter().map(Tensor::detach).collect(),
        }
    }

    /// Polyak averaging, under `no_grad`: every parameter becomes
    /// `(1 - tau) * own + tau * source` (so `tau` is the weight of the *source*; `tau = 1` is a
    /// copy and `tau = 0` leaves the values alone). Buffer tensors are copied, not averaged.
    /// Names and shapes must agree; every new value is built and evaluated before any is
    /// stored, so a failure changes nothing, and each result is a new buffer (an averaged
    /// target never aliases the source). A frozen parameter receives the untracked result itself,
    /// any other parameter a new leaf.
    pub fn soft_update_from(&mut self, source: &Self, tau: f32) -> Result<(), ExampleError> {
        *self = self.blended(source, tau)?;
        Ok(())
    }

    /// The store [`Self::soft_update_from`] would produce, leaving this one unchanged.
    pub fn blended(&self, source: &Self, tau: f32) -> Result<Self, ExampleError> {
        if self.names != source.names || self.buffer_names != source.buffer_names {
            return Err(ExampleError::Check(
                "an averaged update needs stores with the same names".into(),
            ));
        }
        if !(0.0..=1.0).contains(&tau) {
            return Err(ExampleError::Check(
                "the averaging weight lies in [0, 1]".into(),
            ));
        }

        let _guard = no_grad();
        let (keep, take) = (Tensor::scalar(1.0 - tau)?, Tensor::scalar(tau)?);

        let mut parameters = Vec::with_capacity(self.parameters.len());
        for ((own, new), &frozen) in self
            .parameters
            .iter()
            .zip(&source.parameters)
            .zip(&self.frozen)
        {
            if own.shape() != new.shape() {
                return Err(ExampleError::Check(
                    "an averaged update needs equal shapes".into(),
                ));
            }
            let value = own.detach().mul(&keep)?.add(&new.detach().mul(&take)?)?;
            value.eval()?;
            parameters.push(if frozen {
                value
            } else {
                value.requires_grad(true)?
            });
        }

        let buffers = source
            .buffers
            .iter()
            .zip(&self.buffers)
            .map(|(new, own)| {
                if new.shape() != own.shape() {
                    return Err(ExampleError::Check(
                        "an averaged update needs equal shapes".into(),
                    ));
                }
                Ok(checked_copy(new)?)
            })
            .collect::<Result<Vec<_>, ExampleError>>()?;

        Ok(Self {
            names: self.names.clone(),
            parameters,
            frozen: self.frozen.clone(),
            buffer_names: self.buffer_names.clone(),
            buffers,
        })
    }
}
