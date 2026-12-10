//! Deterministic cuts of pending numeric work; weak roots do not extend save lifetimes.
use std::collections::HashSet;
use std::rc::{Rc, Weak};

use crate::error::TensorError;
use crate::execution::Value;
use crate::tensor::Tensor;

const BINDINGS: usize = 64;
const BYTES: usize = 16 * 1024 * 1024;

#[derive(Default)]
pub(crate) struct DeferredWork {
    roots: Vec<Weak<Value>>,
    walk: Vec<Rc<Value>>,
    seen: HashSet<*const Value>,
    bindings: usize,
    bytes: usize,
    #[cfg(test)]
    pub(super) admission_count: usize,
    #[cfg(test)]
    pub(super) flush_count: usize,
}

impl DeferredWork {
    pub(crate) fn admit(&mut self, tensor: &Tensor) -> Result<(), TensorError> {
        if !tensor.value().fusion_pending() {
            return Ok(());
        }

        if let Some((bindings, bytes)) = self.count(tensor.value())
            && bindings <= BINDINGS - self.bindings
            && bytes <= BYTES - self.bytes
        {
            self.bindings += bindings;
            self.bytes += bytes;
            self.roots.push(Rc::downgrade(tensor.value()));
            #[cfg(test)]
            {
                self.admission_count += 1;
            }
            return Ok(());
        }

        self.flush()?;
        if let Some((bindings, bytes)) = self.count(tensor.value()) {
            self.bindings = bindings;
            self.bytes = bytes;
            self.roots.push(Rc::downgrade(tensor.value()));
            #[cfg(test)]
            {
                self.admission_count += 1;
            }
            Ok(())
        } else {
            tensor.eval().map(|_| ())
        }
    }

    fn count(&mut self, root: &Rc<Value>) -> Option<(usize, usize)> {
        self.walk.clear();
        self.seen.clear();
        self.walk.push(Rc::clone(root));
        let mut bytes = 0usize;
        let mut valid = true;

        while let Some(value) = self.walk.pop() {
            if !value.fusion_pending() || !self.seen.insert(Rc::as_ptr(&value)) {
                continue;
            }

            bytes = bytes.saturating_add(
                value
                    .layout()
                    .numel()
                    .saturating_mul(value.layout().element_stride()),
            );

            let capacity = BINDINGS.saturating_sub(self.walk.len());
            if self.seen.len() > BINDINGS
                || bytes > BYTES
                || !value.defer_inputs(&mut self.walk, capacity)
            {
                valid = false;
                break;
            }
        }

        self.walk.clear();
        valid.then_some((self.seen.len(), bytes))
    }

    pub(crate) fn flush(&mut self) -> Result<(), TensorError> {
        #[cfg(test)]
        {
            self.flush_count += 1;
        }

        for root in self.roots.drain(..).rev() {
            if let Some(value) = root.upgrade() {
                Value::eval(&value)?;
            }
        }

        self.bindings = 0;
        self.bytes = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
