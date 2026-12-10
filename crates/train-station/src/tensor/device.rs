//! Explicit device placement; inference never selects a different device.
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::runtime::DeviceInstance;
use crate::tensor::Tensor;

impl Tensor {
    /// Copies to an exactly registered context; the same instance is identity.
    /// Pending copies retain every access until observation or last-handle drop.
    pub fn to_device(&self, device: &DeviceInstance) -> Result<Self, TensorError> {
        // The source's catalog-qualified id already proves this exact instance.
        if self.device().id() == device.id() {
            return self.clone().finish_immediate();
        }

        if self.value().runtime().catalog().device(device.id()) != Some(device) {
            return Err(TensorError::new(
                ErrorKind::Device,
                "destination device is not registered in this runtime",
            ));
        }

        let mut output = Self::from_value(Value::copy_device(self.value(), *device)?);
        if crate::gradtrack::is_highball() && self.track().is_some() {
            crate::gradtrack::record_view(
                self,
                &mut output,
                crate::gradtrack::ViewSave {
                    op: crate::gradtrack::ViewOp::ToDevice(self.device().id()),
                    parent: self.layout().clone(),
                    perm: Box::new([]),
                },
            );
        }

        output.finish_immediate()
    }
}
