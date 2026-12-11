//! Explicit device placement; inference never selects a different device.
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::runtime::DeviceInstance;
use crate::tensor::Tensor;

impl Tensor {
    /// Copies this tensor to `device`, which must be registered in this tensor's runtime.
    ///
    /// Copying to the tensor's current device returns an equivalent handle. A pending copy
    /// keeps its inputs alive until it is observed or its last handle is dropped.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Device`] if `device` is not registered in this tensor's runtime or has no
    /// copy backend; allocation and execution failures when the copy is scheduled.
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
