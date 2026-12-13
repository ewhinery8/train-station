//! External-style generator example: only the public train_station API is used.
//!
//! The generator recognizes `(x + y) * z` and returns an owning executable around
//! independent native code that reads any broadcast, signed or offset F32 layouts.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use train_station::kernel::{KernelInput, KernelOutput};
use train_station::plan::{
    Applicability, Generation, GenerationRequest, Generator, GeneratorIdentity, GeneratorSpec,
    NativeEntry,
};
use train_station::runtime::{Provider, ProviderIdentity};
use train_station::{ErrorKind, RuntimeBuilder, TensorError};

/// Observation points shared with the test that registers the generator.
#[derive(Clone, Debug, Default)]
pub struct GeneratorProbe {
    /// `generate` calls: construction cost, never paid at application time.
    pub generated: Arc<AtomicUsize>,
    /// Entry invocations.
    pub runs: Arc<AtomicUsize>,
    /// Set when the last entry (and so its code) was dropped.
    pub dropped: Arc<AtomicBool>,
    /// When set, the entry fails instead of computing.
    pub fail: Arc<AtomicBool>,
}

/// Registers [`AddMulGenerator`] at a fixed priority.
#[derive(Clone, Debug, Default)]
pub struct GeneratorProvider(pub GeneratorProbe);

impl Provider for GeneratorProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        builder.register_generator(
            GeneratorSpec {
                identity: GeneratorIdentity {
                    name: "example_add_mul_native",
                    version: "1",
                },
                provider: ProviderIdentity::of::<Self>("1"),
                priority: 100,
            },
            AddMulGenerator(self.0.clone()),
        )
    }
}

#[derive(Debug)]
pub struct AddMulGenerator(GeneratorProbe);

impl Generator for AddMulGenerator {
    fn generate(&self, request: &GenerationRequest<'_>) -> Result<Generation, TensorError> {
        self.0.generated.fetch_add(1, Ordering::SeqCst);
        let region = request.region();
        let nodes = region.nodes();
        let recognized = nodes.len() == 2
            && region.inputs().len() == 3
            && region.outputs().len() == 1
            && nodes[0].identity().name == "add"
            && nodes[1].identity().name == "mul"
            && nodes[0].inputs().iter().map(|slot| slot.index()).eq([0, 1])
            && nodes[1].inputs().iter().map(|slot| slot.index()).eq([3, 2]);

        if !recognized {
            return Ok(Generation::Declined("not (x + y) * z"));
        }

        Ok(Generation::Built(request.native(
            AddMulEntry(self.0.clone()),
            Applicability { packed_only: false },
        )?))
    }
}

/// `(a + b) * c` with strict IEEE operations over arbitrary F32 layouts.
#[derive(Debug)]
pub struct AddMulEntry(GeneratorProbe);

impl Drop for AddMulEntry {
    fn drop(&mut self) {
        self.0.dropped.store(true, Ordering::SeqCst);
    }
}

// SAFETY: reads only scalars reachable through the borrowed input layouts, writes every
// element of the fresh contiguous output with strict IEEE add then multiply, retains no
// pointer, runs inline on its single worker and owns no code mapping.
unsafe impl NativeEntry for AddMulEntry {
    fn run(
        &self,
        inputs: &[KernelInput<'_>],
        outputs: &mut [KernelOutput<'_>],
    ) -> Result<(), TensorError> {
        self.0.runs.fetch_add(1, Ordering::SeqCst);

        if self.0.fail.load(Ordering::SeqCst) {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "example entry failure",
            ));
        }

        let output = &mut outputs[0];
        let layout = output.spec().layout;
        let shape = layout.shape();
        let base = output.as_mut_ptr();
        let mut coordinates = vec![0usize; shape.len()];

        for index in 0..layout.numel() {
            let read = |input: &KernelInput<'_>| {
                let layout = input.spec().layout;
                let lead = shape.len() - layout.rank();
                let mut offset = layout.byte_offset() as isize;
                for (axis, &coordinate) in coordinates.iter().enumerate().skip(lead) {
                    if layout.shape()[axis - lead] != 1 {
                        offset += coordinate as isize * layout.byte_strides()[axis - lead];
                    }
                }
                // SAFETY: the signed map reaches an initialized scalar of this input.
                unsafe { input.as_ptr().offset(offset).cast::<f32>().read_unaligned() }
            };
            let value = (read(&inputs[0]) + read(&inputs[1])) * read(&inputs[2]);

            // SAFETY: the fresh contiguous output holds `numel` floats from its offset.
            unsafe {
                base.add(layout.byte_offset() + index * 4)
                    .cast::<f32>()
                    .write_unaligned(value);
            }

            for axis in (0..shape.len()).rev() {
                coordinates[axis] += 1;
                if coordinates[axis] < shape[axis] {
                    break;
                }
                coordinates[axis] = 0;
            }
        }

        Ok(())
    }

    fn code_bytes(&self) -> usize {
        0
    }
}
