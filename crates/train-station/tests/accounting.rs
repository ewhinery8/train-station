#![cfg(feature = "io")]

//! Measured allocation counts and peak live bytes of JSON export and import.
//! The binary's only global allocator counts every request on every thread.
// The measurement rows are the evidence output; the global allocator shim has four arguments.
#![allow(clippy::too_many_arguments, clippy::print_stdout)]
mod binary_support;
use std::io::{self, Write};
use std::sync::atomic::Ordering;

use train_station::io::{JsonFormat, JsonOptions, LoadContext, TensorIo};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use binary_support::counting::{CALLS, CURRENT, Counting, PEAK};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

struct Discard(usize);
impl Write for Discard {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 += bytes.len();
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// (allocation calls, peak live bytes above the starting live bytes) of `work`.
fn measure<T>(work: impl FnOnce() -> T) -> (T, usize, usize) {
    let start = CURRENT.load(Ordering::Relaxed);
    PEAK.store(start, Ordering::Relaxed);
    let calls = CALLS.load(Ordering::Relaxed);

    let value = work();
    let peak = PEAK.load(Ordering::Relaxed).saturating_sub(start);

    (value, CALLS.load(Ordering::Relaxed) - calls, peak)
}

#[test]
fn streaming_peak_is_independent_of_tensor_size_and_string_peak_is_the_document() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let context = LoadContext::new(&runtime);

    let large =
        Tensor::from_iter((0..1 << 20).map(|index| index as f32 * 0.37), &[1 << 20]).unwrap();
    let strided = Tensor::from_iter((0..1 << 20).map(|index| index as f32 * 0.37), &[1024, 1024])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let small: Vec<Tensor> = (0..4096)
        .map(|seed| {
            Tensor::from_iter(
                (0..16).map(|index| (seed * 16 + index) as f32 * 0.37),
                &[16],
            )
            .unwrap()
        })
        .collect();

    let workloads: [(&str, &[Tensor]); 3] = [
        ("contiguous-1Mi", std::slice::from_ref(&large)),
        ("transposed-1024x1024", std::slice::from_ref(&strided)),
        ("many-small-4096x16", &small),
    ];

    println!(
        "accounting\tworkload\tformat\toperation\tdocument_bytes\tallocation_calls\tpeak_live_bytes"
    );
    for (name, tensors) in workloads {
        for format in [JsonFormat::Compact, JsonFormat::Pretty] {
            let options = JsonOptions::default().with_format(format);

            // Keep the documents so import is measured on exactly what export produced.
            let (documents, calls, peak) = measure(|| {
                tensors
                    .iter()
                    .map(|tensor| tensor.to_json_with(&options).unwrap())
                    .collect::<Vec<_>>()
            });

            let bytes: usize = documents.iter().map(String::len).sum();
            println!("accounting\t{name}\t{format:?}\tto_json\t{bytes}\t{calls}\t{peak}");
            let largest = documents.iter().map(String::len).max().unwrap();

            // Retained strings plus doubling growth of the largest one.
            assert!(
                peak >= bytes && peak <= 2 * bytes + 3 * largest + tensors.len() * 48,
                "{name} {format:?} {peak}"
            );

            let (written, calls, peak) = measure(|| {
                let mut sink = Discard(0);
                for tensor in tensors {
                    tensor.write_json(&mut sink, &options).unwrap();
                }
                sink.0
            });
            assert_eq!(written, bytes);
            println!("accounting\t{name}\t{format:?}\twrite_json\t{written}\t{calls}\t{peak}");
            assert!(
                peak <= 256 << 10,
                "streaming staging is bounded: {name} {peak}"
            );

            let (loaded, calls, peak) = measure(|| {
                documents
                    .iter()
                    .map(|text| Tensor::from_json(text, &context).unwrap())
                    .collect::<Vec<_>>()
            });

            let native: usize = loaded.iter().map(|tensor| tensor.numel() * 4).sum();
            println!(
                "accounting\t{name}\t{format:?}\tfrom_json\t{bytes}\t{calls}\t{peak}\tnative_bytes={native}"
            );

            assert!(
                peak <= native + (512 << 10) * 2 + loaded.len() * 4096,
                "{name} {peak}"
            );
        }
    }
}
