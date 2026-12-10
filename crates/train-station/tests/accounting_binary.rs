#![cfg(feature = "io")]

//! Measured allocation counts and peak live bytes of binary archive export and import.
//! The binary's only global allocator counts every request on every thread.
// The measurement rows are the evidence output; the global allocator shim has four arguments.
#![allow(clippy::too_many_arguments, clippy::print_stdout)]
mod binary_support;
use std::io::{self, Cursor, Write};
use std::sync::atomic::Ordering;

use train_station::io::{
    Archive, ArchiveOptions, ArchiveProfile, Limits, LoadContext, TensorIo, write_archive,
};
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

/// (value, allocation calls, peak live bytes above the starting live bytes) of `work`.
fn measure<T>(work: impl FnOnce() -> T) -> (T, usize, usize) {
    let start = CURRENT.load(Ordering::Relaxed);
    PEAK.store(start, Ordering::Relaxed);
    let calls = CALLS.load(Ordering::Relaxed);

    let value = work();
    let peak = PEAK.load(Ordering::Relaxed).saturating_sub(start);

    (value, CALLS.load(Ordering::Relaxed) - calls, peak)
}

#[test]
fn binary_staging_is_bounded_and_to_binary_owns_one_exact_vector() {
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
        "accounting\tworkload\tprofile\tdigests\toperation\tarchive_bytes\tallocation_calls\tpeak_live_bytes"
    );
    for (name, tensors) in workloads {
        for (profile, digests) in [
            (ArchiveProfile::TrainStationV1, false),
            (ArchiveProfile::Portable, false),
            (ArchiveProfile::TrainStationV1, true),
        ] {
            let options = ArchiveOptions::default()
                .with_profile(profile)
                .with_digests(digests);
            let label = format!("{name}\t{profile:?}\t{digests}");

            let (archives, calls, peak) = measure(|| {
                tensors
                    .iter()
                    .map(|tensor| tensor.to_binary(&options).unwrap())
                    .collect::<Vec<_>>()
            });

            let bytes: usize = archives.iter().map(Vec::len).sum();
            println!("accounting\t{label}\tto_binary\t{bytes}\t{calls}\t{peak}");

            // The retained vectors are exactly sized; no doubling growth.
            assert!(
                peak >= bytes && peak <= bytes + 64 * tensors.len() + (192 << 10),
                "{label} {peak}"
            );

            let (written, calls, peak) = measure(|| {
                let mut sink = Discard(0);
                for tensor in tensors {
                    tensor.write_binary(&mut sink, &options).unwrap();
                }
                sink.0
            });
            assert_eq!(written, bytes);
            println!("accounting\t{label}\twrite_binary\t{written}\t{calls}\t{peak}");
            assert!(
                peak <= 256 << 10,
                "streaming staging is bounded: {label} {peak}"
            );

            let (loaded, calls, peak) = measure(|| {
                archives
                    .iter()
                    .map(|bytes| Tensor::from_binary(bytes, &context).unwrap())
                    .collect::<Vec<_>>()
            });

            let native: usize = loaded.iter().map(|tensor| tensor.numel() * 4).sum();
            println!(
                "accounting\t{label}\tfrom_binary\t{bytes}\t{calls}\t{peak}\tnative_bytes={native}"
            );

            assert!(
                peak <= native + (512 << 10) * 2 + loaded.len() * 4096,
                "{label} {peak}"
            );
        }
    }

    // One archive of many entries, and selected loading from it.
    let entries: Vec<(String, &Tensor)> = small
        .iter()
        .enumerate()
        .map(|(index, tensor)| (format!("t{index:05}"), tensor))
        .collect();
    let borrowed: Vec<(&str, &Tensor)> = entries
        .iter()
        .map(|(name, tensor)| (name.as_str(), *tensor))
        .collect();

    let (bytes, calls, peak) = measure(|| {
        let mut out = Vec::new();
        write_archive(&mut out, &borrowed, &ArchiveOptions::default()).unwrap();
        out
    });
    println!(
        "accounting\tone-archive-4096x16\tTrainStationV1\tfalse\twrite_archive\t{}\t{calls}\t{peak}",
        bytes.len()
    );

    let (mut archive, calls, peak) =
        measure(|| Archive::open(Cursor::new(&bytes[..]), Limits::default()).unwrap());
    println!(
        "accounting\tone-archive-4096x16\tTrainStationV1\tfalse\topen\t{}\t{calls}\t{peak}",
        bytes.len()
    );

    let (_, calls, peak) = measure(|| archive.load(&["t00007"], &context).unwrap());
    println!(
        "accounting\tone-archive-4096x16\tTrainStationV1\tfalse\tload-one\t{}\t{calls}\t{peak}",
        bytes.len()
    );

    let sixteen: Vec<Tensor> = (0..16)
        .map(|seed| {
            Tensor::from_iter(
                (0..65_536).map(|index| (seed * 65_536 + index) as f32),
                &[65_536],
            )
            .unwrap()
        })
        .collect();

    let names: Vec<String> = (0..16).map(|index| format!("w{index:02}")).collect();
    let borrowed: Vec<(&str, &Tensor)> = names.iter().map(String::as_str).zip(&sixteen).collect();

    let mut out = Vec::new();
    write_archive(
        &mut out,
        &borrowed,
        &ArchiveOptions::default().with_digests(true),
    )
    .unwrap();
    let mut archive = Archive::open(Cursor::new(&out[..]), Limits::default()).unwrap();

    let (_, calls_one, peak_one) = measure(|| archive.load(&["w07"], &context).unwrap());
    let (_, calls_all, peak_all) = measure(|| archive.load_all(&context).unwrap());

    println!(
        "accounting\t16x65536 f32 digests\tload-one\t{calls_one}\t{peak_one}\tload-all\t{calls_all}\t{peak_all}"
    );
    assert!(peak_one <= 262_144 + (512 << 10) * 2 + 4096, "{peak_one}");
}
