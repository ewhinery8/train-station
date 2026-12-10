//! You computed some Tensors and want to keep them in a file, hand them to another program, or
//! read a file you do not fully trust. This program writes a Tensor as JSON and as binary (text,
//! bytes, files), shows what a file keeps (dtype, shape, exact bits) and drops (gradient
//! history, `requires_grad`), stores named Tensors in one archive and loads only some, shows an
//! oversized and a damaged file refused, and shows the binary is safetensors.
//! Guide: `docs/tutorials/basics/save_and_load_tensors.md`.
use std::fs;
use std::path::Path;

use train_station::io::{
    Archive, ArchiveOptions, ArchiveProfile, IoError, JsonOptions, Limits, LimitsSpec, LoadContext,
    TensorIo, save_archive,
};
use train_station::{Runtime, Tensor, default_runtime};
use train_station_examples::data::bits;
use train_station_examples::{Arguments, ExampleError, Report, ensure, say};

fn step_1_json(
    report: &mut Report,
    directory: &Path,
    context: &LoadContext<'_>,
) -> Result<(), ExampleError> {
    say!(report, "step 1: one Tensor as JSON text and as a JSON file");

    let weights = Tensor::from_slice(&[0.5f32, -1.25, 2.0, 4.0])?.reshape(&[2, 2])?;
    let text = weights.to_json()?;
    say!(report, "to_json: {text}");

    weights.save_json(directory.join("weights.json"), &JsonOptions::default())?;
    let from_text = Tensor::from_json(&text, context)?;
    let from_file = Tensor::load_json(directory.join("weights.json"), context)?;
    let same = bits(&from_text)? == bits(&weights)? && bits(&from_file)? == bits(&weights)?;
    say!(
        report,
        "from text and from weights.json are identical: {same}"
    );
    ensure(same, "a JSON reload reproduces the saved bits")
}

fn step_2_binary(
    report: &mut Report,
    directory: &Path,
    context: &LoadContext<'_>,
) -> Result<(), ExampleError> {
    say!(report, "step 2: a Tensor as bytes and as a binary file");

    let image = Tensor::from_iter((0..1024).map(|value| value as f32 * 0.001), &[32, 32])?;
    let options = ArchiveOptions::default();
    let bytes = image.to_binary(&options)?;
    image.save_binary(directory.join("image.bin"), &options)?;

    let from_bytes = Tensor::from_binary(&bytes, context)?;
    let from_file = Tensor::load_binary(directory.join("image.bin"), context)?;
    let same = bits(&from_bytes)? == bits(&image)? && bits(&from_file)? == bits(&image)?;
    say!(
        report,
        "1024 F32 values: {} bytes as JSON, {} bytes as binary; both reloads identical: {same}",
        image.to_json()?.len(),
        bytes.len()
    );
    ensure(same, "a binary reload reproduces the saved bits")
}

fn step_3_what_is_kept(report: &mut Report, context: &LoadContext<'_>) -> Result<(), ExampleError> {
    say!(report, "step 3: dtype, shape and exact bits are kept");

    let odd = [f32::NAN, f32::INFINITY, -0.0, 1e-45];
    let floats = Tensor::from_slice(&odd)?;
    let wide = Tensor::from_slice(&[i64::MAX, -(1 << 53) - 1, 0])?;

    let float_text = floats.to_json()?;
    say!(
        report,
        "F32 with NaN, infinity, -0.0, a subnormal: {float_text}"
    );
    let wide_text = wide.to_json()?;
    say!(report, "I64 beyond 2^53 are decimal strings: {wide_text}");

    let options = ArchiveOptions::default();
    let floats_back = Tensor::from_binary(&floats.to_binary(&options)?, context)?;
    let wide_back = Tensor::from_json(&wide_text, context)?;
    let exact = bits(&floats_back)? == bits(&floats)?
        && bits(&Tensor::from_json(&float_text, context)?)? == bits(&floats)?
        && wide_back.to_vec::<i64>()? == wide.to_vec::<i64>()?;
    say!(
        report,
        "reloaded: {} {:?} and {} {:?}; every bit equal: {exact}",
        floats_back.dtype().name(),
        floats_back.shape(),
        wide_back.dtype().name(),
        wide_back.shape()
    );
    ensure(exact, "non-finite floats and wide integers survive exactly")
}

fn step_4_what_is_dropped(
    report: &mut Report,
    context: &LoadContext<'_>,
) -> Result<(), ExampleError> {
    say!(report, "step 4: history and requires_grad are not saved");

    let weight = Tensor::from_slice(&[1.0f32, 2.0, 3.0])?.requires_grad(true)?;
    let scaled = weight.mul_scalar(2.0f32)?; // has gradient history back to `weight`
    say!(
        report,
        "before saving: tracks_grad {}, is_leaf {}",
        scaled.tracks_grad(),
        scaled.is_leaf()
    );

    let loaded = Tensor::from_json(&scaled.to_json()?, context)?;
    say!(
        report,
        "after loading: tracks_grad {}; the values are kept: {:?}",
        loaded.tracks_grad(),
        loaded.to_vec::<f32>()?
    );

    let leaf = loaded.requires_grad(true)?;
    leaf.square()?.sum()?.backward()?;
    let gradient = leaf.grad().map(|gradient| gradient.to_vec::<f32>());
    say!(
        report,
        "requires_grad(true) makes it a new leaf: tracks_grad {}, gradient of sum(x^2) = {:?}",
        leaf.tracks_grad(),
        gradient.transpose()?
    );
    ensure(leaf.tracks_grad(), "the reloaded Tensor can be trained")
}

fn step_5_archive(
    report: &mut Report,
    directory: &Path,
    context: &LoadContext<'_>,
) -> Result<(), ExampleError> {
    say!(report, "step 5: several named Tensors in one archive file");

    let weights = Tensor::from_iter((0..6).map(|value| value as f32), &[3, 2])?;
    let bias = Tensor::from_slice(&[0.1f32, -0.2])?;
    let step = Tensor::from_slice(&[1200i64])?;
    let path = directory.join("model.tsb");
    let entries = [("weights", &weights), ("bias", &bias), ("step", &step)];
    save_archive(&path, &entries, &ArchiveOptions::default())?;

    // Opening reads only the header: names, dtypes and shapes, no payload.
    let mut archive = Archive::open_file(&path, Limits::default())?;
    for entry in archive.entries() {
        say!(
            report,
            "entry {:<8} {} {:?}",
            entry.name(),
            entry.dtype_name(),
            entry.shape()
        );
    }

    let selected = archive.load(&["bias"], context)?;
    say!(
        report,
        "load(&[\"bias\"]) read one entry: {} = {:?}",
        selected[0].0,
        selected[0].1.to_vec::<f32>()?
    );

    let everything = archive.load_all(context)?;
    let names: Vec<&str> = everything.iter().map(|(name, _)| name.as_str()).collect();
    say!(report, "load_all returned {names:?}");
    ensure(names.len() == 3, "load_all returns every entry")
}

/// The error of a load that must fail.
fn refused<T>(result: Result<T, IoError>) -> Result<IoError, ExampleError> {
    result
        .err()
        .ok_or_else(|| ExampleError::Check("the load must be refused".into()))
}

fn step_6_refused_loads(report: &mut Report, runtime: &Runtime) -> Result<(), ExampleError> {
    say!(report, "step 6: oversized and damaged files are refused");

    // 64 x 64 F32 is 16384 bytes. This policy admits 4096 bytes per Tensor.
    let zeros = Tensor::zeros(&[64, 64])?;
    let limits = Limits::try_new(LimitsSpec {
        tensor_bytes: 4096,
        ..LimitsSpec::default()
    })?;
    let strict = LoadContext::new(runtime).with_limits(limits);
    let bytes = zeros.to_binary(&ArchiveOptions::default())?;
    let error = refused(Tensor::from_binary(&bytes, &strict))?;
    say!(report, "limit of 4096 bytes: {:?}: {error}", error.kind());

    // With digests, a changed payload byte is detected while the entry is read.
    let mut bytes = zeros.to_binary(&ArchiveOptions::default().with_digests(true))?;
    if let Some(last) = bytes.last_mut() {
        *last ^= 1;
    }
    let error = refused(Tensor::from_binary(&bytes, &LoadContext::new(runtime)))?;
    say!(report, "one changed byte: {:?}: {error}", error.kind());
    Ok(())
}

fn step_7_safetensors(report: &mut Report) -> Result<(), ExampleError> {
    say!(report, "step 7: the binary format is safetensors");

    // The portable profile writes plain safetensors: an 8-byte little-endian header length, a
    // JSON header, then the raw little-endian values. Python's safetensors reads it as is.
    let tensor = Tensor::from_slice(&[1.0f32, 2.0])?;
    let portable = ArchiveOptions::default().with_profile(ArchiveProfile::Portable);
    let bytes = tensor.to_binary(&portable)?;
    let header = String::from_utf8_lossy(&bytes[8..8 + usize::from(bytes[0])]);
    say!(
        report,
        "{} bytes; header: {}",
        bytes.len(),
        header.trim_end()
    );
    Ok(())
}

fn main() -> Result<(), ExampleError> {
    let arguments = Arguments::from_environment(env!("CARGO_BIN_NAME"))?;
    fs::create_dir_all(&arguments.output)?;
    let mut report = Report::new();
    let directory = arguments.output.as_path();

    let runtime = default_runtime()?;
    let context = LoadContext::new(&runtime);

    step_1_json(&mut report, directory, &context)?;
    step_2_binary(&mut report, directory, &context)?;
    step_3_what_is_kept(&mut report, &context)?;
    step_4_what_is_dropped(&mut report, &context)?;
    step_5_archive(&mut report, directory, &context)?;
    step_6_refused_loads(&mut report, &runtime)?;
    step_7_safetensors(&mut report)?;

    say!(
        report,
        "artifacts: summary.txt weights.json image.bin model.tsb"
    );
    report.finish(directory)
}
