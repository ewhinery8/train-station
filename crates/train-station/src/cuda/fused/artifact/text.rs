//! The artifact's file pair: a line-oriented manifest and the concatenated PTX of its
//! modules, with an FNV-1a 128-bit integrity checksum.
//!
//! ```text
//! train-station-fused-artifact 1
//! generator <version>
//! target <sm_NN> <major>.<minor>
//! numerics strict
//! dtype f32
//! count runtime | count exact <n>
//! node <add|mul> <in0..in3|prev> <in0..in3|prev>      (one line per node, chain order)
//! module block=<b> widths=<w,w,..> bytes=<n>          (one line per module, in PTX order)
//! checksum <32 lowercase hex digits>
//! ```
//!
//! The checksum covers every manifest byte before the `checksum` line, then every PTX byte.
//! FNV-1a is a fast non-cryptographic hash: it detects truncation and edits, and does not
//! resist a deliberate forgery. Parsing validates structure, lengths, checksum, the current
//! emitter identity and every module's complete text against the deterministic emission of
//! its declared [`FusedSpec`]. Whether the artifact serves a request is [`Artifact::check`].
use std::fmt::Write;

use crate::cuda::fused::artifact::{
    Artifact, ArtifactModule, DTYPE, GENERATOR_VERSION, Mismatch, NUMERICS,
};
use crate::cuda::fused::ptx::{self, Count, FusedNode, FusedOp, FusedSpec, Operand};
use crate::{ErrorKind, TensorError};

const FORMAT: &str = "train-station-fused-artifact 1";
const CHECKSUM: &str = "checksum ";
const OFFSET_BASIS: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;

fn bad(message: impl Into<String>) -> TensorError {
    TensorError::new(ErrorKind::Catalog, message)
}

/// FNV-1a over the concatenation of `parts`; 128-bit, non-cryptographic.
pub(super) fn fnv1a_128(parts: &[&[u8]]) -> u128 {
    parts
        .iter()
        .flat_map(|part| part.iter())
        .fold(OFFSET_BASIS, |hash, byte| {
            (hash ^ u128::from(*byte)).wrapping_mul(PRIME)
        })
}

fn operand_name(operand: Operand) -> String {
    match operand {
        Operand::Input(input) => format!("in{input}"),
        Operand::Previous => "prev".to_owned(),
    }
}

fn parse_operand(token: &str) -> Result<Operand, TensorError> {
    if token == "prev" {
        return Ok(Operand::Previous);
    }
    token
        .strip_prefix("in")
        .and_then(|digits| digits.parse::<u8>().ok())
        .map(Operand::Input)
        .ok_or_else(|| bad("artifact manifest node operand is malformed"))
}

fn parse_node(line: &str) -> Result<FusedNode, TensorError> {
    let mut tokens = line.split(' ');
    let op = match tokens.next() {
        Some("add") => FusedOp::Add,
        Some("mul") => FusedOp::Mul,
        _ => return Err(bad("artifact manifest node operation is outside add/mul")),
    };
    let (Some(left), Some(right), None) = (tokens.next(), tokens.next(), tokens.next()) else {
        return Err(bad("artifact manifest node is malformed"));
    };

    Ok(FusedNode {
        op,
        left: parse_operand(left)?,
        right: parse_operand(right)?,
    })
}

/// One `module` manifest line: the block, its widths and the byte length of its PTX.
#[derive(Debug)]
struct ModuleLine {
    block: u32,
    widths: Box<[u32]>,
    bytes: usize,
}

/// Splits `key=value` fields of a module line in the fixed order block, widths, bytes.
fn parse_module(line: &str) -> Result<ModuleLine, TensorError> {
    let malformed = || bad("artifact manifest module line is malformed");
    let mut tokens = line.split(' ');

    let block = tokens
        .next()
        .and_then(|token| token.strip_prefix("block="))
        .and_then(|value| value.parse::<u32>().ok())
        .ok_or_else(malformed)?;

    let widths = tokens
        .next()
        .and_then(|token| token.strip_prefix("widths="))
        .ok_or_else(malformed)?
        .split(',')
        .map(|width| width.parse::<u32>().ok())
        .collect::<Option<Vec<u32>>>()
        .ok_or_else(malformed)?;

    let bytes = tokens
        .next()
        .and_then(|token| token.strip_prefix("bytes="))
        .and_then(|value| value.parse::<usize>().ok())
        .ok_or_else(malformed)?;

    if tokens.next().is_some() {
        return Err(malformed());
    }

    if widths.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(bad("artifact module widths must ascend without repeats"));
    }

    Ok(ModuleLine {
        block,
        widths: widths.into_boxed_slice(),
        bytes,
    })
}

/// The value of the next line when it starts with `key `, else the named failure.
fn field<'a>(
    lines: &mut std::iter::Peekable<std::str::Lines<'a>>,
    key: &'static str,
) -> Result<&'a str, TensorError> {
    lines
        .next()
        .and_then(|line| line.strip_prefix(key))
        .and_then(|rest| rest.strip_prefix(' '))
        .filter(|value| !value.is_empty())
        .ok_or_else(|| bad(format!("artifact manifest is missing its `{key}` line")))
}

/// The header and node lines of a manifest body; the module lines are returned beside it.
#[derive(Debug)]
struct ManifestHeader {
    generator: String,
    target: String,
    isa: (u32, u32),
    numerics: String,
    dtype: String,
    count: Count,
    nodes: Vec<FusedNode>,
}

/// Splits the manifest at its checksum line into the covered body and the stored sum.
fn split_checksum(manifest: &str) -> Result<(&str, u128), TensorError> {
    let start = manifest
        .rfind(&format!("\n{CHECKSUM}"))
        .map(|at| at + 1)
        .ok_or_else(|| bad("artifact manifest is truncated: no checksum line"))?;

    let (body, tail) = manifest.split_at(start);
    let stored = tail
        .strip_prefix(CHECKSUM)
        .and_then(|rest| rest.strip_suffix('\n'))
        .filter(|digits| digits.len() == 32)
        .and_then(|digits| u128::from_str_radix(digits, 16).ok())
        .ok_or_else(|| bad("artifact manifest checksum line is malformed or truncated"))?;

    Ok((body, stored))
}

/// The target name and `major.minor` ISA of a `target` line value.
fn parse_target(line: &str) -> Result<(String, (u32, u32)), TensorError> {
    line.split_once(' ')
        .and_then(|(target, isa)| {
            let (major, minor) = isa.split_once('.')?;
            Some((
                target.to_owned(),
                (major.parse().ok()?, minor.parse().ok()?),
            ))
        })
        .ok_or_else(|| bad("artifact manifest target is malformed"))
}

/// The count mode of a `count` line value.
fn parse_count(value: &str) -> Result<Count, TensorError> {
    match value {
        "runtime" => Ok(Count::Runtime),
        exact => exact
            .strip_prefix("exact ")
            .and_then(|digits| digits.parse::<u64>().ok())
            .map(Count::Exact)
            .ok_or_else(|| bad("artifact manifest count is malformed")),
    }
}

/// Reads the header, node and module lines of `body`, rejecting a missing, unknown or
/// misplaced line and a manifest without a module.
fn parse_manifest(body: &str) -> Result<(ManifestHeader, Vec<ModuleLine>), TensorError> {
    let mut lines = body.lines().peekable();

    if lines.next() != Some(FORMAT) {
        return Err(bad("artifact manifest format is unsupported"));
    }

    let generator = field(&mut lines, "generator")?.to_owned();
    let (target, isa) = parse_target(field(&mut lines, "target")?)?;
    let numerics = field(&mut lines, "numerics")?.to_owned();
    let dtype = field(&mut lines, "dtype")?.to_owned();
    let count = parse_count(field(&mut lines, "count")?)?;

    let mut nodes = Vec::new();
    while lines.peek().is_some_and(|line| line.starts_with("node ")) {
        nodes.push(parse_node(field(&mut lines, "node")?)?);
    }

    let mut entries = Vec::new();
    while lines.peek().is_some_and(|line| line.starts_with("module ")) {
        entries.push(parse_module(field(&mut lines, "module")?)?);
    }

    if lines.next().is_some() {
        return Err(bad("artifact manifest has an unrecognized line"));
    }
    if entries.is_empty() {
        return Err(bad("artifact manifest lists no module"));
    }

    let header = ManifestHeader {
        generator,
        target,
        isa,
        numerics,
        dtype,
        count,
        nodes,
    };

    Ok((header, entries))
}

/// Rejects module sizes that overflow or that do not add up to the PTX file's length.
fn check_ptx_length(entries: &[ModuleLine], ptx: &[u8]) -> Result<(), TensorError> {
    let total = entries
        .iter()
        .try_fold(0usize, |sum, entry| sum.checked_add(entry.bytes))
        .ok_or_else(|| bad("artifact manifest module sizes overflow"))?;

    if total != ptx.len() {
        return Err(bad(format!(
            "artifact PTX is {} bytes but its manifest lists {total}",
            ptx.len()
        )));
    }

    Ok(())
}

/// Rejects a manifest body and PTX whose checksum differs from the stored one.
fn check_checksum(body: &str, stored: u128, ptx: &[u8]) -> Result<(), TensorError> {
    if fnv1a_128(&[body.as_bytes(), ptx]) != stored {
        return Err(bad(
            "artifact checksum mismatch: the manifest or PTX changed after it was built",
        ));
    }
    Ok(())
}

/// Cuts `ptx` into modules and proves each full body is the approved emission.
fn read_modules(
    header: &ManifestHeader,
    entries: Vec<ModuleLine>,
    ptx: &[u8],
) -> Result<Vec<ArtifactModule>, TensorError> {
    let target = &header.target;
    let module_header = format!(
        ".version {}.{}\n.target {target}\n.address_size 64\n",
        header.isa.0, header.isa.1
    );

    let mut offset = 0;
    let mut modules = Vec::with_capacity(entries.len());
    for ModuleLine {
        block,
        widths,
        bytes,
    } in entries
    {
        if modules
            .iter()
            .any(|module: &ArtifactModule| module.block == block)
        {
            return Err(bad("artifact lists a block twice"));
        }

        let source = std::str::from_utf8(&ptx[offset..offset + bytes])
            .map_err(|_| bad("artifact module is not UTF-8 PTX text"))?;
        offset += bytes;

        if source.contains('\0') {
            return Err(bad("artifact module contains a nul byte"));
        }
        if !source.starts_with(&module_header) {
            return Err(bad("artifact module header disagrees with its manifest"));
        }

        let spec = FusedSpec::try_new(&header.nodes, (block, &widths), header.count)?;
        let approved = ptx::emit(&spec);
        if source != approved {
            return Err(bad(
                "artifact module body differs from the approved emission",
            ));
        }

        modules.push(ArtifactModule {
            block,
            widths,
            ptx: approved,
        });
    }

    Ok(modules)
}

impl Artifact {
    /// The manifest text, ending with its checksum line. Deterministic in the artifact.
    pub fn manifest(&self) -> String {
        let mut text = self.body();
        let ptx = self.ptx_bytes();
        let sum = fnv1a_128(&[text.as_bytes(), &ptx]);
        let _ = writeln!(text, "{CHECKSUM}{sum:032x}");
        text
    }

    /// Every module's text in manifest order, concatenated.
    pub fn ptx_bytes(&self) -> Vec<u8> {
        self.modules
            .iter()
            .flat_map(|module| module.ptx.bytes())
            .collect()
    }

    /// The integrity checksum the manifest carries (FNV-1a 128, non-cryptographic).
    pub fn checksum(&self) -> u128 {
        fnv1a_128(&[self.body().as_bytes(), &self.ptx_bytes()])
    }

    /// Manifest lines up to, not including, the checksum line.
    fn body(&self) -> String {
        let mut text = format!(
            "{FORMAT}\ngenerator {}\ntarget {} {}.{}\nnumerics {}\ndtype {}\ncount ",
            self.generator, self.target, self.isa.0, self.isa.1, self.numerics, self.dtype
        );

        match self.count {
            Count::Runtime => text.push_str("runtime\n"),
            Count::Exact(count) => {
                let _ = writeln!(text, "exact {count}");
            }
        }

        for node in &self.nodes {
            let op = match node.op {
                FusedOp::Add => "add",
                FusedOp::Mul => "mul",
            };

            let _ = writeln!(
                text,
                "node {op} {} {}",
                operand_name(node.left),
                operand_name(node.right)
            );
        }

        for module in &self.modules {
            let widths: Vec<String> = module.widths.iter().map(u32::to_string).collect();
            let _ = writeln!(
                text,
                "module block={} widths={} bytes={}",
                module.block,
                widths.join(","),
                module.ptx.len()
            );
        }

        text
    }

    /// Reads an artifact and proves every module is byte-for-byte the current emitter's
    /// output for its declared chain, count and geometry under strict F32 numerics.
    ///
    /// Verification emits one temporary module at a time in pure Rust, without a driver
    /// or toolkit. It runs once at import, independently of the provider's runtime-emission
    /// policy; installation and application use the verified stored text.
    ///
    /// # Errors
    /// [`ErrorKind::Catalog`] with the specific failure: a truncated or malformed manifest,
    /// a PTX file whose length differs from the manifest's, a checksum mismatch (any changed
    /// manifest or PTX byte), a module that is not UTF-8 text without nul bytes or whose
    /// header disagrees with the manifest's ISA and target, or a chain, block or width set
    /// the emitter cannot produce. An unsupported generator, target, numerics or dtype,
    /// or any module body differing from the approved emission, is also rejected.
    pub fn parse(manifest: &str, ptx: &[u8]) -> Result<Self, TensorError> {
        let (body, stored) = split_checksum(manifest)?;
        let (header, entries) = parse_manifest(body)?;
        check_ptx_length(&entries, ptx)?;
        check_checksum(body, stored, ptx)?;

        if header.generator != GENERATOR_VERSION {
            return Err(bad(Mismatch::Generator.reason()));
        }
        if header.target != ptx::PTX_TARGET || header.isa != ptx::PTX_ISA {
            return Err(bad(Mismatch::Target.reason()));
        }
        if header.numerics != NUMERICS {
            return Err(bad(Mismatch::Numerics.reason()));
        }
        if header.dtype != DTYPE {
            return Err(bad(Mismatch::Dtype.reason()));
        }

        let modules = read_modules(&header, entries, ptx)?;
        Ok(Self {
            generator: header.generator,
            target: header.target,
            isa: header.isa,
            numerics: header.numerics,
            dtype: header.dtype,
            nodes: header.nodes.into_boxed_slice(),
            count: header.count,
            modules: modules.into_boxed_slice(),
        })
    }
}
