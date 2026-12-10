//! Untimed G-sha256 completed-work proof; SHA-256 has no Tensor/Torch recipe.

use std::fmt::Write;
use std::path::Path;

use train_station::io::Sha256;

use crate::ValidationError;

const SELECTOR: &str = "promotion-sha256-sha-ni";
const RECEIPT: &str = "sha256-protocol.tsv";
const CHUNKS: [usize; 6] = [0, 1, 63, 64, 65, 4096];

pub(super) fn protocol(output: &Path, replay: bool) -> Result<(), ValidationError> {
    let lengths: Vec<_> = (0..=129).chain([257, 4096, 1_048_576]).collect();
    let expected = receipt(&lengths)?;
    let path = output.join(RECEIPT);

    if replay {
        let recorded = std::fs::read(&path).map_err(|error| {
            ValidationError::codec(format!("reading {}: {error}", path.display()))
        })?;
        return match_receipt(&expected, &recorded);
    }

    std::fs::create_dir_all(output).map_err(|error| {
        ValidationError::codec(format!("creating {}: {error}", output.display()))
    })?;
    std::fs::write(&path, expected)
        .map_err(|error| ValidationError::codec(format!("writing {}: {error}", path.display())))
}

fn receipt(lengths: &[usize]) -> Result<Vec<u8>, ValidationError> {
    let mut rows = String::from(
        "selector\tlength\toffset\tchunk\tupdate_calls\tworkers\tportable_completed\tsha_ni_completed\tinput_bytes_per_completed_call\tdigest_bytes_per_completed_call\tportable_digest\tsha_ni_digest\tsha_ni_disposition\tnative_libtorch\tpython_pytorch\n",
    );

    for &length in lengths {
        for offset in 0..=1 {
            let mut backing = vec![0xcd; length + offset];

            for (index, byte) in backing[offset..].iter_mut().enumerate() {
                *byte = (index % 251) as u8;
            }

            let bytes = &backing[offset..];
            let expected = digest(Sha256::new_portable(), bytes, 0);

            for chunk in CHUNKS {
                let portable = digest(Sha256::new_portable(), bytes, chunk);
                require_digest(expected, portable)?;

                let (completed, candidate, disposition) = match Sha256::try_new_sha_ni() {
                    Some(hasher) => {
                        let candidate = digest(hasher, bytes, chunk);
                        require_digest(expected, candidate)?;
                        (1, hex(candidate), "executed-sha-ni")
                    }
                    None => (
                        0,
                        "absent".to_string(),
                        "hardware-deferred:requires-x86_64-sha-sse4.1",
                    ),
                };

                let (mode, calls) = if chunk == 0 {
                    ("one-shot".to_string(), 1)
                } else {
                    (chunk.to_string(), length.div_ceil(chunk))
                };

                writeln!(
                    rows,
                    "{SELECTOR}\t{length}\t{offset}\t{mode}\t{calls}\t1\t1\t{completed}\t{length}\t32\t{}\t{candidate}\t{disposition}\treference-gap:no-Torch-SHA256-operation\treference-gap:no-Torch-SHA256-operation",
                    hex(portable),
                )
                .expect("writing a String is infallible");
            }
        }
    }

    Ok(rows.into_bytes())
}

fn digest(mut hasher: Sha256, bytes: &[u8], chunk: usize) -> [u8; 32] {
    if chunk == 0 {
        hasher.update(bytes);
    } else {
        for part in bytes.chunks(chunk) {
            hasher.update(part);
        }
    }
    hasher.finalize()
}

fn hex(digest: [u8; 32]) -> String {
    let mut output = String::with_capacity(64);

    for byte in digest {
        write!(output, "{byte:02x}").expect("writing a String is infallible");
    }

    output
}

fn require_digest(expected: [u8; 32], observed: [u8; 32]) -> Result<(), ValidationError> {
    if observed != expected {
        return Err(ValidationError::setup("SHA-256 completed digest mismatch"));
    }
    Ok(())
}

fn match_receipt(expected: &[u8], recorded: &[u8]) -> Result<(), ValidationError> {
    if expected != recorded {
        return Err(ValidationError::setup(
            "SHA-256 protocol receipt differs from completed work or current ISA disposition",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
