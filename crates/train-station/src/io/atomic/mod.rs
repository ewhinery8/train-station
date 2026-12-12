//! Shared atomic file replacement: exclusive temporary sibling, completed write, optional
//! durability sync, then platform replacement.
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::io::{IoError, IoErrorKind};

/// How far a file save must reach before it reports success. Saves write a temporary file next
/// to the destination and replace the destination with it, so a failed save keeps the old file.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum Durability {
    /// Complete write and flush, then replace. A crash may lose or roll back the save.
    #[default]
    Flush,
    /// Additionally sync the temporary file before the replacement and, on Unix, the parent
    /// directory after it; a failed directory sync is
    /// [`IoErrorKind::Durability`](crate::io::IoErrorKind::Durability). Other platforms have no
    /// directory sync in the standard library, so the replacement itself is unconfirmed there
    /// and a crash right after a successful save may roll the destination back.
    Sync,
}

static SEQUENCE: AtomicU64 = AtomicU64::new(0);
const ATTEMPTS: usize = 64;
/// Characters of the destination name kept in the temporary's name. The sibling must fit the
/// platform's per-component limit (255 bytes or UTF-16 units) even when the destination name
/// itself nearly does, so only an identifying prefix is embedded.
const NAME_PREFIX_CHARS: usize = 32;

fn create_temporary(path: &Path) -> Result<(PathBuf, File), IoError> {
    let Some(file_name) = path.file_name() else {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "path has no file name").into());
    };

    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    let prefix: String = file_name
        .to_string_lossy()
        .chars()
        .take(NAME_PREFIX_CHARS)
        .collect();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.subsec_nanos());

    for _ in 0..ATTEMPTS {
        let name = format!(
            ".{prefix}.{}.{nanos}.{}.tmp",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        );
        let candidate = parent.map_or_else(|| PathBuf::from(&name), |parent| parent.join(&name));

        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }

    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "no unused temporary sibling name",
    )
    .into())
}

#[cfg(unix)]
fn sync_directory(directory: &Path) -> io::Result<()> {
    File::open(directory)?.sync_all()
}

#[cfg(not(unix))]
fn sync_directory(_: &Path) -> io::Result<()> {
    Ok(())
}

/// Replaces `path` with the completed temporary file. Errors before the replacement leave
/// the destination untouched and remove the temporary; an error after it is `Durability`.
fn commit(
    (temporary, path): (&Path, &Path),
    durability: Durability,
    sync: impl FnOnce(&Path) -> io::Result<()>,
) -> Result<(), IoError> {
    if let Err(error) = fs::rename(temporary, path) {
        let _ = fs::remove_file(temporary);
        return Err(IoError::with_source(IoErrorKind::FileCommit, error));
    }

    if durability == Durability::Sync {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty());
        sync(parent.unwrap_or_else(|| Path::new(".")))
            .map_err(|error| IoError::with_source(IoErrorKind::Durability, error))?;
    }

    Ok(())
}

/// Removes the temporary sibling on every exit before the replacement, including an unwind out
/// of the writer (a panicking codec callback); `commit` takes over the file's fate.
struct Pending<'a>(Option<&'a Path>);

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        if let Some(temporary) = self.0 {
            let _ = fs::remove_file(temporary);
        }
    }
}

/// Writes through `write` into an exclusive temporary sibling and atomically replaces `path`.
/// An error or an unwind before the replacement keeps the old destination and removes the
/// temporary.
pub(in crate::io) fn write_atomic(
    path: &Path,
    durability: Durability,
    write: impl FnOnce(&mut File) -> Result<(), IoError>,
) -> Result<(), IoError> {
    let (temporary, file) = create_temporary(path)?;
    let mut pending = Pending(Some(&temporary));

    // The file closes before the temporary is removed, on success, error and unwind alike.
    {
        let mut file = file;
        write(&mut file)
            .and_then(|()| file.flush().map_err(IoError::from))
            .and_then(|()| match durability {
                Durability::Flush => Ok(()),
                Durability::Sync => file.sync_all().map_err(IoError::from),
            })?;
    }

    // `commit` removes the temporary itself when the replacement is refused.
    pending.0 = None;
    commit((&temporary, path), durability, sync_directory)
}

#[cfg(test)]
mod tests;
