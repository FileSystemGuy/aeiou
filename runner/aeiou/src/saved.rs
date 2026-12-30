//! Files a tool writes and says it wrote: closed with the answer of `close` read. A client that
//! sends what it holds at the close (NFS, FUSE) says there, and nowhere else, that the storage was
//! full or failed; dropping a `File` throws that away (RC4 review).

use std::fs::File;
use std::io::{Error, Result, Write};
use std::os::fd::IntoRawFd;
use std::path::{Path, PathBuf};

/// Close `f`, and its error. The descriptor is gone whatever `close` returns, so never retried.
pub fn close(f: File) -> Result<()> {
    match unsafe { libc::close(f.into_raw_fd()) } {
        0 => Ok(()),
        _ => Err(Error::last_os_error()),
    }
}

/// Write out what `w` holds, and close its file.
pub fn finish(w: std::io::BufWriter<File>) -> Result<()> {
    close(w.into_inner().map_err(|e| e.into_error())?)
}

/// Where a file written beside its name and renamed into place goes: the file itself, a symbolic
/// link followed, and whether it may be. A device or a pipe is written to where it is, since a
/// rename puts a file in its place (RC5: `/dev/null`, for root).
pub fn target(path: &Path) -> (PathBuf, bool) {
    match path.canonicalize() {
        Ok(real) => {
            let file = real.metadata().map_or(true, |m| m.is_file());
            // `/dev/stdout` of a pipe leads to a name that is no path
            if file { (real, true) } else { (path.into(), false) }
        }
        Err(_) => (path.into(), std::fs::metadata(path).map_or(true, |m| m.is_file())),
    }
}

/// `write`, flushed to stable storage first: a run's report, the last file it leaves.
pub fn keep(path: &Path, bytes: impl AsRef<[u8]>) -> Result<()> {
    let mut f = File::create(path)?;
    f.write_all(bytes.as_ref())?;
    match f.sync_all() {
        // not a file its system can flush
        Err(e) if e.raw_os_error() != Some(libc::EINVAL) => return Err(e),
        _ => {}
    }
    close(f)
}

/// `std::fs::write`, the close's error its own.
pub fn write(path: &Path, bytes: impl AsRef<[u8]>) -> Result<()> {
    let mut f = File::create(path)?;
    f.write_all(bytes.as_ref())?;
    close(f)
}

/// The regular file `path` names, or the one a write to it would make: what two names are
/// compared by. `None` for a device, a pipe, or a directory, which no write replaces.
#[derive(PartialEq)]
enum At {
    /// Its device and inode, so a link of either kind is the file it leads to.
    There(u64, u64),
    /// Its directory's device and inode, and its name there.
    New(u64, u64, std::ffi::OsString),
}

fn at(path: &Path) -> Option<At> {
    use std::os::unix::fs::MetadataExt;
    let mut path = path.to_path_buf();
    for _ in 0..40 {
        if let Ok(m) = std::fs::metadata(&path) {
            return m.is_file().then(|| At::There(m.dev(), m.ino()));
        }
        let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new(".")).to_path_buf();
        // a link to a file not made yet: the write makes the one it leads to
        match std::fs::read_link(&path) {
            Ok(to) => path = dir.join(to),
            Err(_) => {
                let d = std::fs::metadata(&dir).ok()?;
                return Some(At::New(d.dev(), d.ino(), path.file_name()?.to_os_string()));
            }
        }
    }
    None
}

/// Whether the two names are of one regular file, there or still to be made.
pub fn same_file(a: &Path, b: &Path) -> bool {
    matches!((at(a), at(b)), (Some(x), Some(y)) if x == y)
}

/// A usage error where a file a command is to write (`outputs`, each with its option) is one it
/// reads (`inputs`, each with how the command line names it) or another it writes. Asked before
/// any of them is written, by every command with an output option (RC5 review: `aeiou-trace
/// export -o T T` left the export where a capture had been, and exit 0).
pub fn apart(outputs: &[(&str, &Path)], inputs: &[(String, &Path)]) -> anyhow::Result<()> {
    for (i, (flag, out)) in outputs.iter().enumerate() {
        if let Some((what, p)) = inputs.iter().find(|(_, p)| same_file(out, p)) {
            crate::usage!("{flag} {}: the same file as {what} {}, which this command reads and would replace; name another file", out.display(), p.display());
        }
        if let Some((other, p)) = outputs[..i].iter().find(|(_, p)| same_file(out, p)) {
            crate::usage!("{flag} {}: the same file as {other} {}, and one would replace the other; name another file", out.display(), p.display());
        }
    }
    Ok(())
}
