//! Files a tool writes and says it wrote: closed with the answer of `close` read. A client that
//! sends what it holds at the close (NFS, FUSE) says there, and nowhere else, that the storage was
//! full or failed; dropping a `File` throws that away (RC4 review).

use std::fs::File;
use std::io::{Error, Result, Write};
use std::os::fd::IntoRawFd;
use std::path::Path;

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
