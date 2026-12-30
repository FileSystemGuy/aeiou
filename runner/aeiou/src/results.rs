//! A run's directory of results, `--results PREFIX` (`runner/REFERENCE.md` §12;
//! `DESIGN_REVIEW.md` §3.100, the note "Load points and the SLA, under debate", P7 (f), decided
//! 2026-12-03): `PREFIX-<UTC time>/`, made by rank 0 (the only host on one), never one that
//! exists, holding everything the run writes: its JSON reports, each host's text, its order log,
//! its series. And the gate's check of where it lives, on every host, before any op: that every
//! host sees the one directory (a token rank 0 writes there, read back by each host, and a ready
//! file each host writes, which rank 0 reads before it opens the gate), and that it is apart from
//! the storage under test (each host for itself, against each root it uses: on one host the
//! results' path may be that host's own node-local storage, part of the system under test).
//!
//! Apart is judged as the WG's `mlpstorage` judges it (`benchmarks/fs_separation_probe.py`,
//! its issue #601): a sentinel made with `O_EXCL` in the results' directory is `link()`ed into
//! the root; `EXDEV` says another file system (as `EROFS` does, a root mounted read-only, where
//! the devices differ), a link made says the same one, and any other error refuses the run, since
//! it cannot verify. Never the FSID, which FUSE does not make unique. Beside it, the same `st_dev` is refused: one file system's instance even through a
//! bind mount, across which `link()` gives `EXDEV` though nothing is crossed (FUSE gives each
//! mount its own device, so it is never a false alarm). The same mount source in
//! `/proc/self/mountinfo` (one export mounted twice) is a warning, recorded, not a refusal:
//! different FUSE file systems often show one source name. One module for every workload and
//! every subcommand that writes a run's results.

use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

/// The token's file in the run's directory, rank 0's, read back by every host.
pub const TOKEN: &str = "gate.token";
/// The sentinel's name: `.aeiou`, which no generated name may begin with (V13).
const SENTINEL: &str = ".aeiou-sep-";

/// The run's directory for `prefix` at `now`: `PREFIX-YYYYMMDDTHHMMSS.mmmZ`, UTC.
pub fn dir_name(prefix: &Path, now: SystemTime) -> PathBuf {
    let ms = now.duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    let (days, rest) = ((ms / 86_400_000) as i64, ms % 86_400_000);
    let (y, m, d) = civil(days);
    let (h, mi, s, milli) = (rest / 3_600_000, rest / 60_000 % 60, rest / 1000 % 60, rest % 1000);
    let mut name = prefix.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(format!("-{y:04}{m:02}{d:02}T{h:02}{mi:02}{s:02}.{milli:03}Z"));
    prefix.with_file_name(name)
}

/// The civil date of a count of days since 1970-01-01 (Howard Hinnant's `civil_from_days`).
fn civil(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// Make the run's directory under `prefix` now. Its parent must exist (a mistyped prefix makes
/// no tree), and a directory of that name is never reused: a run never writes over another's.
pub fn create(prefix: &Path) -> Result<PathBuf> {
    if prefix.as_os_str().is_empty() || prefix.file_name().is_none() {
        bail!("--results {}: a prefix names a directory to make, `DIR/NAME`", prefix.display());
    }
    // a completed directory name: the run's would be made beside it, on another file system where
    // it is a mount point
    let text = prefix.to_string_lossy();
    if text.ends_with('/') {
        bail!("--results {text}: a prefix ends in the name the run's directory begins with, which its time follows: {text}run makes {text}run-<time>");
    }
    let parent = match prefix.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    if !parent.is_dir() {
        bail!("--results {}: {} is not a directory", prefix.display(), parent.display());
    }
    let dir = dir_name(prefix, SystemTime::now());
    match std::fs::create_dir(&dir) {
        Ok(()) => Ok(dir),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => bail!("--results {}: {} exists; a run never writes over another's", prefix.display(), dir.display()),
        Err(e) => Err(anyhow!("--results {}: cannot make {}: {e}", prefix.display(), dir.display())),
    }
}

/// Random hex from the operating system, `n` bytes of it.
pub fn random_hex(n: usize) -> Result<String> {
    use std::io::Read;
    let mut b = vec![0u8; n];
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).context("/dev/urandom")?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}

/// Rank 0's token, written in the run's directory; the value goes to every host with
/// `Welcome`.
pub fn write_token(dir: &Path) -> Result<String> {
    let t = random_hex(16)?;
    crate::saved::write(&dir.join(TOKEN), format!("{t}\n")).with_context(|| format!("--results: {}", dir.join(TOKEN).display()))?;
    Ok(t)
}

/// A host's reading of rank 0's token where `--results` put it: the run's directory is
/// shared only if each host finds there what rank 0 wrote.
pub fn check_token(dir: &Path, token: &str, host: &str) -> Result<()> {
    let at = dir.join(TOKEN);
    match std::fs::read_to_string(&at) {
        Ok(t) if t.trim() == token => Ok(()),
        Ok(_) => bail!("--results: {host} reads another token at {}: the run's directory is not the one rank 0 made; --results must be on storage every host shares", at.display()),
        Err(e) => bail!("--results: {host} cannot read {}: {e}; --results must be on storage every host shares", at.display()),
    }
}

/// The ready file of a rank, its verdict on where the results live.
pub fn ready_file(dir: &Path, rank: i64) -> PathBuf {
    dir.join(format!("rank-{rank}.ready"))
}

/// Write this host's ready file: its verdict, for rank 0 to read before the gate opens.
pub fn write_ready(dir: &Path, rank: i64, verdict: &Value) -> Result<()> {
    let f = ready_file(dir, rank);
    crate::saved::write(&f, serde_json::to_string(verdict)? + "\n").with_context(|| format!("--results: {}", f.display()))
}

/// Rank 0, once every host is ready: each host's ready file, read where every host wrote it.
/// A file not there is a host that does not share the directory.
pub fn read_ready(dir: &Path, hosts: &[(i64, String)]) -> Result<Vec<Value>> {
    let mut out = Vec::new();
    let mut missing = Vec::new();
    for (rank, host) in hosts {
        match std::fs::read_to_string(ready_file(dir, *rank)).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) {
            Some(v) => out.push(v),
            None => missing.push(format!("rank {rank} ({host})")),
        }
    }
    if !missing.is_empty() {
        bail!("--results: rank 0 does not find the ready file of {} in {}: --results must be on storage every host shares", missing.join(", "), dir.display());
    }
    Ok(out)
}

/// One mount of `/proc/self/mountinfo`: its mount point, its file system's type, its source.
#[derive(Debug, Clone, PartialEq)]
pub struct Mount {
    pub point: PathBuf,
    pub fstype: String,
    pub source: String,
}

/// The mounts of a mountinfo text, each line `ID PARENT MAJ:MIN ROOT POINT OPTS [OPT...] - TYPE
/// SOURCE SUPER` with octal escapes (`\040` a space).
pub fn mounts(text: &str) -> Vec<Mount> {
    text.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split(' ').collect();
            let dash = f.iter().position(|x| *x == "-")?;
            Some(Mount { point: PathBuf::from(unescape(f.get(4)?)), fstype: unescape(f.get(dash + 1)?), source: unescape(f.get(dash + 2)?) })
        })
        .collect()
}

fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 3 < b.len() && b[i + 1..i + 4].iter().all(|c| (b'0'..=b'7').contains(c)) {
            out.push((b[i + 1] - b'0') * 64 + (b[i + 2] - b'0') * 8 + (b[i + 3] - b'0'));
            i += 4;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The mount a resolved path is on: the last listed of the longest mount points over it (a
/// later mount over the same point hides the earlier).
pub fn mount_of<'a>(ms: &'a [Mount], path: &Path) -> Option<&'a Mount> {
    ms.iter().filter(|m| path.starts_with(&m.point)).fold(None, |best: Option<&Mount>, m| match best {
        Some(b) if b.point.components().count() > m.point.components().count() => Some(b),
        _ => Some(m),
    })
}

/// A dataset's or namespace's directory, or a mount below it, on another file system than the
/// directory it was looked for in (`--root`): a link or a mount below that one.
#[derive(Debug, Clone, PartialEq)]
pub struct Below {
    pub name: String,
    pub path: PathBuf,
    pub device: u64,
    pub mount: Option<Mount>,
}

impl Below {
    pub fn json(&self) -> Value {
        json!({"name": self.name, "path": self.path.to_string_lossy(), "device": self.device,
            "mount": self.mount.as_ref().map(|m| json!({"point": m.point, "type": m.fstype, "source": m.source}))})
    }
}

/// Of `used` (each name's directory), those on another file system than `base`, and every other
/// file system mounted below one: once each. A directory not made yet is where it would be made.
/// Links below a name's own directory are not followed: that would be a walk of the corpus.
pub fn below(base: &Path, used: &[(String, PathBuf)]) -> Vec<Below> {
    below_in(&mounts(&crate::counters::proc_text("/proc/self/mountinfo").unwrap_or_default()), base, used)
}

fn below_in(ms: &[Mount], base: &Path, used: &[(String, PathBuf)]) -> Vec<Below> {
    let real = |p: &Path| p.ancestors().find(|a| a.exists()).and_then(|a| std::fs::canonicalize(a).ok());
    let dev = |p: &Path| std::fs::metadata(p).map(|m| m.dev()).ok();
    let Some((base_dev, base_mount)) = real(base).and_then(|b| Some((dev(&b)?, mount_of(ms, &b).cloned()))) else { return Vec::new() };
    let mut out: Vec<Below> = Vec::new();
    for (name, dir) in used {
        let Some(at) = real(dir) else { continue };
        let under = ms.iter().filter(|m| m.point.starts_with(&at) && m.point != at && dir.exists()).map(|m| m.point.clone());
        for path in std::iter::once(at.clone()).chain(under) {
            let (Some(device), mount) = (dev(&path), mount_of(ms, &path).cloned()) else { continue };
            // a subvolume has a device of its own and no mount
            if device == base_dev || mount.as_ref().map(|m| &m.point) == base_mount.as_ref().map(|m| &m.point) || out.iter().any(|b| b.name == *name && b.path == path) {
                continue;
            }
            out.push(Below { name: name.clone(), path, device, mount });
        }
    }
    out
}

/// What one root of the storage under test is to the results' directory.
#[derive(Debug, Clone, PartialEq)]
pub enum Apart {
    /// Another file system: `link()` refused with `EXDEV`, or with `EROFS`, the devices differ.
    Apart,
    /// The same one: a link made, or the same device.
    Same(String),
    /// Not known: a `link()` failing otherwise.
    Unknown(String),
}

/// The verdict of a link probe and a comparison of devices: a link made or one device is the
/// same file system; `EXDEV`, or `EROFS` (a root mounted read-only), with two devices apart; anything else unknown.
pub fn judge(link: &std::io::Result<()>, dev_results: u64, dev_root: u64) -> Apart {
    match link {
        Ok(()) => Apart::Same("a link from the results' directory into it was made".into()),
        Err(_) if dev_results == dev_root => Apart::Same(format!("one device ({dev_root:#x}), as a bind mount shows it")),
        // a root mounted read-only answers EROFS before the two mounts are compared
        Err(e) if matches!(e.raw_os_error(), Some(libc::EXDEV | libc::EROFS)) => Apart::Apart,
        Err(e) => Apart::Unknown(format!("link(): {e}")),
    }
}

/// The check of `results` against each root of the storage under test (`(what, dir)`, `dir`
/// `None` for an object store's, which has no path to probe), on this host. A root the same as
/// the results' or not known refuses the run; the same mount source is a warning. Returns the
/// verdict recorded in the report and the ready file.
pub fn probe_apart(results: &Path, roots: &[(String, Option<PathBuf>)], host: &str, rank: i64) -> Result<Value> {
    let mi = crate::counters::proc_text("/proc/self/mountinfo").unwrap_or_default();
    let ms = mounts(&mi);
    let real_results = std::fs::canonicalize(results).with_context(|| format!("--results: {}", results.display()))?;
    let dev_results = std::fs::metadata(&real_results)?.dev();
    let nonce = random_hex(8)?;
    let mut checked = Vec::new();
    let mut refused = Vec::new();
    let mut warnings = Vec::new();
    for (what, dir) in roots {
        let Some(dir) = dir else {
            checked.push(json!({"root": what, "verdict": "not probed", "why": "an object store has no path to probe"}));
            continue;
        };
        // a root not made yet is made on its nearest existing ancestor's file system, which is
        // probed in its place
        let full = std::path::absolute(dir)?;
        let at = full.ancestors().find(|a| a.try_exists().unwrap_or(true)).unwrap_or(Path::new("/"));
        let real = std::fs::canonicalize(at).with_context(|| format!("--results: the root {what}, {}", dir.display()))?;
        let dev_root = std::fs::metadata(&real)?.dev();
        let src = real_results.join(format!("{SENTINEL}{nonce}"));
        let dst = real.join(format!("{SENTINEL}{nonce}"));
        let made = std::fs::OpenOptions::new().write(true).create_new(true).open(&src);
        if let Err(e) = made {
            bail!("--results: cannot make the probe {}: {e}", src.display());
        }
        let link = std::fs::hard_link(&src, &dst);
        let _ = std::fs::remove_file(&src);
        if link.is_ok() {
            let _ = std::fs::remove_file(&dst);
        }
        let verdict = judge(&link, dev_results, dev_root);
        let (mr, mt) = (mount_of(&ms, &real_results), mount_of(&ms, &real));
        let same_source = matches!((mr, mt), (Some(a), Some(b)) if a.source == b.source && a.fstype == b.fstype && a.point != b.point);
        if same_source && verdict == Apart::Apart {
            warnings.push(format!("{what} ({}) and the results' directory are mounts of one source, {} ({}): if they are one file system mounted twice, the results are on the storage under test", real.display(), mt.unwrap().source, mt.unwrap().fstype));
        }
        let mut row = json!({"root": what, "path": real.to_string_lossy(), "probed_at_ancestor": at != full, "device": dev_root, "mount": mt.map(|m| json!({"point": m.point, "type": m.fstype, "source": m.source}))});
        match &verdict {
            Apart::Apart => row["verdict"] = json!("apart"),
            Apart::Same(why) => {
                row["verdict"] = json!("same");
                row["why"] = json!(why);
                refused.push(format!("{what} ({}): {why}", real.display()));
            }
            Apart::Unknown(why) => {
                row["verdict"] = json!("unknown");
                row["why"] = json!(why);
                refused.push(format!("{what} ({}): cannot verify, {why}", real.display()));
            }
        }
        checked.push(row);
    }
    let v = json!({
        "rank": rank,
        "host": host,
        "method": "link_exdev+st_dev",
        "results": real_results.to_string_lossy(),
        "results_device": dev_results,
        "results_mount": mount_of(&ms, &real_results).map(|m| json!({"point": m.point, "type": m.fstype, "source": m.source})),
        "roots": checked,
        "warnings": warnings,
        "refused": refused,
    });
    if !refused.is_empty() {
        bail!("--results {}: on {host}, the results must be apart from the storage under test: {}", real_results.display(), refused.join("; "));
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn tmp(tag: &str) -> crate::testing::Gone {
        crate::testing::Gone::dir(&format!("results-{tag}"))
    }

    #[test]
    fn a_run_s_directory_is_the_prefix_and_the_utc_time_to_the_millisecond() {
        let t = UNIX_EPOCH + Duration::from_millis(1_764_798_301_123); // 2025-12-03T21:45:01.123Z
        assert_eq!(dir_name(Path::new("/r/kv"), t), PathBuf::from("/r/kv-20251203T214501.123Z"));
        assert_eq!(dir_name(Path::new("kv"), UNIX_EPOCH), PathBuf::from("kv-19700101T000000.000Z"));
        // a leap day, and the turn of a century not divisible by 400
        assert_eq!(civil(11_016), (2000, 2, 29));
        assert_eq!(civil(-25_508), (1900, 3, 1));
    }

    #[test]
    fn a_directory_is_made_once_under_an_existing_parent() {
        let d = tmp("create");
        let made = create(&d.join("run")).unwrap();
        assert!(made.is_dir() && made.file_name().unwrap().to_str().unwrap().starts_with("run-"));
        let e = create(&d.join("no/such/run")).unwrap_err().to_string();
        assert!(e.contains("is not a directory"), "{e}");
        let e = create(Path::new("")).unwrap_err().to_string();
        assert!(e.contains("a prefix names a directory"), "{e}");
        let e = create(Path::new("/")).unwrap_err().to_string();
        assert!(e.contains("a prefix names a directory"), "{e}");
        // a bare name is made in the working directory's, `.`
        assert!(create(Path::new("aeiou-no-such-dir-x/y")).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_name_that_exists_is_never_reused() {
        let d = tmp("exists");
        // the same millisecond: make the name `create` would, then ask for it
        for _ in 0..50 {
            let name = dir_name(&d.join("r"), SystemTime::now());
            std::fs::create_dir_all(&name).unwrap();
            if let Err(e) = create(&d.join("r")) {
                assert!(e.to_string().contains("a run never writes over another's"), "{e}");
                let _ = std::fs::remove_dir_all(&d);
                return;
            }
        }
        panic!("never hit the same millisecond in 50 tries");
    }

    #[test]
    fn the_token_is_read_back_or_the_directory_is_not_shared() {
        let d = tmp("token");
        let t = write_token(&d).unwrap();
        assert_eq!(t.len(), 32);
        check_token(&d, &t, "h1").unwrap();
        let e = check_token(&d, "other", "h1").unwrap_err().to_string();
        assert!(e.contains("h1 reads another token") && e.contains("every host shares"), "{e}");
        let e = check_token(&d.join("gone"), &t, "h2").unwrap_err().to_string();
        assert!(e.contains("h2 cannot read") && e.contains("every host shares"), "{e}");
        write_ready(&d, 0, &json!({"rank": 0})).unwrap();
        write_ready(&d, 1, &json!({"rank": 1})).unwrap();
        assert_eq!(read_ready(&d, &[(0, "a".into()), (1, "b".into())]).unwrap().len(), 2);
        let e = read_ready(&d, &[(0, "a".into()), (2, "c".into())]).unwrap_err().to_string();
        assert!(e.contains("rank 2 (c)") && e.contains("every host shares"), "{e}");
        assert!(write_ready(&d.join("gone"), 3, &json!({})).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn mountinfo_lines_are_read_with_their_escapes_and_the_deepest_mount_wins() {
        let text = "22 1 8:48 / / rw,relatime shared:1 - ext4 /dev/sdd rw\n\
                    30 22 0:26 / /dev/shm rw,nosuid shared:5 - tmpfs none rw\n\
                    41 22 0:40 / /mnt/my\\040nfs rw master:7 - nfs4 srv:/export rw\n\
                    42 22 0:40 / /mnt/again rw - nfs4 srv:/export rw\n\
                    43 22 0:41 / /mnt/again rw - tmpfs over rw\n\
                    bad line\n";
        let ms = mounts(text);
        assert_eq!(ms.len(), 5);
        assert_eq!(ms[2], Mount { point: "/mnt/my nfs".into(), fstype: "nfs4".into(), source: "srv:/export".into() });
        assert_eq!(mount_of(&ms, Path::new("/dev/shm/x")).unwrap().fstype, "tmpfs");
        assert_eq!(mount_of(&ms, Path::new("/home/u")).unwrap().point, PathBuf::from("/"));
        assert_eq!(mount_of(&ms, Path::new("/mnt/my nfs/d")).unwrap().source, "srv:/export");
        // two mounts at one point: the later hides the earlier
        assert_eq!(mount_of(&ms, Path::new("/mnt/again")).unwrap().source, "over");
        assert!(mount_of(&[], Path::new("/x")).is_none());
        assert_eq!(unescape("a\\134b\\"), "a\\b\\");
    }

    #[test]
    fn a_link_made_or_one_device_is_the_same_file_system_and_another_error_unknown() {
        let exdev = || Err(std::io::Error::from_raw_os_error(libc::EXDEV));
        assert_eq!(judge(&exdev(), 1, 2), Apart::Apart);
        // a dataset mounted read-only (RC4)
        let erofs = || Err(std::io::Error::from_raw_os_error(libc::EROFS));
        assert_eq!(judge(&erofs(), 1, 2), Apart::Apart);
        assert!(matches!(judge(&erofs(), 7, 7), Apart::Same(_)));
        assert!(matches!(judge(&Ok(()), 1, 2), Apart::Same(w) if w.contains("link")));
        // a bind mount: EXDEV across mount points, one device
        assert!(matches!(judge(&exdev(), 7, 7), Apart::Same(w) if w.contains("bind mount")));
        assert!(matches!(judge(&Err(std::io::Error::from_raw_os_error(libc::EACCES)), 1, 2), Apart::Unknown(w) if w.contains("link()")));
    }

    #[test]
    fn one_file_system_is_refused_another_passes_and_an_object_store_is_not_probed() {
        let d = tmp("probe");
        let (results, root) = (d.join("results"), d.join("root"));
        std::fs::create_dir_all(&results).unwrap();
        std::fs::create_dir_all(&root).unwrap();
        let e = probe_apart(&results, &[("--root".into(), Some(root.clone()))], "h", 0).unwrap_err().to_string();
        assert!(e.contains("on h, the results must be apart") && e.contains("--root") && e.contains("link"), "{e}");
        // nothing left behind on either side
        assert_eq!(std::fs::read_dir(&results).unwrap().count() + std::fs::read_dir(&root).unwrap().count(), 0);
        // /dev/shm is another file system than the temporary directory's, on the laptop and in CI
        let shm = PathBuf::from(format!("/dev/shm/aeiou-results-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&shm);
        std::fs::create_dir_all(&shm).unwrap();
        let v = probe_apart(&shm, &[("--root".into(), Some(root.clone())), ("cold".into(), None)], "h", 3).unwrap();
        assert_eq!(v["rank"], 3);
        assert_eq!(v["roots"][0]["verdict"], "apart");
        assert_eq!(v["roots"][1]["verdict"], "not probed");
        assert_eq!(std::fs::read_dir(&shm).unwrap().count(), 0);
        // a root not made yet is judged by its nearest existing ancestor's file system
        let e = probe_apart(&results, &[("--root".into(), Some(d.join("gone/deeper")))], "h", 0).unwrap_err().to_string();
        assert!(e.contains("--root") && e.contains("link"), "{e}");
        let v = probe_apart(&shm, &[("--root".into(), Some(d.join("gone/deeper")))], "h", 0).unwrap();
        assert_eq!((&v["roots"][0]["verdict"], &v["roots"][0]["probed_at_ancestor"]), (&json!("apart"), &json!(true)));
        // one named relative to the working directory, by the working directory's, not by `/`'s
        // (RC4 review)
        let v = probe_apart(&shm, &[("--root".into(), Some("aeiou-no-such-root/deeper".into()))], "h", 0).unwrap();
        assert_eq!(v["roots"][0]["path"], std::env::current_dir().unwrap().canonicalize().unwrap().to_str().unwrap());
        assert!(!d.join("gone").exists());
        // a results' directory that is not there
        assert!(probe_apart(&d.join("gone"), &[], "h", 0).is_err());
        let _ = std::fs::remove_dir_all(&shm);
        let _ = std::fs::remove_dir_all(&d);
    }
}
