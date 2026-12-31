//! Whose a root of the storage is, while a datagen or a run is at work on it (2026-12-30, RC5): one
//! file at the root that says so, made where there is none by a step only one of any number of
//! hosts can win, so of two commands begun together at one root one is refused.
//!
//! **What is a claim.** A datagen's, of a dataset's root and of a state's, is `CLAIM`, gone when the
//! datagen ends; so is a run's of a state's root, from before its marker to its end. A run's of an output namespace's
//! root is its mark `.aeiou-namespace.started` (`run::NAMESPACE_STARTED`), which stays as the sign
//! that a run wrote there. A dataset or an input namespace that a run reads has none: any number of
//! runs read one at once.
//!
//! **Taking one.** On a file system the claim is written whole under a name of its own and then
//! given its real one by `link`, which fails where that name is and which an NFS server decides,
//! whatever a client has cached; a file system without links gets `O_EXCL`, whose claim is empty
//! until it is filled, so an empty one is nobody's only once it has stayed so for `FILLING`. On an object store it
//! is a `PUT` with `If-None-Match: *`; on a store that has no conditional `PUT` it is a look and then
//! a plain one, which refuses a second command but not one begun in the same instant. Several hosts are one owner: rank 0 claims what they share
//! and each host what is its own, under one token.
//!
//! **A dead one.** The claim says who made it: the host, the boot, the process and when it
//! started, so on the same host a claim whose process is gone is known to be dead and is taken over without a word.
//! Elsewhere it cannot be known, and the refusal says whose it is and the one command that gives it
//! up: to empty the file, which is a claim of nobody's. Taking one over, too, is a step only one
//! can win: `link` to a second name, the claim read again, and that name renamed to the first. The
//! second name of one that died at that step is taken over the same way, by a third: nobody removes
//! a file of this protocol that is not its own, since between its reading and its removal it may
//! have become another's. On an object store a `PUT` with `If-Match`.

use std::io::ErrorKind;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use crate::object::Store;

/// A datagen's claim of a dataset's or a state's root, and a run's of a state's.
pub const CLAIM: &str = ".aeiou-claim";

/// How long an empty claim is left to whoever may be about to fill it (a file system without links).
const FILLING: std::time::Duration = std::time::Duration::from_secs(1);

/// Where a claim is: a directory, or a key of a store below its endpoint's prefix.
#[derive(Clone)]
pub enum At {
    Dir(PathBuf),
    Key(Arc<Store>, String),
}

/// A claim as read: its bytes, and an object's entity tag.
struct Seen {
    raw: Vec<u8>,
    tag: Option<String>,
}

impl At {
    /// The root itself.
    pub fn show_root(&self) -> String {
        match self {
            At::Dir(d) => d.display().to_string(),
            At::Key(s, rest) => s.show(rest),
        }
    }

    /// The claim or mark `name` as a document, null where it is none.
    pub fn document(&self, name: &str) -> Result<Option<Value>> {
        Ok(self.read(name)?.map(|s| serde_json::from_slice(&s.raw).unwrap_or_default()))
    }

    /// Whether the file `name` is there.
    pub fn has(&self, name: &str) -> Result<bool> {
        Ok(self.read(name)?.is_some())
    }

    fn show(&self, name: &str) -> String {
        match self {
            At::Dir(d) => d.join(name).display().to_string(),
            At::Key(s, rest) => s.show(&crate::payload::join_key(rest, name)),
        }
    }

    fn read(&self, name: &str) -> Result<Option<Seen>> {
        let what = || self.show(name);
        match self {
            At::Dir(d) => {
                // (a name another NFS client has just replaced may lead to the file it had)
                for _ in 0..8 {
                    match std::fs::read(d.join(name)) {
                        Err(e) if e.raw_os_error() == Some(libc::ESTALE) => continue,
                        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
                        r => return Ok(Some(Seen { raw: r.with_context(what)?, tag: None })),
                    }
                }
                Err(std::io::Error::from_raw_os_error(libc::ESTALE)).with_context(what)
            }
            At::Key(s, rest) => Ok(s.get_tagged(&crate::payload::join_key(rest, name)).with_context(what)?.map(|(raw, tag)| Seen { raw, tag })),
        }
    }

    /// `body` under `name` where there is nothing: whether this made it.
    fn make(&self, name: &str, body: &[u8]) -> Result<bool> {
        let what = || format!("claiming {}", self.show(name));
        let d = match self {
            At::Dir(d) => d,
            // (looked at first for a store that takes the condition and does not keep it, or has none)
            At::Key(s, rest) => return Ok(self.read(name)?.is_none() && s.put_new(&crate::payload::join_key(rest, name), body.to_vec()).with_context(what)?),
        };
        let (path, tmp) = (d.join(name), d.join(format!("{name}.tmp.{:016x}", random())));
        let placed = std::fs::write(&tmp, body).and_then(|_| std::fs::hard_link(&tmp, &path));
        let _ = std::fs::remove_file(&tmp);
        match placed {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => Ok(false),
            // no links here: the name made alone, then its content
            Err(e) if matches!(e.raw_os_error(), Some(libc::EPERM | libc::EOPNOTSUPP | libc::ENOSYS)) => {
                match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                    // (one slower than `FILLING` may have been taken for nobody's: read again)
                    Ok(mut f) => {
                        std::io::Write::write_all(&mut f, body).with_context(what)?;
                        drop(f);
                        Ok(self.read(name)?.is_some_and(|s| s.raw == body))
                    }
                    Err(e) if e.kind() == ErrorKind::AlreadyExists => Ok(false),
                    Err(e) => Err(e).with_context(what),
                }
            }
            Err(e) => Err(e).with_context(what),
        }
    }

    /// `body` in place of the claim `was`: whether it was still there and this replaced it.
    fn replace(&self, name: &str, was: &Seen, body: &[u8]) -> Result<bool> {
        match self {
            At::Dir(d) => {
                let next = format!("{name}.next");
                if !self.make(&next, body)? {
                    let mut left = self.read(&next)?;
                    // (no links: about to be filled)
                    if left.as_ref().is_some_and(|s| s.raw.is_empty()) {
                        std::thread::sleep(FILLING);
                        left = self.read(&next)?;
                    }
                    let Some(left) = left else { return Ok(false) };
                    if left.raw != body && refusal(self, &next, &left.raw).is_some() {
                        let path = self.show(&next);
                        bail!("{path}: another command is taking over the claim of one that is dead; run this again, and if this file is still there, remove it: rm {}", quoted(&path));
                    }
                    // one that was killed as it took the claim over left this: taken over as the claim
                    // itself is, never removed, for by now it may be the `next` of one that lives
                    if left.raw != body && !self.replace(&next, &left, body)? {
                        return Ok(false);
                    }
                }
                let same = self.read(name).map(|s| s.is_some_and(|s| s.raw == was.raw));
                if !matches!(same, Ok(true)) {
                    let _ = std::fs::remove_file(d.join(&next));
                    return same;
                }
                match std::fs::rename(d.join(&next), d.join(name)) {
                    Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
                    r => r.with_context(|| format!("claiming {}", self.show(name)))?,
                }
                // (another that found the same dead one's `next` may have put its own in this one's place)
                Ok(self.read(name)?.is_some_and(|s| s.raw == body))
            }
            At::Key(s, rest) => s.put_over(&crate::payload::join_key(rest, name), body.to_vec(), was.tag.clone()).with_context(|| format!("claiming {}", self.show(name))),
        }
    }

    fn put(&self, name: &str, body: &[u8]) -> Result<()> {
        match self {
            At::Dir(d) => {
                let tmp = d.join(format!("{name}.tmp.{:016x}", random()));
                let r = std::fs::write(&tmp, body).and_then(|_| std::fs::rename(&tmp, d.join(name)));
                if r.is_err() {
                    let _ = std::fs::remove_file(&tmp);
                }
                Ok(r?)
            }
            At::Key(s, rest) => Ok(s.put(&crate::payload::join_key(rest, name), body.to_vec())?),
        }
    }

    fn remove(&self, name: &str) -> Result<()> {
        match self {
            At::Dir(d) => match std::fs::remove_file(d.join(name)) {
                Err(e) if e.kind() != ErrorKind::NotFound => Err(e.into()),
                _ => Ok(()),
            },
            At::Key(s, rest) => Ok(crate::object::block(s.delete(&crate::payload::join_key(rest, name)))?),
        }
    }

    /// The command that makes the claim nobody's.
    fn give_up(&self, name: &str) -> String {
        match self {
            At::Dir(d) => format!("truncate -s 0 {}", quoted(&d.join(name).display().to_string())),
            At::Key(..) => {
                let uri = self.show(name);
                let (bucket, key) = uri.trim_start_matches("s3://").split_once('/').unwrap_or_default();
                format!("aws s3api put-object --bucket {} --key {}", quoted(bucket), quoted(key))
            }
        }
    }
}

/// `s` as one word of a shell's command, whatever it holds.
fn quoted(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

/// 64 bits of the system's randomness, else the clock's.
pub fn random() -> u64 {
    let mut b = [0u8; 8];
    std::fs::File::open("/dev/urandom").and_then(|mut f| std::io::Read::read_exact(&mut f, &mut b)).map_or_else(|_| (crate::datagen::now_f64() * 1e6) as u64, |_| u64::from_le_bytes(b))
}

fn line(path: &str) -> String {
    std::fs::read_to_string(path).map(|s| s.trim().to_string()).unwrap_or_default()
}

/// The state and the start time (clock ticks since the boot) of process `pid`.
fn process(pid: i64) -> Option<(char, u64)> {
    let s = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // after the command's name, which may hold anything
    let f: Vec<&str> = s[s.rfind(')')? + 1..].split_whitespace().collect();
    Some((f.first()?.chars().next()?, f.get(19)?.parse().ok()?))
}

/// This process as an owner: `what` it is (`aeiou run`), under `token`, with what else the claim says.
pub fn owner(token: &str, what: &str) -> Value {
    let pid = std::process::id() as i64;
    json!({
        "token": token, "what": what, "host": crate::run::hostname(), "machine_id": line("/etc/machine-id"), "boot_id": line("/proc/sys/kernel/random/boot_id"),
        "pid_ns": std::fs::read_link("/proc/self/ns/pid").map(|p| p.display().to_string()).unwrap_or_default(),
        "pid": pid, "start": process(pid).map(|p| p.1), "at": crate::datagen::now_f64(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Life {
    Dead,
    Live,
    Unknown,
}

/// Whether the process that is `o` still runs, as far as this host can tell; an owner that is none is dead.
fn life(o: &Value) -> Life {
    if !o.is_object() {
        return Life::Dead;
    }
    let me = owner("", "");
    let same = |k: &str| o[k] == me[k] && o[k].as_str().is_some_and(|s| !s.is_empty());
    if same("boot_id") && same("pid_ns") {
        let pid = o["pid"].as_i64().unwrap_or(0);
        // SAFETY: signal 0 sends nothing
        if pid <= 0 || (unsafe { libc::kill(pid as i32, 0) } != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)) {
            return Life::Dead;
        }
        return match process(pid) {
            Some((s, t)) if matches!(s, 'Z' | 'X') || o["start"].as_u64().is_some_and(|x| x != t) => Life::Dead,
            _ => Life::Live,
        };
    }
    // this host, started again since
    if same("host") && same("machine_id") && !same("boot_id") && o["boot_id"].as_str().is_some_and(|s| !s.is_empty()) {
        return Life::Dead;
    }
    Life::Unknown
}

fn owner_of(raw: &[u8]) -> Value {
    serde_json::from_slice::<Value>(raw).map(|mut v| v["owner"].take()).unwrap_or_default()
}

/// Why a root whose claim `name` is `raw` is not to be touched, and what to do; nothing where it
/// may be taken: the claim is nobody's, or its owner is known to be dead.
fn refusal(at: &At, name: &str, raw: &[u8]) -> Option<(Life, String)> {
    let o = owner_of(raw);
    let life = life(&o);
    if life == Life::Dead {
        return None;
    }
    let ago = (crate::datagen::now_f64() - o["at"].as_f64().unwrap_or(0.0)).max(0.0);
    let who = format!("`{}` on {}, pid {}, begun {ago:.0} s ago", o["what"].as_str().unwrap_or("aeiou"), o["host"].as_str().unwrap_or("?"), o["pid"]);
    Some((life, match life {
        Life::Live => format!("in use by {who}: let it end, or stop it, and run this again"),
        _ => format!("in use by {who}, and this host cannot see whether that still runs: let it end, or stop it; if it is dead, `{}` gives up its claim, and run this again", at.give_up(name)),
    }))
}

/// Why the root at `at` is another's to change now, by its claim `name`: `None` where nobody's is there.
pub fn in_use(at: &At, name: &str) -> Result<Option<String>> {
    Ok(at.read(name)?.and_then(|s| refusal(at, name, &s.raw)).map(|(_, why)| why))
}

/// `in_use`, an owner this host cannot see passed over when `over` says so, as `take` does.
pub fn in_use_but(at: &At, name: &str, over: &dyn Fn(&Value) -> bool) -> Result<Option<String>> {
    let Some(seen) = at.read(name)? else { return Ok(None) };
    Ok(refusal(at, name, &seen.raw).filter(|(life, _)| *life == Life::Live || !over(&owner_of(&seen.raw))).map(|(_, why)| why))
}

/// What a claim given up leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Leave {
    Nothing,
    /// What was there before it: a dead run's mark is still a sign.
    Before,
    /// The mark without its owner: the sign that a run wrote here.
    Sign,
}

/// A claim this process holds; dropped, it is given up, leaving what `leave` says.
pub struct Claim {
    at: At,
    name: &'static str,
    body: Vec<u8>,
    before: Option<Vec<u8>>,
    pub leave: Leave,
    held: bool,
}

/// Claim the root `at` for `owner`, the file `name` holding `more` beside it. A claim that is there
/// is taken over when it is nobody's or its owner is dead, or when `over` says so of an owner this host
/// cannot see; else the refusal says whose it is.
pub fn take(at: At, name: &'static str, owner: Value, more: Value, over: &dyn Fn(&Value) -> bool) -> Result<Claim> {
    let mut doc = json!({"aeiou_claim": 1, "owner": owner});
    for (k, v) in more.as_object().into_iter().flatten() {
        doc[k] = v.clone();
    }
    let body = (serde_json::to_string_pretty(&doc)? + "\n").into_bytes();
    let claim = |before: Option<Vec<u8>>| Claim { at: at.clone(), name, body: body.clone(), before, leave: Leave::Nothing, held: true };
    let mut waited = matches!(at, At::Key(..));
    for _ in 0..16 {
        if at.make(name, &body)? {
            return Ok(claim(None));
        }
        // (gone again since: its owner has ended)
        let Some(seen) = at.read(name)? else { continue };
        // made, and the answer lost: an NFS server's or a store's second try found the first's
        if seen.raw == body {
            return Ok(claim(None));
        }
        // given up, or made an instant ago where there are no links
        if seen.raw.is_empty() && !std::mem::replace(&mut waited, true) {
            std::thread::sleep(FILLING);
            continue;
        }
        if let Some((life, no)) = refusal(&at, name, &seen.raw) {
            if life == Life::Live || !over(&owner_of(&seen.raw)) {
                bail!("{no}");
            }
        }
        if at.replace(name, &seen, &body)? {
            return Ok(claim(Some(seen.raw)));
        }
    }
    bail!("{}: commands come and go here faster than this one can claim it: run it again", at.show(name))
}

impl Claim {
    /// Whether the claim at the root is still this one.
    pub fn mine(&self) -> Result<bool> {
        Ok(self.at.read(self.name)?.is_some_and(|s| s.raw == self.body))
    }

    pub fn at(&self) -> &At {
        &self.at
    }

    /// Its root, a directory.
    pub fn at_dir(&self) -> Option<&std::path::Path> {
        match &self.at {
            At::Dir(d) => Some(d),
            At::Key(..) => None,
        }
    }

    /// Whether a mark was there before this one (a run's sign).
    pub fn followed(&self) -> bool {
        self.before.is_some()
    }

    /// Give up a mark whose root has its manifest. Where it cannot be removed (a store that takes no
    /// `DELETE`) it is made to say so: beside the manifest it is no sign of a run that died.
    pub fn finish(mut self) {
        if std::mem::take(&mut self.held) && self.mine().unwrap_or(false) && self.at.remove(self.name).is_err() {
            let _ = self.at.put(self.name, (json!({"aeiou_claim": 1, "complete": true}).to_string() + "\n").as_bytes());
        }
    }

    /// Give it up; one that is no longer this process's is left alone.
    pub fn end(&mut self) -> Result<()> {
        if !std::mem::take(&mut self.held) || !self.mine()? {
            return Ok(());
        }
        match (self.leave, &self.before) {
            (Leave::Before, Some(b)) => self.at.put(self.name, b),
            (Leave::Sign, _) => {
                let mut v: Value = serde_json::from_slice(&self.body)?;
                v.as_object_mut().map(|m| m.remove("owner"));
                self.at.put(self.name, (serde_json::to_string_pretty(&v)? + "\n").as_bytes())
            }
            // (a store that takes no `DELETE`: made nobody's)
            _ => self.at.remove(self.name).or_else(|_| self.at.put(self.name, b"")),
        }
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        let _ = self.end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(what: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("aeiou-claim-{what}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn take_it(d: &std::path::Path, o: Value) -> Result<Claim> {
        take(At::Dir(d.into()), CLAIM, o, json!({}), &|_| false)
    }

    /// Of many that claim one root at once, over a dead claim or none, one has it.
    #[test]
    fn one_of_many_wins() {
        let d = dir("many");
        for round in 0..60 {
            if round % 3 > 0 {
                std::fs::write(d.join(CLAIM), b"{}").unwrap();
            }
            // one killed as it took a dead one over
            if round % 3 > 1 {
                std::fs::write(d.join(format!("{CLAIM}.next")), if round == 2 { "" } else { "{}" }).unwrap();
            }
            let at = std::sync::Barrier::new(8);
            let won: Vec<Option<Claim>> = std::thread::scope(|s| {
                let all: Vec<_> = (0..8)
                    .map(|i| {
                        let (d, at) = (&d, &at);
                        s.spawn(move || {
                            at.wait();
                            take_it(d, owner(&format!("t{i}"), "aeiou datagen")).ok()
                        })
                    })
                    .collect();
                all.into_iter().map(|t| t.join().unwrap()).collect()
            });
            let won: Vec<Claim> = won.into_iter().flatten().collect();
            assert_eq!(won.len(), 1, "round {round}");
            assert!(won[0].mine().unwrap());
            drop(won);
            assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0, "round {round}: nothing is left");
        }
        std::fs::remove_dir(&d).unwrap();
    }

    /// What one killed as it took a dead claim over left is itself taken over by a step only one can
    /// win, and never removed (RC7: it was, and what was removed could be a live one's, two of
    /// `one_of_many_wins` then holding the root).
    #[test]
    fn a_dead_takeover_is_taken_over_not_removed() {
        let d = dir("takeover");
        let (next, third) = (d.join(format!("{CLAIM}.next")), d.join(format!("{CLAIM}.next.next")));
        std::fs::write(d.join(CLAIM), "{}").unwrap();
        std::fs::write(&next, "{\"left\": 1}").unwrap();
        std::fs::write(&third, json!({"owner": owner("a", "aeiou datagen")}).to_string()).unwrap();
        let e = take_it(&d, owner("b", "aeiou run")).err().map(|e| e.to_string());
        assert!(e.as_ref().is_some_and(|e| e.contains("another command is taking over")), "{e:?}");
        assert_eq!(std::fs::read(&next).unwrap(), b"{\"left\": 1}");
        // that one dead too
        std::fs::write(&third, "{}").unwrap();
        let c = take_it(&d, owner("b", "aeiou run")).unwrap();
        assert!(c.mine().unwrap());
        drop(c);
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0);
        std::fs::remove_dir(&d).unwrap();
    }

    /// A claim made where there are no links is empty until it is filled, and is not taken for one
    /// given up meanwhile (RC5: it was, and both had it); one that stays empty is nobody's.
    #[test]
    fn a_claim_being_filled_is_its_makers() {
        let d = dir("filling");
        let mut f = std::fs::File::create_new(d.join(CLAIM)).unwrap();
        let e = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(FILLING / 5);
                std::io::Write::write_all(&mut f, json!({"owner": owner("a", "aeiou datagen")}).to_string().as_bytes()).unwrap();
            });
            take_it(&d, owner("b", "aeiou run")).err().map(|e| e.to_string())
        });
        assert!(e.as_ref().is_some_and(|e| e.contains("in use by `aeiou datagen`")), "{e:?}");
        std::fs::write(d.join(CLAIM), b"").unwrap();
        drop(take_it(&d, owner("b", "aeiou run")).unwrap());
        std::fs::remove_dir(&d).unwrap();
    }

    /// A claim is refused by what can be known of its owner: alive here, dead here (its process
    /// gone, its number another's, the host started again), or on a host this one cannot see.
    #[test]
    fn a_dead_owner_is_told_where_it_can_be() {
        let d = dir("dead");
        let mut kid = std::process::Command::new("true").spawn().unwrap();
        let gone = kid.id();
        kid.wait().unwrap();
        let me = owner("x", "aeiou run");
        let with = |f: &dyn Fn(&mut Value)| {
            let mut o = me.clone();
            f(&mut o);
            o
        };
        let cases = [
            ("alive", with(&|_| ()), Some("let it end")),
            ("gone", with(&|o| o["pid"] = json!(gone)), None),
            ("another's number", with(&|o| o["start"] = json!(1)), None),
            ("a boot ago", with(&|o| o["boot_id"] = json!("old")), if me["machine_id"] == "" { Some("cannot see") } else { None }),
            ("another host", with(&|o| (o["boot_id"], o["host"], o["machine_id"]) = (json!("b"), json!("far"), json!("m"))), Some("truncate -s 0 '")),
            ("a container of this host", with(&|o| o["pid_ns"] = json!("pid:[1]")), Some("cannot see")),
        ];
        for (what, o, refused) in cases {
            std::fs::write(d.join(CLAIM), json!({"owner": o}).to_string()).unwrap();
            match (take_it(&d, owner("y", "aeiou datagen")), refused) {
                (Err(e), Some(says)) => assert!(e.to_string().contains(says) && e.to_string().contains("`aeiou run`"), "{what}: {e}"),
                (Ok(c), None) => assert!(c.mine().unwrap() && c.followed(), "{what}"),
                (r, _) => panic!("{what}: {:?}", r.map(|_| ())),
            }
        }
        // the command the refusal gives works as printed, under any name (RC5: not with a `'` in the path)
        let q = d.join("it's \"1\"");
        std::fs::create_dir(&q).unwrap();
        let far = with(&|o| (o["boot_id"], o["host"], o["machine_id"]) = (json!("b"), json!("far"), json!("m")));
        std::fs::write(q.join(CLAIM), json!({"owner": far}).to_string()).unwrap();
        let e = take_it(&q, owner("y", "aeiou datagen")).err().unwrap().to_string();
        let cmd = &e[e.find("`truncate").unwrap() + 1..e.rfind("` gives up").unwrap()];
        assert!(std::process::Command::new("sh").args(["-c", cmd]).status().unwrap().success(), "{cmd}");
        drop(take_it(&q, owner("y", "aeiou datagen")).unwrap());
        std::fs::remove_dir(&q).unwrap();
        std::fs::write(d.join(CLAIM), b"").unwrap();
        // one that is no longer this process's is left to whom it is
        let c = take_it(&d, owner("y", "aeiou datagen")).unwrap();
        std::fs::write(d.join(CLAIM), b"another's").unwrap();
        assert!(!c.mine().unwrap());
        drop(c);
        assert_eq!(std::fs::read(d.join(CLAIM)).unwrap(), b"another's");
        std::fs::remove_file(d.join(CLAIM)).unwrap();
        std::fs::remove_dir(&d).unwrap();
    }
}
