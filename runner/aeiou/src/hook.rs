//! A `hook` (contract 0.41, rule V47; `DESIGN_REVIEW.md` §3.100, "Contract 0.41 proposed",
//! P1′): a callout at a point of an abstract by name. Each name's generic meaning is the
//! runner's: `sync` is sync(2), `drop_caches` what `--drop-caches` does (`cold::drop_caches`).
//! The person running may bind a name to a command in its place (`aeiou run --hook
//! NAME=COMMAND`), run by `sh -c` with the callout's place in its environment; a binding is
//! part of the run's identity, recorded with the command's SHA-256 (but for one with a secret).
//!
//! A hook of `instance` scope is called by each instance where it stands. One of `host` or
//! `run` scope stands between two barriers of its scope (`vm::hook_barrier`), and between them
//! the first instance of the host to come to it calls it out, for `run` on the host of instance
//! 0 alone: rank 0, but under `--rank-rotate`.

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The commands bound in place of hooks' generic meanings (`--hook`), once a run.
static BOUND: OnceLock<BTreeMap<String, String>> = OnceLock::new();

/// The greatest sequence number of a host or run hook claimed on this host: each instance
/// counts the host and run hooks it passes, every instance the same ones, in lockstep by
/// their barriers, so the first to come to its k-th claims k.
static CLAIMED: Mutex<u64> = Mutex::new(0);

/// `--hook NAME=COMMAND`, each a known hook's name bound once.
pub fn parse(given: &[String]) -> Result<BTreeMap<String, String>> {
    let mut out = BTreeMap::new();
    for g in given {
        let Some((name, cmd)) = g.split_once('=').filter(|(n, c)| !n.is_empty() && !c.trim().is_empty()) else {
            bail!("--hook {}: expected NAME=COMMAND", shown(g));
        };
        if !crate::validate::HOOKS.contains(&name) {
            bail!("--hook {}: no hook `{}`; there are {}", shown(g), shown(name), crate::validate::HOOKS.iter().map(|h| format!("`{h}`")).collect::<Vec<_>>().join(", "));
        }
        if out.insert(name.to_string(), cmd.to_string()).is_some() {
            bail!("--hook {name}: bound twice");
        }
    }
    Ok(out)
}

/// A command, or a `--hook`'s NAME=COMMAND, as a message or a report shows it: its secrets
/// redacted as a capture has a script's (`capture::scrub_text`: by name and pattern).
pub fn shown(cmd: &str) -> String {
    crate::capture::scrub_text(cmd)
}

/// The bindings in the identity the hosts compare over the coordinator: each command as shown,
/// `redacted` where that is not all of it, and the SHA-256 of the command itself. A report or a
/// message takes `public` of it.
pub fn identity(bound: &BTreeMap<String, String>) -> serde_json::Value {
    serde_json::Value::Object(bound.iter().map(|(n, c)| (n.clone(), serde_json::json!({"command": shown(c), "redacted": shown(c) != *c, "sha256": crate::canon::sha256_hex(&serde_json::json!(c))}))).collect())
}

/// `identity`'s value as a report or a message says it: without the SHA-256 of a command shown
/// redacted, against which a short secret could be guessed.
pub fn public(identity: &serde_json::Value) -> serde_json::Value {
    let mut v = identity.clone();
    for h in v.as_object_mut().into_iter().flat_map(|o| o.values_mut()).filter_map(|h| h.as_object_mut()) {
        if h.get("redacted").is_some_and(|r| r == true) {
            h.remove("sha256");
        } else {
            h.remove("redacted");
        }
    }
    v
}

/// The run's directory (`--results`), given to a bound command.
static RUN_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

/// Binds the run's hooks, once, before any instance starts, with the run's directory if any.
pub fn bind(bound: BTreeMap<String, String>, run_dir: Option<std::path::PathBuf>) {
    let _ = BOUND.set(bound);
    if let Some(d) = run_dir {
        let _ = RUN_DIR.set(d);
    }
}

/// Where a callout stands, given to a bound command in its environment.
pub struct Place {
    pub instance: i64,
    pub rank: i64,
}

/// A hook's calls on a host and, merged, over every host: how many, and their time.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct Calls {
    pub calls: u64,
    pub ns: u64,
}

/// Whether this instance calls out a hook of `scope` that is its `seq`-th of a host or run
/// scope: always for an instance's, the first instance of the host to come for a host's, and
/// for the run's that instance on the `first` host alone, instance 0's, which always has one
/// (RC5: on rank 0, which under `--rank-rotate` may have none: nobody called it, in silence).
pub fn claims(scope: crate::ast::HookScope, seq: u64, first: bool) -> bool {
    use crate::ast::HookScope::*;
    match scope {
        Instance => true,
        Run if !first => false,
        _ => {
            let mut c = CLAIMED.lock().unwrap();
            if *c < seq {
                *c = seq;
                true
            } else {
                false
            }
        }
    }
}

/// Calls hook `name` out: its bound command, or its generic meaning. Returns how long it took.
pub fn call(name: &str, place: &Place) -> Result<Duration> {
    let t = Instant::now();
    match BOUND.get().and_then(|b| b.get(name)) {
        Some(cmd) => {
            let mut c = std::process::Command::new("sh");
            c.arg("-c").arg(cmd).env("AEIOU_HOOK", name).env("AEIOU_HOOK_INSTANCE", place.instance.to_string()).env("AEIOU_HOOK_RANK", place.rank.to_string());
            if let Some(d) = RUN_DIR.get() {
                c.env("AEIOU_HOOK_RUN_DIR", d);
            }
            let st = c.status().with_context(|| format!("hook `{name}`: running `{}`", shown(cmd)))?;
            if !st.success() {
                bail!("hook `{name}`: `{}` ended {st}", shown(cmd));
            }
        }
        None => match name {
            "sync" => unsafe { libc::sync() },
            "drop_caches" => {
                crate::cold::drop_caches().with_context(|| format!("hook `{name}`"))?;
            }
            _ => bail!("hook `{name}`: no such hook"),
        },
    }
    Ok(t.elapsed())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::HookScope;

    #[test]
    fn a_binding_names_a_known_hook_once() {
        let b = parse(&["sync=true".into(), "drop_caches=echo x".into()]).unwrap();
        assert_eq!(b["sync"], "true");
        let id = identity(&b);
        assert_eq!(id["sync"]["command"], "true");
        assert_eq!(id["sync"]["sha256"].as_str().unwrap().len(), 64);
        assert_eq!(public(&id)["sync"], serde_json::json!({"command": "true", "sha256": id["sync"]["sha256"]}));
        let id = public(&identity(&parse(&["sync=x http://u:p@h".into()]).unwrap()));
        assert_eq!(id["sync"], serde_json::json!({"command": "x http://u:<redacted>@h", "redacted": true}));
        for (g, want) in [("sync", "expected NAME=COMMAND"), ("=x", "expected NAME=COMMAND"), ("sync= ", "expected NAME=COMMAND"), ("fsync=x", "no hook `fsync`")] {
            let e = format!("{:#}", parse(&[g.into()]).unwrap_err());
            assert!(e.contains(want), "{g}: {e}");
        }
        let e = format!("{:#}", parse(&["sync=a".into(), "sync=b".into()]).unwrap_err());
        assert!(e.contains("bound twice"), "{e}");
    }

    #[test]
    fn the_first_instance_of_a_host_claims_a_host_hook_and_the_first_host_alone_a_run_hook() {
        assert!(claims(HookScope::Instance, 0, false));
        assert!(!claims(HookScope::Run, 1_000_001, false));
        assert!(claims(HookScope::Host, 1_000_001, false));
        assert!(!claims(HookScope::Host, 1_000_001, false));
        assert!(claims(HookScope::Run, 1_000_002, true));
        assert!(!claims(HookScope::Run, 1_000_002, true));
    }

    #[test]
    fn a_generic_hook_calls_and_a_bound_command_fails_the_run_when_it_fails() {
        let p = Place { instance: 2, rank: 0 };
        call("sync", &p).unwrap();
        let e = format!("{:#}", call("bogus", &p).unwrap_err());
        assert!(e.contains("no such hook"), "{e}");
    }
}
