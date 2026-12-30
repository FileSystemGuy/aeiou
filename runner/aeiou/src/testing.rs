//! What the unit tests of the event loops share: a run's state over a directory, a leaked
//! model, and an op, without a run.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::backend::{BackendKind, MmapStats};
use crate::eval::{build_model, Config, Model, Params};
use crate::run::{RunOpts, Shared, Stats};
use crate::vm::{Op, OpKind};

/// A file or directory a test makes, removed when this is dropped: at the test's end and on a failed
/// one's unwind alike (`tests/common`'s `TempDir`, for the unit tests).
pub(crate) struct Gone(PathBuf);

impl Gone {
    pub(crate) fn at(path: &Path) -> Gone {
        Gone(path.to_path_buf())
    }

    /// The directory `name` of this process in the temporary one, made empty.
    pub(crate) fn dir(name: &str) -> Gone {
        let d = std::env::temp_dir().join(format!("aeiou-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Gone(d)
    }
}

impl Drop for Gone {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl std::ops::Deref for Gone {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for Gone {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

/// A failed test's files go with it (RC4: some hundred were left in /tmp by a day's runs).
#[test]
fn a_failed_test_leaves_none_of_its_files() {
    let (dir, file) = (Gone::dir("gone"), std::env::temp_dir().join(format!("aeiou-gone-file-{}", std::process::id())));
    std::fs::write(dir.join("x"), "x").unwrap();
    std::fs::write(&file, "x").unwrap();
    let (at, gone) = (dir.to_path_buf(), Gone::at(&file));
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _held = (dir, gone);
        panic!("the test failed");
    })).is_err());
    assert!(!at.exists() && !file.exists());
}

pub(crate) fn opts(root: &Path, backend: BackendKind) -> RunOpts {
    RunOpts {
        root: root.to_path_buf(),
        endpoints: Default::default(),
        backend,
        s3: crate::backend::S3Api::Blocking,
        buffer_bytes: 1 << 20,
        threads: 1,
        write_compress: 1,
        time_scale: 1.0,
        uring: Default::default(),
        mmap: Default::default(),
        mmap_consume: Default::default(),
        aio_depth: 0,
        clean_namespaces: false,
        expect_fingerprint: None,
        expect_demand: None,
        stale_window_ns: 60_000_000_000,
        expect_dataset_ids: vec![],
        rank: 0,
        ranks: 1,
        rank_rotate: 0,
        max_gap: None,
        require_cold: false,
        drop_caches: false,
        timeline: Default::default(),
    }
}

pub(crate) fn shared(root: &Path, backend: BackendKind) -> Arc<Shared> {
    Arc::new(Shared {
        opts: opts(root, backend),
        coord: Arc::new(crate::coord::Local::new(&[])),
        aborted: Arc::new(AtomicBool::new(false)),
        stats: Mutex::new(Stats::default()),
        actors: Mutex::new(Vec::new()),
        scopes: Default::default(),
        host: "test".into(),
        mapped: None,
        mmap_stats: Arc::new(MmapStats::default()),
        series: None,
        origin: Instant::now(),
        memory: None,
        lane_buffers: Default::default(),
        live: Default::default(),
    })
}

/// The model of an abstract of `replicas` replicas; leaked, as a run's is the process's.
pub(crate) fn model(ast: &str, replicas: i64) -> &'static Model<'static> {
    let loaded: &'static crate::Loaded = Box::leak(Box::new(crate::load_str(ast).unwrap()));
    let cfg: &'static Config = Box::leak(Box::new(Config { seed: 0, replicas, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 }));
    let params: &'static Params = Box::leak(Box::new(Params::new(&loaded.ast, cfg).unwrap()));
    Box::leak(Box::new(build_model(&loaded.ast, cfg, params).unwrap()))
}

pub(crate) fn op(kind: OpKind, path: &str) -> Op<'_> {
    Op { kind, path, path2: None, offset: 0, len: 0, bytes: 0, aux: 0, expect: &[], positioned: false, seed: 0, capped: false, content: None }
}
