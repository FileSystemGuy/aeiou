//! The JSON report of `aeiou run --results PREFIX`, `report.json` in the run's directory
//! (`runner/REFERENCE.md` §12): what the text report prints, for a tool. Format `aeiou_report: 1`.
//!
//! Built after the run and its verdict, outside `elapsed`. Times are integer nanoseconds,
//! sizes bytes; the fingerprint and the hashes are hex strings (a 64-bit fingerprint is
//! not exact as a JSON number). Nothing here is per file: created objects are a count.

use std::path::Path;

use serde_json::{json, Map, Value};

use crate::run::{ActorRecord, LatHist, Report, Stats};
use crate::vm::OpKind;

pub const FORMAT: u64 = 1;

/// The document as it accumulates: the header is known before the gate, the results after
/// the run, the verdict last. `write` is called on success and on failure alike, so a
/// harness never reads the file of an earlier run.
#[derive(Debug, Default)]
pub struct Doc {
    /// The identity and configuration of the run (`header`), once the checks have passed.
    pub header: Map<String, Value>,
    /// This host's report.
    pub host: Option<Value>,
    /// Every host's, merged (rank 0 of several).
    pub merged: Option<Value>,
    /// The fingerprint the verdict is on: this host's alone, or the run's from rank 0.
    pub fingerprint: Option<u64>,
    pub expected_fingerprint: Option<u64>,
    /// The fingerprint covers every host.
    pub whole_run: bool,
    pub started: Option<f64>,
    pub finished: Option<f64>,
    /// With `takes`: every instance's takes, not only their sums.
    pub full_takes: bool,
}

impl Doc {
    pub fn set(&mut self, key: &str, v: Value) {
        self.header.insert(key.into(), v);
    }

    /// The document, with the verdict `error` gives (`None`: the run passed).
    pub fn value(&self, error: Option<&str>) -> Value {
        let mut m = Map::new();
        m.insert("aeiou_report".into(), json!(FORMAT));
        m.insert("runner".into(), json!(env!("CARGO_PKG_VERSION")));
        for (k, v) in &self.header {
            m.insert(k.clone(), v.clone());
        }
        m.insert("started".into(), json!(self.started));
        m.insert("finished".into(), json!(self.finished));
        // `result` is what the verdict is on: the merged report where this host has it,
        // this host's otherwise; `scope` says which
        match (&self.merged, &self.host) {
            (Some(run), host) => {
                m.insert("scope".into(), json!("run"));
                m.insert("result".into(), run.clone());
                if let Some(h) = host {
                    m.insert("this_host".into(), h.clone());
                }
            }
            (None, Some(h)) => {
                m.insert("scope".into(), json!(if self.whole_run_alone() { "run" } else { "host" }));
                m.insert("result".into(), h.clone());
            }
            (None, None) => {
                m.insert("scope".into(), Value::Null);
                m.insert("result".into(), Value::Null);
            }
        }
        if !self.header.is_empty() {
            let id = identity(&self.header, &m["result"], &m["scope"]);
            m.insert("identity".into(), id);
        }
        let hex = |v: Option<u64>| v.map(|f| json!(format!("{f:016x}"))).unwrap_or(Value::Null);
        m.insert(
            "verdict".into(),
            json!({
                "ok": error.is_none(),
                "error": error,
                "fingerprint": hex(self.fingerprint),
                "fingerprint_scope": self.fingerprint.map(|_| if self.whole_run { "run" } else { "host" }),
                "expected_fingerprint": hex(self.expected_fingerprint),
            }),
        );
        Value::Object(m)
    }

    /// One host is the whole run.
    fn whole_run_alone(&self) -> bool {
        self.header.get("ranks").and_then(|v| v.as_i64()) == Some(1)
    }

    pub fn write(&self, path: &Path, error: Option<&str>) -> anyhow::Result<()> {
        let text = serde_json::to_string_pretty(&self.value(error))? + "\n";
        crate::saved::keep(path, text).map_err(|e| anyhow::anyhow!("--results: {}: {e}", path.display()))
    }
}

/// The run's identity in one object (stage 6 of brief item 83 (i), P7 (g)), so a driver checks
/// that its k runs are one point by comparing it alone: the case's workload id, the abstract's
/// hash, the demand the result covers (`demand_scope` which), the seed, the scale, the hosts,
/// and each state root's manifest hash, from the fields the report holds elsewhere.
fn identity(header: &Map<String, Value>, result: &Value, scope: &Value) -> Value {
    let h = |k: &str| header.get(k).cloned().unwrap_or(Value::Null);
    let state: Vec<Value> = header.get("state").and_then(|s| s.as_array()).map_or(Vec::new(), |rows| rows.iter().map(|r| json!({"root": r["root"], "manifest_sha256": r["manifest_sha256"]})).collect());
    json!({
        "workload_id": header.get("case").map_or(Value::Null, |c| c["workload_id"].clone()),
        "abstract_sha256": header.get("abstract").map_or(Value::Null, |a| a["sha256"].clone()),
        "demand": result.get("demand").cloned().unwrap_or(Value::Null),
        "demand_scope": if result.get("demand").is_some() { scope.clone() } else { Value::Null },
        "seed": h("seed"), "replicas": h("replicas"), "tp": h("tp"), "pp": h("pp"), "ranks": h("ranks"),
        "state": state,
    })
}

/// A latency histogram: the moments, the quantiles the text report prints and two more, and
/// the non-empty buckets as `[lower bound ns, count]` (four buckets per octave; a bucket
/// ends where the next bound begins). A quantile is the lower bound of its bucket.
pub fn hist(h: &LatHist) -> Value {
    let buckets: Vec<Value> = h.buckets.iter().enumerate().filter(|(_, n)| **n > 0).map(|(i, n)| json!([LatHist::lower(i), n])).collect();
    json!({
        "count": h.count,
        "sum_ns": h.sum,
        "mean_ns": h.mean(),
        "p50_ns": h.quantile(0.5),
        "p90_ns": h.quantile(0.9),
        "p99_ns": h.quantile(0.99),
        "p999_ns": h.quantile(0.999),
        "max_ns": h.max,
        "buckets": buckets,
    })
}

fn stats(s: &Stats, secs: f64) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("ops".into(), json!(s.ops));
    m.insert("bytes_read".into(), json!(s.bytes_read));
    m.insert("bytes_written".into(), json!(s.bytes_written));
    m.insert(
        "rates".into(),
        json!({
            "ops_per_s": s.ops as f64 / secs,
            "read_bytes_per_s": s.bytes_read as f64 / secs,
            "written_bytes_per_s": s.bytes_written as f64 / secs,
        }),
    );
    let by_kind: Map<String, Value> = OpKind::ALL.iter().filter_map(|k| s.counts.get(k).map(|n| (k.name().to_string(), json!(n)))).collect();
    m.insert("by_kind".into(), Value::Object(by_kind));
    let lat: Map<String, Value> = OpKind::ALL.iter().filter_map(|k| s.lat.get(k).map(|h| (k.name().to_string(), hist(h)))).collect();
    m.insert("latency".into(), Value::Object(lat));
    let phases: Map<String, Value> = s
        .phases
        .iter()
        .map(|(name, p)| {
            let mut v = json!({"ops": p.ops, "bytes_read": p.bytes_read, "bytes_written": p.bytes_written, "io_ns": p.io_ns});
            // its instances' thread time while in it, where each has a thread (A4)
            if let (Some(u), Some(s)) = (p.cpu_user_ns, p.cpu_sys_ns) {
                v["cpu_user_ns"] = json!(u);
                v["cpu_sys_ns"] = json!(s);
            }
            (name.clone(), v)
        })
        .collect();
    m.insert("phases".into(), Value::Object(phases));
    m.insert("compute_ns".into(), json!(s.compute_ns));
    // every step's compute and delay, fixed-size (DESIGN_REVIEW §3.78 point 15)
    m.insert(
        "steps".into(),
        json!({
            "compute": hist(&s.steps.compute),
            "delay": hist(&s.steps.delay),
            "slowest_delays": s.steps.slowest.iter().map(|(ns, t, a, k)| json!({"delay_ns": ns, "template": t, "instance": a, "step": k})).collect::<Vec<_>>(),
        }),
    );
    m.insert("io_ns".into(), json!(s.io_ns));
    // the bytes aeiou made for writes' buffers, outside the ops' times (A4)
    m.insert("fill".into(), json!({"bytes": s.fill_bytes, "ns": s.fill_ns, "each": hist(&s.fill_each)}));
    m.insert("barriers".into(), json!(s.barriers));
    m.insert("barrier_wait_ns".into(), json!(s.barrier_wait_ns));
    m.insert("takes".into(), json!(s.takes));
    m.insert("puts".into(), json!(s.puts));
    m.insert("expected_errors".into(), json!(s.expected_errors));
    m.insert("unreproduced_errors".into(), json!(s.unreproduced_errors));
    m.insert("mapped_short".into(), json!({"reads": s.mapped_short.0, "bytes": s.mapped_short.1}));
    m.insert("threads".into(), json!(s.threads));
    if let Some(t) = timeline(s) {
        m.insert("timeline".into(), t);
    }
    m
}

/// A timeline's spans and its body lanes' lag (brief item 72 (7) step 5), `None` for a run
/// without one: each span name's D (count, sum, nearest-rank p50 and p99, maximum, the worst
/// 5-minute window's p99, and each window by planned start), and the lanes' final L.
fn timeline(s: &Stats) -> Option<Value> {
    if s.spans.is_empty() && s.lane_lag.is_empty() && s.staging.is_empty() && s.lateness.count == 0 && s.evictions.is_empty() && s.tally == crate::vm::Tally::default() {
        return None;
    }
    let staging: Map<String, Value> = s
        .staging
        .iter()
        .map(|(name, r)| {
            let first = r.drops.iter().min_by_key(|d| d.0).map_or(Value::Null, |(at, held)| json!({"at_ns": at, "held_bytes": held}));
            (name.clone(), json!({"capacity_bytes": r.capacity, "peak_bytes": r.peak, "drops": r.drops.len(), "first_drop": first,
                "backlog_peak_writes": r.backlog_peak, "backlog_peak_bytes": r.backlog_bytes_peak}))
        })
        .collect();
    let spans: Map<String, Value> = s
        .spans
        .iter()
        .map(|(name, ds)| {
            let m = crate::exec::summarize(ds);
            let windows: Vec<Value> = m.windows.iter().map(|(w, n, p99)| json!({"window": w, "start_s": w * (crate::exec::WINDOW_NS / 1_000_000_000), "count": n, "p99_ns": p99})).collect();
            // P7 (h): the p99's 95 % upper bound (null below 299 instances), the host's
            // lateness and its share of D, and what each took past its D on the demand clock
            let mut d: Vec<i64> = ds.iter().map(|x| x.1).collect();
            d.sort_unstable();
            let bound = crate::case::bound_of(&d, 99, 95);
            // with nothing judged there is a count and no percentile
            let some = |x: i64| (m.count > 0).then_some(x);
            let waited = s.waited.get(name).and_then(|w| crate::exec::summarize_waited(w)).map(|(n, sum, p50, p99, max)| json!({"count": n, "sum_ns": sum,
                "share": sum as f64 / m.sum.max(1) as f64, "p50_ns": p50, "p99_ns": p99, "max_ns": max}));
            let added = m.added_max.map(|x| json!({"p50_ns": m.added_p50, "p90_ns": m.added_p90, "p99_ns": m.added_p99, "max_ns": x}));
            (name.clone(), json!({"count": m.count, "sum_ns": m.sum, "p50_ns": some(m.p50), "p90_ns": some(m.p90), "p99_ns": some(m.p99), "p99_c95_ns": bound.is_finite().then_some(bound as i64),
                "max_ns": some(m.max), "window_p99_ns": some(m.window_p99), "windows": windows, "late_sum_ns": m.late_sum, "late_share": (m.count > 0).then_some(m.late_share), "waited": waited, "added": added}))
        })
        .collect();
    let mut l = s.lane_lag.clone();
    l.sort_unstable();
    // no lane with a lag: null, never a measured 0 (a timeline of run order has none)
    let at = |q: f64| (!l.is_empty()).then(|| crate::exec::quantile(&l, q));
    let lag = json!({"lanes": l.len(), "p50_ns": at(0.5), "p99_ns": at(0.99), "max_ns": l.last(), "run_order_lanes": s.unlagged_lanes});
    let e = crate::exec::summarize_evictions(&s.evictions);
    let evictions = json!({"batches": e.batches, "duration": {"p50_ns": e.p50, "p99_ns": e.p99, "max_ns": e.max},
        "overage": {"batches": e.late, "max_ns": e.late_max, "sum_ns": e.late_sum}});
    // the walk's tallies, null of a run that stopped before its end
    let walked = |v: Value| if s.stopped { Value::Null } else { v };
    let lag_ceiling = s.lag_ceiling.map_or(Value::Null, |(at, l)| json!({"at_ns": at, "lag_ns": l}));
    Some(json!({"window_s": crate::exec::WINDOW_NS / 1_000_000_000, "groups": spans, "lag": lag, "staging": staging,
        "lateness": hist(&s.lateness), "lateness_p99_max_ns": crate::exec::LATENESS_P99_MAX_NS,
        "lateness_is": "an op's hand-over less its ready, without the making of writes' bytes (fill.each); its p99 is held to lateness_p99_max_ns unless the timeline has a window",
        "lag_ceiling_crossed": lag_ceiling, "certain_failure": s.certain, "stopped": s.stopped,
        "edge_waits": {"ops": s.edge_waits, "sum_ns": s.edge_wait_ns}, "evictions": evictions,
        "recompute": walked(json!({"computes": s.tally.recomputes, "sum_ns": s.tally.recompute_ns})),
        "caches": walked(json!({"at_w": &s.tally.at_w, "at_end": &s.tally.at_end})),
        "counts": walked(json!(&s.tally.counts)), "open": walked(json!(&s.tally.open)),
        "series": s.series.as_ref().map_or(Value::Null, |p| json!({"seconds": p.seconds,
            "peak_read_bytes": {"s": p.read_bytes.0, "bytes": p.read_bytes.1}, "peak_write_bytes": {"s": p.write_bytes.0, "bytes": p.write_bytes.1},
            "peak_ops": {"s": p.ops.0, "ops": p.ops.1}, "peak_live_lanes": {"s": p.live_lanes.0, "lanes": p.live_lanes.1},
            "peak_backlog": {"s": p.backlog.0, "writes": p.backlog.1}, "peak_evict_queued": {"s": p.evict_queued.0, "ops": p.evict_queued.1}}))}))
}

/// The busy fraction of takes whose `compute` (recorded unscaled) was slept `× time_scale`
/// and whose stall is wall-clock: the compute actually slept against the stall, like with like.
/// 0 when neither took any time (`--time-scale 0` with no stall).
pub fn busy(compute_ns: u64, stall_ns: u64, time_scale: f64) -> f64 {
    let compute = compute_ns as f64 * time_scale;
    let total = compute + stall_ns as f64;
    if total > 0.0 { compute / total } else { 0.0 }
}

/// The take table of the text report: stall per take and the busy fraction
/// (compute × time-scale / (compute × time-scale + stall)), over all takes and by take
/// ordinal in at most ten ranges. `compute_ns` stays unscaled, as recorded.
pub fn take_summary(actors: &[ActorRecord], time_scale: f64) -> Value {
    let with: Vec<&ActorRecord> = actors.iter().filter(|a| !a.takes.is_empty()).collect();
    if with.is_empty() {
        return Value::Null;
    }
    let busy = |compute: u64, stall: u64| busy(compute, stall, time_scale);
    let n = with.iter().map(|a| a.takes.len()).max().unwrap_or(0);
    let ranges = n.clamp(1, 10);
    let per = n.div_ceil(ranges);
    let mut all = LatHist::default();
    let mut all_compute = 0u64;
    let mut steps = Vec::new();
    for b in 0..ranges {
        let (lo, hi) = (b * per, ((b + 1) * per).min(n));
        if lo >= hi {
            break;
        }
        let mut h = LatHist::default();
        let mut compute = 0u64;
        for a in &with {
            for t in a.takes.iter().take(hi).skip(lo) {
                h.add(t.stall_ns);
                compute += t.compute_ns;
            }
        }
        steps.push(json!({
            "from": lo,
            "to": hi,
            "takes": h.count,
            "stall_mean_ns": h.mean(),
            "stall_p99_ns": h.quantile(0.99),
            "stall_max_ns": h.max,
            "busy": busy(compute, h.sum),
        }));
        all.merge(&h);
        all_compute += compute;
    }
    json!({
        "per_instance": n,
        "instances": with.len(),
        "takes": all.count,
        "stall_ns": all.sum,
        "compute_ns": all_compute,
        "stall_mean_ns": all.mean(),
        "stall_p99_ns": all.quantile(0.99),
        "stall_max_ns": all.max,
        "busy": busy(all_compute, all.sum),
        "steps": steps,
    })
}

/// One report (a host's or the merged one) as the document's `result`. `full_takes` adds
/// every take of every instance as `[stall_ns, compute_ns]`.
pub fn result(r: &Report, full_takes: bool, nothing: Option<String>) -> anyhow::Result<Value> {
    let secs = r.elapsed.as_secs_f64().max(1e-9);
    let mut m = Map::new();
    m.insert("host".into(), json!(r.host));
    let ranks: Vec<Value> = r.ranks.iter().map(serde_json::to_value).collect::<Result<_, _>>()?;
    m.insert("ranks".into(), Value::Array(ranks));
    let templates: Map<String, Value> = r.templates.iter().map(|(name, n)| (name.clone(), json!(n))).collect();
    m.insert("templates".into(), Value::Object(templates));
    m.insert("elapsed_ns".into(), json!(r.elapsed.as_nanos() as u64));
    m.insert("fingerprint".into(), json!(format!("{:016x}", r.stats.fingerprint)));
    // of a run that stopped, the walk's sums are not known: another host's, or none
    if r.stats.demands > 0 && !r.stats.stopped {
        m.insert("demand".into(), json!(format!("{:016x}", r.stats.demand)));
        m.insert("demand_statements".into(), json!(r.stats.demands));
    }
    m.extend(stats(&r.stats, secs));
    // contract 0.41: the `emit`s and the phases' marks under their `result.` names, and the
    // hooks called out; only where there are any, so no other report changes
    let emitted = crate::run::emitted(r);
    if !emitted.is_empty() {
        m.insert("results".into(), json!(emitted));
    }
    // of several hosts: what puts a host's time on rank 0's clock, and how true that is (RC5)
    if !r.clocks.offset.is_empty() {
        m.insert("clock_offsets_ns".into(), json!(r.clocks.offset));
        m.insert("clock_bounds_ns".into(), json!(r.clocks.bound));
    }
    if !r.stats.hooks.is_empty() {
        m.insert("hooks".into(), json!(r.stats.hooks));
    }
    m.insert("threads_peak".into(), json!(r.threads_peak));
    m.insert("counters".into(), serde_json::to_value(&r.counters)?);
    // every barrier release across hosts, rank 0's sending to a host's receipt (A4)
    m.insert("barrier_release".into(), r.barrier_release.as_ref().map_or(Value::Null, hist));
    if r.barrier_early > 0 {
        m.insert("barrier_release_early".into(), json!(r.barrier_early));
    }
    m.insert("io_uring".into(), serde_json::to_value(&r.uring)?);
    m.insert("libaio".into(), serde_json::to_value(&r.aio)?);
    m.insert("mmap".into(), serde_json::to_value(&r.mmap)?);
    m.insert("cold".into(), serde_json::to_value(&r.cold)?);
    m.insert("object".into(), r.object.as_ref().map_or(Value::Null, |o| json!({"retries": o.total(), "retries_by_cause": o.retries})));
    let departures: Map<String, Value> = r.departure_releases.iter().map(|(scope, n)| (scope.clone(), json!(n))).collect();
    m.insert("departure_releases".into(), Value::Object(departures));
    m.insert("take_summary".into(), take_summary(&r.actors, r.time_scale));
    let instances: Vec<Value> = r
        .actors
        .iter()
        .map(|a| {
            let mut i = json!({
                "template": a.template,
                "actor": a.actor,
                "elapsed_ns": a.elapsed.as_nanos() as u64,
                "takes": a.takes.len(),
                "stall_ns": a.takes.iter().map(|t| t.stall_ns).sum::<u64>(),
                "compute_ns": a.takes.iter().map(|t| t.compute_ns).sum::<u64>(),
            });
            if full_takes {
                i["take_records"] = a.takes.iter().map(|t| json!([t.stall_ns, t.compute_ns])).collect();
            }
            i
        })
        .collect();
    m.insert("instances".into(), Value::Array(instances));
    let warnings: Vec<String> = nothing.into_iter().chain(crate::run::warnings(r)).collect();
    m.insert("warnings".into(), json!(warnings));
    Ok(Value::Object(m))
}
