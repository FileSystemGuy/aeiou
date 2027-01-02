//! Object-store request logs read as traces (`DESIGN_REVIEW.md` §3.88 step 5, §3.89). An strace
//! never shows an application's object requests (TLS, or another process), but the store's own
//! log does: one line per request with its time, client, operation, bucket, key, bytes, status,
//! and duration. Each request becomes the calls the runner's object engine issues for it
//! (`runner/REFERENCE.md` §16), through the exporter of `export.rs`, so the trace file, the
//! metrics, and the runner's `trace` node take it unchanged: a GET is an open, one read (at the
//! answer's `Content-Range`, else the `Range` asked for, when the log has either), and a close; a PUT an open that creates, one write, and
//! a close; a HEAD a stat; a DELETE an unlink; a listing an open of the prefix (of the directory a
//! prefix not ending in `/` filters, noted), a readdir, and a close, its later pages counted
//! and exporting nothing, since the engine's readdir lists every page (a listing without a
//! delimiter, every key below the prefix, is noted: the engine lists one level); a multipart upload an open at its start, a write per part at its place in the object
//! (after the parts numbered below it), and a close at its completion (a failed completion or
//! abort a failed close; an abort or an upload never completed a close with a note, removing
//! nothing). A GET or HEAD answered 304 Not
//! Modified is a stat that succeeded: the client's copy was current and nothing was read. A lane is a client host in a store's log, which knows no thread. The root is
//! `BUCKET[/PREFIX]`; keys outside it are left out and counted.
//!
//! Three formats, told apart by the first line: the capture's own requests (`requests.jsonl`,
//! `requests.rs`: each named as the S3 REST API names it, its lane the client thread, its end
//! the response's head), MinIO's audit log (JSON lines with an `api`
//! object; `time` taken as when the response completed, so the request starts
//! `timeToResponse` earlier; the response's `Content-Range` gives a GET's offset, a suffix
//! range's and a part GET's included, else the request's `Range` from a start, a suffix range,
//! a part GET, or several ranges without it read from 0 with a note; a PUT's bytes its
//! `X-Amz-Decoded-Content-Length`, an aws-chunked `rx` counting the framing; a replicated or
//! internal request exported and noted) and Amazon S3's server
//! access log (space-delimited, to the second, no Range, so a GET that sent fewer bytes than
//! the object holds is read from 0 and counted under `ranges_unknown`). Ceph's RGW ops log and
//! a lab proxy's log are not read yet (`PROJECT_BRIEF.md` item 49). A log is read in the order
//! of its lines; records whose own times go back are counted, with the largest step back.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::{BufRead, Write};

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use crate::export::{self, Event, Exporter, Opener, Summary};
use crate::strace::{for_each_line, Seen, When};

pub const FORMATS: [&str; 3] = ["minio-audit", "s3-access", "aeiou-requests"];

const GET: [&str; 2] = ["GetObject", "REST.GET.OBJECT"];
const PUT: [&str; 2] = ["PutObject", "REST.PUT.OBJECT"];
const HEAD: [&str; 2] = ["HeadObject", "REST.HEAD.OBJECT"];
const DELETE: [&str; 2] = ["DeleteObject", "REST.DELETE.OBJECT"];
const LIST: [&str; 4] = ["ListObjectsV2", "ListObjectsV1", "ListObjects", "REST.GET.BUCKET"];
const MP_NEW: [&str; 2] = ["NewMultipartUpload", "REST.POST.UPLOADS"];
const MP_PART: [&str; 2] = ["PutObjectPart", "REST.PUT.PART"];
const MP_COPY: [&str; 2] = ["CopyObjectPart", "REST.COPY.PART"];
const COPY: [&str; 2] = ["CopyObject", "REST.COPY.OBJECT"];
const MP_DONE: [&str; 2] = ["CompleteMultipartUpload", "REST.POST.UPLOAD"];
const MP_ABORT: [&str; 2] = ["AbortMultipartUpload", "REST.DELETE.UPLOAD"];
/// The notes of the requests on directory markers, left out, and on objects of bytes whose keys end
/// in `/`, which a replay names without it.
pub const MARKERS_LEFT_OUT: &str = "directory_markers_left_out";
pub const KEYS_END_IN_SLASH: &str = "keys_end_in_slash";
/// The note of the parts of an upload that the store refused, left out.
pub const PARTS_REFUSED: &str = "multipart_parts_refused";
/// The note of the uploads with a part the store copied itself (UploadPartCopy), left out whole.
pub const COPIES_LEFT_OUT: &str = "multipart_copies_left_out";
/// The notes of the requests that began before an earlier one of their lane had ended, and of the most
/// at once, of those the log shows so (`in_flight`).
pub const OVERLAPPING: &str = "requests_overlapping";
pub const IN_FLIGHT: &str = "requests_in_flight_most";
/// The note of how many hosts, or MinIO deployments, the requests under the root went to, where several.
pub const STORES: &str = "stores_or_their_hosts";
/// The note of the GETs whose client closed the connection before the whole answer came: each has
/// the bytes that came.
const CLOSED_EARLY: &str = "gets_closed_early";
const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

fn errno(status: i64) -> &'static str {
    match status {
        404 => "ENOENT",
        403 => "EACCES",
        409 | 412 => "EEXIST",
        _ => "EIO",
    }
}

fn all_digits(s: &str, n: usize) -> bool {
    s.len() == n && s.bytes().all(|c| c.is_ascii_digit())
}

/// The S3 access log's first fields: `[0-9a-f]{64} \S+ [dd/Mon/yyyy:hh:mm:ss +zzzz] `.
fn s3_first(s: &str) -> bool {
    let Some((owner, rest)) = s.split_once(' ') else { return false };
    if owner.len() != 64 || !owner.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
        return false;
    }
    let Some((bucket, rest)) = rest.split_once(' ') else { return false };
    if bucket.is_empty() || !rest.starts_with('[') {
        return false;
    }
    let Some(end) = rest.find(']') else { return false };
    rest[end + 1..].starts_with(' ') && access_seconds(&rest[1..end]).is_some()
}

/// The log format of a first line, or `None` when it is not an object log.
pub fn source_of(first: &str) -> Option<&'static str> {
    let s = first.trim();
    if s.starts_with("{\"aeiou_requests\"") {
        return Some("aeiou-requests");
    }
    if s.starts_with('{') && s.contains("\"api\"") {
        let doc: Value = serde_json::from_str(s).ok()?;
        return doc.get("api").filter(|a| a.is_object()).map(|_| "minio-audit");
    }
    s3_first(s).then_some("s3-access")
}

/// Days from 1970-01-01 to a civil date (Howard Hinnant's algorithm).
pub(crate) fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

fn timegm(y: i64, mo: i64, d: i64, h: i64, mi: i64, s: i64) -> i64 {
    days_from_civil(y, mo, d) * 86400 + h * 3600 + mi * 60 + s
}

/// Seconds since the epoch of an RFC 3339 time, nanoseconds kept, or `None`.
pub fn iso_seconds(text: &str) -> Option<f64> {
    let t = text.trim();
    let b = t.as_bytes();
    if !t.is_ascii() || b.len() < 19 || !all_digits(&t[0..4], 4) || b[4] != b'-' || !all_digits(&t[5..7], 2) || b[7] != b'-' || !all_digits(&t[8..10], 2) {
        return None;
    }
    if !(b[10] == b'T' || b[10] == b' ') || !all_digits(&t[11..13], 2) || b[13] != b':' || !all_digits(&t[14..16], 2) || b[16] != b':' || !all_digits(&t[17..19], 2) {
        return None;
    }
    let num = |a: usize, z: usize| t[a..z].parse::<i64>().unwrap();
    let mut out = timegm(num(0, 4), num(5, 7), num(8, 10), num(11, 13), num(14, 16), num(17, 19)) as f64;
    let mut rest = &t[19..];
    if let Some(r) = rest.strip_prefix('.') {
        let k = r.bytes().position(|c| !c.is_ascii_digit()).unwrap_or(r.len());
        if k == 0 {
            return None;
        }
        let frac = &r[..k.min(9)];
        out += format!("{frac:0<9}").parse::<i64>().unwrap() as f64 / 1e9;
        rest = &r[k..];
    }
    match rest {
        "" | "Z" => {}
        tz => {
            let sign = match tz.as_bytes()[0] {
                b'+' => 1,
                b'-' => -1,
                _ => return None,
            };
            let z = &tz[1..];
            let (hh, mm) = if z.len() == 4 && all_digits(z, 4) {
                (&z[0..2], &z[2..4])
            } else if z.len() == 5 && z.as_bytes()[2] == b':' && all_digits(&z[0..2], 2) && all_digits(&z[3..5], 2) {
                (&z[0..2], &z[3..5])
            } else {
                return None;
            };
            out -= (sign * (hh.parse::<i64>().unwrap() * 3600 + mm.parse::<i64>().unwrap() * 60)) as f64;
        }
    }
    Some(out)
}

/// Seconds since the epoch of an access log's `06/Feb/2019:00:00:38 +0000`.
pub fn access_seconds(text: &str) -> Option<f64> {
    let t = text.trim();
    let b = t.as_bytes();
    if !t.is_ascii() || b.len() != 26 || b[2] != b'/' || b[6] != b'/' || b[11] != b':' || b[14] != b':' || b[17] != b':' || b[20] != b' ' {
        return None;
    }
    let ok = all_digits(&t[0..2], 2) && all_digits(&t[7..11], 4) && all_digits(&t[12..14], 2) && all_digits(&t[15..17], 2) && all_digits(&t[18..20], 2) && all_digits(&t[22..26], 4);
    let mon = MONTHS.iter().position(|m| *m == &t[3..6])? as i64 + 1;
    if !ok || !(b[21] == b'+' || b[21] == b'-') {
        return None;
    }
    let n = |a: usize, z: usize| t[a..z].parse::<i64>().unwrap();
    let base = timegm(n(7, 11), mon, n(0, 2), n(12, 14), n(15, 17), n(18, 20));
    let sign = if b[21] == b'+' { 1 } else { -1 };
    Some((base - sign * (n(22, 24) * 3600 + n(24, 26) * 60)) as f64)
}

/// One request, whatever the log: what the converter needs of it.
#[derive(Debug, Clone, Default)]
struct Request {
    op: String,
    bucket: String,
    key: String,
    status: i64,
    rx: i64,
    tx: i64,
    size: Option<i64>,
    start: Option<f64>,
    end: Option<f64>,
    host: String,
    /// What tells its store from another, where the log does: the host asked, or MinIO's deployment.
    store: String,
    offset: Option<i64>,
    length: Option<i64>,
    prefix: Option<String>,
    /// A multipart request's upload id and part number (the query's `uploadId`, `partNumber`).
    upload: Option<String>,
    part: Option<i64>,
    /// The note of a GET the log asked for a range of and did not say where (S-30).
    unplaced: Option<&'static str>,
    /// Its bytes are not in the log: a body of no stated length, or a head cut before it.
    unsized_body: bool,
    /// A listing's later page (a continuation token or a marker) and its delimiter (S-33).
    continued: bool,
    delimiter: Option<String>,
    /// The record's own time (MinIO's the response's end, S3's the request's arrival), to tell
    /// a log whose times go back; whether the log gave a duration; and the note of a request
    /// not the application's (S-35).
    logged: Option<f64>,
    timed: bool,
    foreign: Option<String>,
}

/// A Go duration (`1.5ms`, `80939ns`, `1m2.5s`) in seconds.
fn go_duration(s: &str) -> Option<f64> {
    let mut rest = s.trim();
    let mut total = 0.0;
    if rest.is_empty() {
        return None;
    }
    while !rest.is_empty() {
        let n = rest.find(|c: char| !(c.is_ascii_digit() || c == '.')).filter(|n| *n > 0)?;
        let v: f64 = rest[..n].parse().ok()?;
        rest = &rest[n..];
        let u = rest.find(|c: char| c.is_ascii_digit() || c == '.').unwrap_or(rest.len());
        total += v * match &rest[..u] {
            "ns" => 1e-9,
            "us" | "\u{b5}s" | "\u{3bc}s" => 1e-6,
            "ms" => 1e-3,
            "s" => 1.0,
            "m" => 60.0,
            "h" => 3600.0,
            _ => return None,
        };
        rest = &rest[u..];
    }
    Some(total)
}

/// Python's `int(v)` with a default: a number (truncated), a numeric string, a bool.
fn int_of(v: Option<&Value>, default: i64) -> i64 {
    match v {
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().map(|f| f.trunc() as i64)).unwrap_or(default),
        Some(Value::String(s)) => s.trim().parse().unwrap_or(default),
        Some(Value::Bool(b)) => i64::from(*b),
        _ => default,
    }
}

fn int_text(s: &str) -> i64 {
    s.trim().parse().unwrap_or(0)
}

/// Where a GET read: the answer's `Content-Range` ("bytes a-b/total") places any range, a
/// suffix and a part GET's included (S-30); without it, only a `Range` from a start is placed,
/// and the note says why another was not.
fn place(answer: Option<&str>, range: Option<&str>, part: Option<i64>) -> (Option<i64>, Option<i64>, Option<&'static str>) {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit());
    // the bytes `a-z` is, when its end fits and it is a range
    let span = |a: &str, z: &str| z.parse::<i64>().ok()?.checked_add(1)?.checked_sub(a.parse().ok()?).filter(|n| *n > 0);
    if let Some((a, z)) = answer.and_then(|c| c.trim().strip_prefix("bytes ")).and_then(|c| c.split('/').next()?.split_once('-')).filter(|(a, z)| digits(a) && digits(z)) {
        if let (Ok(o), Some(n)) = (a.parse(), span(a, z)) {
            return (Some(o), Some(n), None);
        }
    }
    if let Some(r) = range.and_then(|r| r.trim().strip_prefix("bytes=")) {
        return match r.split_once('-') {
            _ if r.contains(',') => (None, None, Some("ranges_multiple")),
            Some(("", _)) => (None, None, Some("ranges_suffix_unknown")),
            // an end before the start makes it no range (RFC 9110, 14.1.1), and the whole is sent
            Some((a, z)) if digits(a) && (z.is_empty() || digits(z) && z.parse::<u128>().map_or(true, |z| a.parse().is_ok_and(|a: u128| a <= z))) => match a.parse::<i64>() {
                // an end past the largest offset (`0-9223372036854775807`) asks for all there is
                Ok(o) => (Some(o), span(a, z), None),
                Err(_) => (None, None, None),
            },
            _ => (None, None, None),
        };
    }
    (None, None, part.map(|_| "ranges_part_unknown"))
}

/// The total of a `Content-Range` ("bytes a-b/total"), when it says.
fn range_total(c: &str) -> Option<i64> {
    c.rsplit_once('/').and_then(|(_, t)| t.trim().parse().ok())
}

/// The bucket and the key a request names by its host and its path: the bucket is the host's first label
/// under an `s3.` host or a zone's of S3 Express (virtual-hosted style), else the path's first segment.
fn named_by(host: &str, path: &str) -> (String, String) {
    let name = host.rsplit_once(':').map_or(host, |(h, p)| if p.bytes().all(|c| c.is_ascii_digit()) { h } else { host });
    let virtual_bucket = name.split_once('.').filter(|(b, rest)| !b.is_empty() && *b != "s3" && ["s3.", "s3-", "s3express-"].iter().any(|s| rest.starts_with(s))).map(|(b, _)| b.to_string());
    let path = path.trim_start_matches('/');
    match virtual_bucket {
        Some(b) => (b, path.to_string()),
        None => path.split_once('/').map_or((path.to_string(), String::new()), |(b, k)| (b.to_string(), k.to_string())),
    }
}

/// The store a request names by its host: without the bucket of a virtual-hosted one and a default port, and
/// one for every host of Amazon S3, whose buckets' names are its own alone.
fn store_of(host: &str) -> String {
    let host = host.to_ascii_lowercase();
    let host = host.strip_suffix(":80").or(host.strip_suffix(":443")).unwrap_or(&host);
    if host.ends_with(".amazonaws.com") || host.ends_with(".amazonaws.com.cn") {
        return "Amazon S3".into();
    }
    host.split_once('.').filter(|(b, rest)| !b.is_empty() && *b != "s3" && (rest.starts_with("s3.") || rest.starts_with("s3-"))).map_or(host, |(_, rest)| rest).to_string()
}

/// A request of the capture's library (`requests.jsonl`, `requests.rs`), as the S3 REST API
/// names it from its method, path, query, and headers; `None` for one never answered. The
/// bucket is the path's first segment, or the host's first label under an `s3.` host
/// (virtual-hosted style); the lane is the client's process and thread.
fn library_request(doc: &Value, no: usize) -> Result<Option<Request>> {
    let method = doc["method"].as_str().ok_or_else(|| anyhow!("line {no}: no method"))?;
    let target = doc["target"].as_str().ok_or_else(|| anyhow!("line {no}: no target"))?;
    // a capture before 2026-12-29 took a `100 Continue` for the answer, which it then lacks
    let Some(status) = doc["status"].as_i64().filter(|s| !crate::requests::informational(*s)) else { return Ok(None) };
    let req = |k: &str| doc["request"].get(k).and_then(Value::as_str);
    let resp = |k: &str| doc["response"].get(k).and_then(Value::as_str);
    // to a proxy a client names the store in the target itself (`http://HOST/b/k`)
    let named = target.split_once("://").filter(|(s, _)| !s.is_empty() && s.bytes().all(|c| c.is_ascii_alphanumeric() || b"+-.".contains(&c)));
    let (authority, target) = named.map_or(("", target), |(_, r)| r.split_at(r.find(['/', '?']).unwrap_or(r.len())));
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    // the API's name some SDKs add to every target (`x-id=DeleteObject`) asks for nothing
    let query = &query.split('&').filter(|p| p.split('=').next() != Some("x-id")).collect::<Vec<_>>().join("&");
    let path = unquote(path.split('#').next().unwrap_or(""), false);
    let host = if authority.is_empty() { req("host").unwrap_or("") } else { authority };
    let (bucket, key) = named_by(host, &path);
    let has = |k: &str| query.split('&').any(|p| p.split('=').next() == Some(k));
    let listing = ["list-type", "prefix", "delimiter", "marker", "continuation-token", "max-keys", "start-after", "encoding-type"];
    let object_subresources = ["acl", "tagging", "attributes", "retention", "legal-hold", "torrent", "restore", "select", "renameObject"];
    let other = || format!("{method}?{}", query.split('&').filter_map(|p| p.split('=').next()).filter(|k| !k.is_empty()).collect::<Vec<_>>().join("&"));
    let op = match (method, key.is_empty()) {
        ("GET", true) if has("uploads") => "ListMultipartUploads".to_string(),
        ("GET", true) if query.is_empty() || listing.iter().any(|k| has(k)) => if has("list-type") { "ListObjectsV2" } else { "ListObjects" }.to_string(),
        ("GET", false) if has("uploadId") => "ListParts".to_string(),
        ("GET", false) if !object_subresources.iter().any(|k| has(k)) => "GetObject".to_string(),
        ("HEAD", true) => "HeadBucket".to_string(),
        ("HEAD", false) => "HeadObject".to_string(),
        ("PUT", true) if query.is_empty() => "MakeBucket".to_string(),
        ("PUT", false) if has("partNumber") && has("uploadId") => if req("x-amz-copy-source").is_some() { "CopyObjectPart" } else { "PutObjectPart" }.to_string(),
        ("PUT", false) if req("x-amz-copy-source").is_some() => "CopyObject".to_string(),
        ("PUT", false) if !object_subresources.iter().any(|k| has(k)) => "PutObject".to_string(),
        ("POST", false) if has("uploads") => "NewMultipartUpload".to_string(),
        ("POST", false) if has("uploadId") => "CompleteMultipartUpload".to_string(),
        ("POST", true) if has("delete") => "DeleteMultipleObjects".to_string(),
        ("DELETE", false) if has("uploadId") => "AbortMultipartUpload".to_string(),
        ("DELETE", true) => "DeleteBucket".to_string(),
        ("DELETE", false) if query.is_empty() => "DeleteObject".to_string(),
        _ => other(),
    };
    let int = |v: Option<&str>| v.and_then(|v| v.trim().parse::<i64>().ok());
    let part = query_value(query, "partNumber").and_then(|v| v.parse().ok()).filter(|n: &i64| *n > 0);
    let (offset, mut length, mut unplaced) = place(resp("content-range"), req("range"), part);
    let size = resp("content-range").and_then(range_total).or_else(|| if status == 200 && (op == "GetObject" || op == "HeadObject") { int(resp("content-length")) } else { None });
    let start = doc["start"].as_f64();
    let end = doc["end"].as_f64();
    let sent = int(req("x-amz-decoded-content-length")).or(int(req("content-length")));
    // a range answered in chunks has its length where the range says
    let mut got = int(resp("content-length")).or(resp("content-range").and(length));
    if let Some(n) = doc["received"].as_i64().filter(|_| op == "GetObject") {
        // the client closed the connection before the rest came
        (got, length) = (Some(n), length.map(|l| l.min(n)));
        unplaced = unplaced.or((200..300).contains(&status).then_some(CLOSED_EARLY));
    }
    let unsized_body = match op.as_str() {
        "PutObject" | "PutObjectPart" => sent.is_none() && (req("transfer-encoding").is_some() || doc["truncated"] == true),
        "GetObject" => got.is_none() && status != 204,
        _ => false,
    };
    Ok(Some(Request {
        store: store_of(host),
        bucket,
        key,
        status,
        rx: if op == "PutObject" || op == "PutObjectPart" { sent.unwrap_or(0) } else { 0 },
        tx: if method == "HEAD" { 0 } else { got.unwrap_or(0) },
        size,
        start,
        end,
        host: match doc["process"].as_u64() {
            Some(n) => format!("{}/{}/{n}", doc["pid"], doc["tid"]),
            None => format!("{}/{}", doc["pid"], doc["tid"]),
        },
        offset,
        length,
        prefix: query_value(query, "prefix"),
        upload: query_value(query, "uploadId"),
        part,
        unplaced,
        unsized_body,
        continued: ["continuation-token", "marker"].iter().any(|k| query_value(query, k).is_some()),
        delimiter: query_value(query, "delimiter"),
        logged: start,
        timed: end.is_some(),
        foreign: None,
        op,
    }))
}

fn minio_request(doc: &Value, no: usize) -> Result<Request> {
    let api = doc.get("api").filter(|a| a.is_object()).ok_or_else(|| anyhow!("line {no}: no api.name"))?;
    // MinIO names none for a request it answered before it knew which (a bucket's name it cannot
    // have, pyarrow's probe `/$extremelyunlikelytoexist$`): one no call is behind, by this name
    let unnamed = || api.get("statusCode").map(|_| "unnamed");
    let name = api.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()).or_else(unnamed).ok_or_else(|| anyhow!("line {no}: no api.name"))?;
    let end = doc.get("time").and_then(Value::as_str).and_then(iso_seconds);
    // an older MinIO gives the duration only as a Go duration (S-35)
    let took = match api.get("timeToResponseInNS") {
        Some(v) => Some(int_of(Some(v), 0) as f64 / 1e9),
        None => api.get("timeToResponse").and_then(Value::as_str).and_then(go_duration),
    };
    let start = end.map(|e| e - took.unwrap_or(0.0));
    let header = |k: &str| doc.get("requestHeader").and_then(|h| h.get(k)).and_then(Value::as_str);
    let foreign = match doc.get("trigger").and_then(Value::as_str).unwrap_or("") {
        "" | "incoming" if header("X-Minio-Source-Replication-Request").is_some() => Some("requests_replicated".to_string()),
        "" | "incoming" => None,
        t => Some(format!("requests_internal:{t}")),
    };
    let q = doc.get("requestQuery");
    let part = q.and_then(|q| q.get("partNumber")).map(|v| int_of(Some(v), 0)).filter(|n| *n > 0);
    let answer = doc.get("responseHeader").and_then(|h| h.get("Content-Range")).and_then(Value::as_str);
    let (offset, length, unplaced) = place(answer, doc.get("requestHeader").and_then(|h| h.get("Range")).and_then(Value::as_str), part);
    let text = |v: Option<&Value>| v.and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
    let host = match doc.get("remotehost") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        Some(Value::Number(n)) if n.as_f64() != Some(0.0) => n.to_string(),
        _ => "?".into(),
    };
    let (mut bucket, mut key) = (text(api.get("bucket")).unwrap_or_default(), text(api.get("object")).unwrap_or_default());
    // of a copy MinIO names the object read there, and the one made in the request's path alone
    if let (true, Some(path)) = (name == MP_COPY[0] || name == COPY[0], text(doc.get("requestPath"))) {
        (bucket, key) = named_by(doc.get("requestHost").and_then(Value::as_str).unwrap_or(""), &path);
    }
    Ok(Request {
        op: name.to_string(),
        store: text(doc.get("deploymentid")).unwrap_or_default(),
        bucket,
        key,
        status: int_of(api.get("statusCode"), 0),
        // an aws-chunked body's rx counts its framing; the object's bytes are the header's (S-35)
        rx: header("X-Amz-Decoded-Content-Length").and_then(|v| v.trim().parse().ok()).unwrap_or_else(|| int_of(api.get("rx"), 0)),
        tx: int_of(api.get("tx"), 0),
        size: if HEAD.contains(&name) { doc.get("responseHeader").and_then(|h| h.get("Content-Length")).map(|v| int_of(Some(v), 0)) } else { None },
        start,
        end,
        host,
        offset,
        length,
        prefix: q.and_then(|q| q.get("prefix")).and_then(Value::as_str).map(str::to_string),
        upload: text(q.and_then(|q| q.get("uploadId"))),
        part,
        unplaced,
        unsized_body: false,
        continued: ["continuation-token", "marker"].iter().any(|k| text(q.and_then(|q| q.get(*k))).is_some()),
        delimiter: text(q.and_then(|q| q.get("delimiter"))),
        logged: end,
        timed: took.is_some(),
        foreign,
    })
}

/// `urllib.parse.unquote` (and `unquote_plus` when `plus`).
fn unquote(s: &str, plus: bool) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        // the two after a `%`, when they are not the middle of a longer character
        if let Some(h) = s.get(i + 1..i + 3).filter(|h| b[i] == b'%' && h.bytes().all(|c| c.is_ascii_hexdigit())) {
            out.push(u8::from_str_radix(h, 16).unwrap());
            i += 3;
            continue;
        }
        out.push(if plus && b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The first value of `key` in a query string, blank values dropped (`parse_qs`).
fn query_value(q: &str, key: &str) -> Option<String> {
    for part in q.split('&') {
        // a parameter with no value (`fetch-owner`) is none of these, and hides none after it
        let Some((k, v)) = part.split_once('=') else { continue };
        if unquote(k, true) == key && !v.is_empty() {
            return Some(unquote(v, true));
        }
    }
    None
}

/// A record of the S3 access log: fields one space apart, the time in brackets, the request
/// line in quotes, and `-` for any field "unknown or unavailable, or [...] not applicable to this
/// request" (Amazon S3 User Guide, "Amazon S3 server access log format"), the request line of
/// work the store did itself among them (its example is a checksum job's).
fn s3_request(line: &str, no: usize) -> Result<Request> {
    let bad = || anyhow!("line {no}: not an S3 server access log record");
    let mut rest = line;
    let mut fields: Vec<&str> = Vec::with_capacity(15);
    for i in 0..15 {
        let (f, r) = match i {
            2 => {
                let r = rest.strip_prefix('[').ok_or_else(bad)?;
                let e = r.find(']').ok_or_else(bad)?;
                if e == 0 {
                    return Err(bad());
                }
                (&r[..e], &r[e + 1..])
            }
            8 if rest.starts_with('"') => {
                // the quotes a client's request line holds are not escaped: it ends at the one
                // the status follows
                let r = &rest[1..];
                let status = |s: &str| s.strip_prefix(' ').and_then(|s| s.split_once(' ')).is_some_and(|(s, _)| s == "-" || all_digits(s, 3));
                let e = r.match_indices('"').map(|(e, _)| e).find(|e| status(&r[e + 1..])).ok_or_else(bad)?;
                (&r[..e], &r[e + 1..])
            }
            _ => {
                let e = rest.find(char::is_whitespace).ok_or_else(bad)?;
                if e == 0 {
                    return Err(bad());
                }
                (&rest[..e], &rest[e..])
            }
        };
        fields.push(f);
        rest = r.strip_prefix(' ').ok_or_else(bad)?;
    }
    let (bucket, when, ip, op, key, uri, status, sent, size, total) = (fields[1], fields[2], fields[3], fields[6], fields[7], fields[8], fields[9], fields[11], fields[12], fields[13]);
    let start = access_seconds(when);
    let end = match start {
        Some(s) if total != "-" => Some(s + int_text(total) as f64 / 1000.0),
        s => s,
    };
    let target = if uri.contains(' ') { uri.split(' ').nth(1).unwrap_or("") } else { uri };
    let key = s3_key(op, bucket, key, target.split(['?', '#']).next().unwrap_or(""));
    let query = target.split_once('?').map(|(_, q)| q.split('#').next().unwrap_or("")).unwrap_or("");
    let sent_n = if sent != "-" { int_text(sent) } else { 0 };
    let size_n = if size != "-" { Some(int_text(size)) } else { None };
    let rx = if PUT.contains(&op) || MP_PART.contains(&op) { size_n.filter(|n| *n != 0).unwrap_or(0) } else { 0 };
    Ok(Request {
        op: op.to_string(),
        bucket: bucket.to_string(),
        key,
        status: int_text(status),
        rx,
        tx: sent_n,
        size: size_n,
        start,
        end,
        host: ip.to_string(),
        // a bucket's name is one bucket's in all of Amazon S3
        store: String::new(),
        offset: None,
        length: None,
        prefix: query_value(query, "prefix"),
        upload: query_value(query, "uploadId"),
        part: query_value(query, "partNumber").and_then(|v| v.parse().ok()).filter(|n: &i64| *n > 0),
        unplaced: None,
        unsized_body: false,
        continued: ["continuation-token", "marker"].iter().any(|k| query_value(query, k).is_some()),
        delimiter: query_value(query, "delimiter"),
        logged: start,
        timed: true,
        foreign: (uri == "-").then(|| "requests_without_request_line".to_string()),
    })
}

/// The key an access log's record names. Its key field is encoded twice, and once for what the store
/// did itself and a multi-object delete's keys (Yelp, "S3 server access logs at scale", 2025; the
/// format's own page does not say), so the request line, which is the client's and encoded once, tells
/// which, by either host style (`path`, its target's: `/BUCKET/KEY` or `/KEY`). Where it names
/// another (a copy's source, a multi-object delete's `/`) or there is none, the operation does.
fn s3_key(op: &str, bucket: &str, field: &str, path: &str) -> String {
    let bare = |s: &str| s.trim_start_matches('/').to_string();
    let once = unquote(field, false);
    let (once, twice) = (bare(&once), bare(&unquote(&once, false)));
    let path = bare(&unquote(path, false));
    let names = |k: &str| path == k || path.strip_prefix(bucket).and_then(|p| p.strip_prefix('/')).is_some_and(|p| bare(p) == k);
    let own = op.starts_with("BATCH.") || op.starts_with("S3.");
    match (names(&twice), names(&once)) {
        (false, false) if field == "-" => String::new(),
        (false, true) => once,
        (false, false) if own => once,
        // the part is its upload's, whatever it was copied from
        (false, false) if op == MP_COPY[1] && !path.is_empty() => path.strip_prefix(bucket).and_then(|p| p.strip_prefix('/')).map_or(path.clone(), bare),
        _ => twice,
    }
}

/// Whether a request is an anchor of `aeiou-trace capture`'s own (`requests::anchor`), a `HEAD` of
/// `aeiou-anchor-ID-start` or `-end` under the endpoint's path, whatever the store answered.
fn is_anchor(r: &Request) -> bool {
    let name = r.key.rsplit('/').next().unwrap_or("");
    HEAD.contains(&r.op.as_str()) && name.starts_with("aeiou-anchor-") && (name.ends_with("-start") || name.ends_with("-end"))
}

fn under(path: &str, root: &str) -> bool {
    path == root || path.starts_with(&format!("{root}/"))
}

/// Whether `rest`, what follows the root (nothing, or `/` and the key below it), names no path
/// there: one with a `..` or a NUL, or that begins with a second `/`.
fn no_path(rest: &str) -> bool {
    rest.starts_with("//") || rest.contains('\0') || rest.split('/').any(|c| c == "..")
}

/// A multipart upload begun: its order among them, its open, its client's lane, and the
/// numbers of the parts that succeeded, in the order they came.
struct Upload {
    seq: u64,
    oid: usize,
    tid: i64,
    parts: Vec<i64>,
}

impl Upload {
    /// Each part after the one numbered below it, none twice: what an upload written in order
    /// from 0 can replay (V18 on an object store).
    fn in_order(&self) -> bool {
        self.parts.windows(2).all(|w| w[0] < w[1])
    }
}

/// The key in `bound` of the upload a request names: its id, else the object's key; an id not
/// seen before names the oldest upload of the key not yet named.
fn bind(pending: &mut HashMap<String, VecDeque<Upload>>, bound: &mut HashMap<String, Upload>, upload: Option<&str>, full: &str) -> Option<String> {
    let k = upload.map_or_else(|| format!("\0{full}"), str::to_string);
    if !bound.contains_key(&k) {
        let up = pending.get_mut(full).and_then(VecDeque::pop_front)?;
        bound.insert(k.clone(), up);
    }
    Some(k)
}

/// Of one lane's requests, each `(start, end)` in ns: how many began before an earlier one had ended by more
/// than `slack`, and the most at once.
fn in_flight(spans: &mut [(i64, i64)], slack: i64) -> (u64, u64) {
    spans.sort_unstable();
    let (mut ends, mut n, mut most) = (std::collections::BinaryHeap::new(), 0, 0);
    for &(start, end) in spans.iter() {
        while ends.peek().is_some_and(|e: &std::cmp::Reverse<i64>| e.0 <= start) {
            ends.pop();
        }
        n += u64::from(!ends.is_empty());
        ends.push(std::cmp::Reverse(end - slack));
        most = most.max(ends.len() as u64);
    }
    (n, most)
}

/// The size of each part of each upload, by its number, the last that succeeded: learned in
/// the first pass and fixed for the second, which writes each part at the sum of the sizes
/// below it (S-29).
#[derive(Default)]
struct Parts {
    sizes: HashMap<u64, BTreeMap<i64, i64>>,
    fixed: bool,
    /// Whether the lines are for a replay, which leaves out what its store would not do as the program's did
    /// (`MARKERS_LEFT_OUT`, `PARTS_REFUSED`); metrics and a digest count what the program asked.
    replay: bool,
    /// The uploads with a part the store copied: a replay can send no such part, so none of theirs.
    copied: HashSet<u64>,
    /// The ids of such uploads whose part's record does not name their object.
    copied_ids: HashSet<String>,
}

impl Parts {
    fn left_out(&self, upload: u64) -> bool {
        self.replay && self.copied.contains(&upload)
    }

    fn sized(&mut self, upload: u64, part: i64, size: i64) {
        if !self.fixed {
            self.sizes.entry(upload).or_default().insert(part, size);
        }
    }

    fn offset(&self, upload: u64, part: i64) -> i64 {
        self.sizes.get(&upload).map_or(0, |m| m.range(..part).map(|(_, s)| s).sum())
    }
}

/// One pass over the log: every request through the exporter; the requests read and the
/// log's own notes.
fn pass(open: &Opener, root: &str, exclude: &[String], format: &str, ex: &mut Exporter, parts: &mut Parts, mut drain: impl FnMut(&mut Exporter) -> Result<()>) -> Result<(u64, BTreeMap<String, u64>)> {
    let mut notes: BTreeMap<String, u64> = BTreeMap::new();
    let mut note = |k: &str| *notes.entry(k.to_string()).or_insert(0) += 1;
    let mut hosts: HashMap<String, i64> = HashMap::new();
    let mut processes: HashMap<(String, Option<String>), i64> = HashMap::new();
    // uploads begun and not yet named by a request carrying their id, by the object's full key,
    // oldest first (the id is in the start's response, which no log has), and those named
    let mut pending: HashMap<String, VecDeque<Upload>> = HashMap::new();
    let mut bound: HashMap<String, Upload> = HashMap::new();
    // the keys that end in `/` a request has shown with bytes: objects, not markers of a directory
    let mut solid: HashSet<String> = HashSet::new();
    let mut last: Option<f64> = None;
    // the latest of the records' own times, and the largest step back from it (S-35)
    let (mut latest, mut back) = (None::<f64>, 0.0f64);
    // per lane, when each request began and ended, in a first pass of a log that has the times: an access
    // log has whole seconds. A client's stamps are its own, rounded to less than a microsecond; a store's are
    // made on its side of the answer, the last byte of which the client may have by then
    let mut spans: HashMap<i64, Vec<(i64, i64)>> = HashMap::new();
    let slack = match format {
        _ if parts.fixed => None,
        "aeiou-requests" => Some(1_000),
        "minio-audit" => Some(100_000),
        _ => None,
    };
    let mut seq = 0u64;
    let mut n = 0u64;
    let mut no = 0usize;
    for_each_line(open()?, |raw| {
        no += 1;
        let line = raw.trim();
        if line.is_empty() {
            return Ok(());
        }
        let r = if format == "aeiou-requests" {
            if no == 1 {
                return Ok(());
            }
            let doc: Value = serde_json::from_str(line).map_err(|e| anyhow!("line {no}: {e}"))?;
            match library_request(&doc, no)? {
                Some(r) => r,
                None => {
                    note("requests_unanswered");
                    return Ok(());
                }
            }
        } else if format == "minio-audit" {
            let doc: Value = serde_json::from_str(line).map_err(|e| anyhow!("line {no}: {e}"))?;
            if !doc.is_object() {
                bail!("line {no}: not a JSON object");
            }
            minio_request(&doc, no)?
        } else {
            s3_request(line, no)?
        };
        n += 1;
        if is_anchor(&r) {
            note("anchors_left_out");
            return Ok(());
        }
        if r.start.is_none() {
            note("requests_without_time");
        } else if !r.timed {
            note("durations_unknown");
        }
        if let Some(k) = &r.foreign {
            note(k);
        }
        if let Some(t) = r.logged {
            match latest {
                Some(l) if t < l => {
                    note("records_out_of_order");
                    back = back.max(l - t);
                }
                _ => latest = Some(t),
            }
        }
        if !parts.fixed && !r.bucket.is_empty() && (ex.asked.len() < 64 || ex.asked.contains_key(&(r.bucket.clone(), r.store.clone()))) {
            *ex.asked.entry((r.bucket.clone(), r.store.clone())).or_insert(0u64) += 1;
        }
        let k = hosts.len() as i64;
        let tid = *hosts.entry(r.host.clone()).or_insert(k);
        if let (true, Some((pid, rest))) = (tid == k && format == "aeiou-requests", r.host.split_once('/')) {
            // `pid/tid`, and a third where the process is told from another of its number: a thread of it
            let first = *processes.entry((pid.to_string(), rest.split_once('/').map(|x| x.1.to_string()))).or_insert(tid);
            ex.cloned(tid, first, true);
        }
        let when: When = (tid, r.start, r.end);
        last = match (last, r.end.or(r.start)) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        let full = if r.key.is_empty() { r.bucket.clone() } else { format!("{}/{}", r.bucket, r.key) };
        // a key may be what no path below the root is (`../x`, `/x`): a store keeps it as it is, a
        // file system and the runner cannot
        if under(&full, root) && no_path(&full[root.len()..]) {
            note("requests_key_not_a_path");
            return drain(ex);
        }
        // `--exclude`, on the object or the directory listed, as an strace's paths
        let out = |full: &str| under(full, root) && crate::exclude::matches(full.get(root.len() + 1..).unwrap_or(""), exclude);
        if !r.key.is_empty() && out(&full) {
            return drain(ex);
        }
        // not one a store sent on to another host (a 307 to a bucket's region)
        if !parts.fixed && under(&full, root) && !r.store.is_empty() && (r.status == 304 || !(300..400).contains(&r.status)) && !ex.stores.contains(&r.store) {
            ex.stores.insert(r.store.clone());
        }
        if let (Some(_), true, true, Some(a), Some(b)) = (slack, r.timed, under(&full, root), r.start, r.end) {
            spans.entry(tid).or_default().push(((a * 1e9) as i64, (b * 1e9) as i64));
        }
        let err = if (200..300).contains(&r.status) { None } else { Some(errno(r.status)) };
        if r.unsized_body && err.is_none() && !r.key.is_empty() && under(&full, root) {
            note("sizes_unknown");
        }
        let op = r.op.as_str();
        if parts.replay && r.key.ends_with('/') && under(&full, root) {
            // a directory's marker (pyarrow's, a console's folder): an empty object whose key no path
            // has, as its last `/` goes (`object.rs`, `key`), so a replay would put another key, one that
            // hides what is below it on a store that keeps objects as files (RC12)
            let ok = err.is_none() || r.status == 304;
            let bytes = MP_NEW.contains(&op) || PUT.contains(&op) && (r.rx > 0 || r.unsized_body) || ok && (GET.contains(&op) && (r.tx > 0 || r.unsized_body) || (GET.contains(&op) || HEAD.contains(&op) || DELETE.contains(&op)) && r.size.is_some_and(|s| s > 0));
            if bytes {
                solid.insert(full.clone());
            }
            if solid.contains(&full) {
                note(KEYS_END_IN_SLASH);
            } else if GET.contains(&op) || PUT.contains(&op) || HEAD.contains(&op) || DELETE.contains(&op) {
                note(MARKERS_LEFT_OUT);
                if PUT.contains(&op) && err.is_none() {
                    ex.marked(&full);
                }
                return drain(ex);
            }
        }
        if r.status == 304 && (GET.contains(&op) || HEAD.contains(&op)) {
            // Not Modified: the client's copy is current; the object was looked at and none of
            // it read, a stat that succeeded
            if r.key.is_empty() || !under(&full, root) {
                note("requests_outside_root");
            } else {
                note("not_modified");
                ex.path_event(when, "stat", &full, None)?;
            }
            return drain(ex);
        }
        if LIST.contains(&op) {
            // the engine's readdir lists every page, so a later page of a listing is the
            // first's (S-33)
            if r.continued {
                note("list_pages_folded");
                return drain(ex);
            }
            // a prefix not ending in '/' filters names: the directory it filters is listed
            let prefix = r.prefix.as_deref().unwrap_or("").trim_start_matches('/');
            let dir = match prefix.rsplit_once('/') {
                _ if prefix.is_empty() || prefix.ends_with('/') => prefix,
                Some((d, _)) => d,
                None => "",
            };
            let path = match dir.trim_end_matches('/') {
                "" => r.bucket.clone(),
                d => format!("{}/{d}", r.bucket),
            };
            if !under(&path, root) {
                note("requests_outside_root");
                return drain(ex);
            }
            if no_path(&path[root.len()..]) {
                note("requests_key_not_a_path");
                return drain(ex);
            }
            if out(&path) {
                return drain(ex);
            }
            if dir.len() < prefix.len() {
                note("list_prefix_partial");
            }
            if r.delimiter.is_none() {
                note("list_recursive");
            }
            let oid = ex.open(when, &path, "O_RDONLY|O_DIRECTORY", None, err)?;
            if let (None, Some(oid)) = (err, oid) {
                ex.op(when, "readdir", oid, None, Value::Null, vec![]);
                ex.op(when, "close", oid, None, Value::Null, vec![]);
            }
            return drain(ex);
        }
        if MP_DONE.contains(&op) || MP_ABORT.contains(&op) {
            match bind(&mut pending, &mut bound, r.upload.as_deref(), &full).and_then(|k| bound.remove(&k)) {
                None => note(if under(&full, root) { "multipart_without_start" } else { "requests_outside_root" }),
                Some(up) if parts.left_out(up.seq) || parts.replay && r.upload.as_ref().is_some_and(|u| parts.copied_ids.contains(u)) => {
                    parts.copied.insert(up.seq);
                    if err.is_none() && MP_DONE.contains(&op) {
                        ex.copied(&full, "UploadPartCopy");
                    }
                }
                Some(up) => {
                    if !up.in_order() {
                        note("multipart_parts_out_of_order");
                    }
                    // a failed completion or abort is a failed close; an abort keeps the object
                    // S3 holds there, so it removes nothing (a discard waits on brief item 58)
                    ex.op(when, "close", up.oid, err, Value::Null, vec![]);
                    if err.is_none() && MP_ABORT.contains(&op) {
                        note("multipart_aborted");
                    }
                }
            }
            return drain(ex);
        }
        if MP_COPY.contains(&op) {
            // no bytes of the program's: the store read them where it has them
            note(&format!("requests_not_exported:{op}"));
            match bind(&mut pending, &mut bound, r.upload.as_deref(), &full).filter(|_| err.is_none()) {
                Some(k) => drop(parts.copied.insert(bound[&k].seq)),
                None if err.is_none() => parts.copied_ids.extend(r.upload),
                None => {}
            }
            return drain(ex);
        }
        if MP_PART.contains(&op) {
            match bind(&mut pending, &mut bound, r.upload.as_deref(), &full).and_then(|k| bound.get_mut(&k)) {
                None => note(if under(&full, root) { "multipart_without_start" } else { "requests_outside_root" }),
                Some(up) if parts.left_out(up.seq) => {}
                Some(up) => {
                    // each part at its place in the object, after the parts numbered below it,
                    // whatever order they came in (S-29); a part with no number after the last
                    let n = r.part.unwrap_or_else(|| up.parts.iter().max().map_or(1, |m| m + 1));
                    if err.is_some() && parts.replay {
                        // a replay's store takes what it is sent, and what comes next is then out of
                        // order: the same part again, or another, since no size of this one is counted
                        note(PARTS_REFUSED);
                        return drain(ex);
                    }
                    ex.data(when, "write", up.oid, parts.offset(up.seq, n), r.rx, true, r.rx, err);
                    if err.is_none() {
                        up.parts.push(n);
                        parts.sized(up.seq, n, r.rx);
                    }
                }
            }
            return drain(ex);
        }
        if r.key.is_empty() || !under(&full, root) {
            if GET.contains(&op) || PUT.contains(&op) || HEAD.contains(&op) || DELETE.contains(&op) || MP_NEW.contains(&op) {
                note("requests_outside_root");
            } else {
                note(&format!("requests_not_exported:{op}"));
            }
            return drain(ex);
        }
        if GET.contains(&op) {
            let oid = ex.open(when, &full, "O_RDONLY", None, err)?;
            if let (None, Some(oid)) = (err, oid) {
                let off = r.offset.unwrap_or(0);
                let length = r.length.unwrap_or(r.tx);
                if let Some(k) = r.unplaced {
                    note(k);
                } else if r.offset.is_none() && r.size.is_some_and(|s| r.tx < s) {
                    note("ranges_unknown");
                }
                ex.data(when, "read", oid, off, length, r.offset.is_some(), r.tx, None);
                ex.op(when, "close", oid, None, Value::Null, vec![]);
            }
        } else if PUT.contains(&op) {
            let oid = ex.open(when, &full, "O_WRONLY|O_CREAT|O_TRUNC", Some("644"), err)?;
            if let (None, Some(oid)) = (err, oid) {
                ex.data(when, "write", oid, 0, r.rx, false, r.rx, None);
                ex.op(when, "close", oid, None, Value::Null, vec![]);
            }
        } else if HEAD.contains(&op) {
            ex.path_event(when, "stat", &full, err)?;
        } else if DELETE.contains(&op) {
            ex.path_event(when, "unlink", &full, err)?;
        } else if MP_NEW.contains(&op) {
            seq += 1;
            if parts.left_out(seq) {
                note(COPIES_LEFT_OUT);
                pending.entry(full).or_default().push_back(Upload { seq, oid: usize::MAX, tid, parts: vec![] });
                return drain(ex);
            }
            let oid = ex.open(when, &full, "O_WRONLY|O_CREAT|O_TRUNC", Some("644"), err)?;
            if let (None, Some(oid)) = (err, oid) {
                pending.entry(full).or_default().push_back(Upload { seq, oid, tid, parts: vec![] });
            }
        } else {
            note(&format!("requests_not_exported:{op}"));
            if parts.replay && COPY.contains(&op) && err.is_none() && !full.ends_with('/') {
                ex.copied(&full, "CopyObject");
            }
        }
        drain(ex)
    })?;
    // an upload never completed: closed at the log's end on its own lane, with a note (S3 made
    // no object of it; a discard waits on brief item 58)
    let mut left: Vec<Upload> = pending.into_values().flatten().chain(bound.into_values()).collect();
    left.sort_unstable_by_key(|u| u.seq);
    for up in left {
        note("multipart_not_completed");
        if parts.left_out(up.seq) {
            continue;
        }
        if !up.in_order() {
            note("multipart_parts_out_of_order");
        }
        ex.op((up.tid, last, last), "close", up.oid, None, Value::Null, vec![]);
    }
    drain(ex)?;
    let flight = spans.values_mut().map(|s| in_flight(s, slack.unwrap_or(0))).fold((0, 0), |a, b| (a.0 + b.0, a.1.max(b.1)));
    if flight.0 > 0 {
        notes.insert(OVERLAPPING.into(), flight.0);
        notes.insert(IN_FLIGHT.into(), flight.1);
    }
    if ex.stores.len() > 1 {
        notes.insert(STORES.into(), ex.stores.len() as u64);
    }
    if back > 0.0 {
        notes.insert("records_out_of_order_max_back_us".into(), (back * 1e6).round() as u64);
    }
    Ok((n, notes))
}

fn check(root: &str, format: &str) -> Result<String> {
    if !FORMATS.contains(&format) {
        bail!("not an object log format: {format}");
    }
    let root = root.trim_matches('/');
    if root.is_empty() {
        bail!("an object log needs --root BUCKET[/PREFIX]");
    }
    if let Some((_, rest)) = root.split_once("://") {   // a bucket's name has no colon
        bail!("--root {root}: an object log's root is BUCKET[/PREFIX], not the endpoint's URL{}", if root.starts_with("s3://") { format!(": --root {rest}") } else { String::new() });
    }
    Ok(root.to_string())
}

/// The first pass: the plan of the second and the header.
fn plan(open: &Opener, root: &str, exclude: &[String], format: &str, ahead: Option<&std::cell::RefCell<export::Ahead>>, replay: bool) -> Result<(export::Plan, Value, Parts)> {
    let mut parts = Parts { replay, ..Default::default() };
    let first = |parts: &mut Parts| {
        let mut ex = Exporter::new(root);
        ex.fans = ahead.map(|_| Default::default());
        let read = pass(open, root, exclude, format, &mut ex, parts, |_| Ok(()))?;
        anyhow::Ok((ex, read))
    };
    let (mut ex, (mut n, mut notes)) = first(&mut parts)?;
    if replay && !parts.copied.is_empty() {
        // once more, without the uploads it showed to be copies, whose starts come before their parts
        drop(ex);
        (ex, (n, notes)) = first(&mut parts)?;
    }
    parts.fixed = true;
    let (plan, mut header) = ex.finish(root, format, &BTreeMap::new());
    if let Some(a) = ahead {
        // a log's opens are closed by their own lines
        a.borrow_mut().fans = ex.ahead().fans;
    }
    header["requests"] = json!(n);
    if header["lines"] == 0 {
        let mut asked: Vec<_> = ex.asked.iter().collect();
        asked.sort_by_key(|((b, s), n)| (std::cmp::Reverse(**n), b, s));
        // a MinIO entry's store is an id, which tells a person nothing
        let at = |s: &str| if s.is_empty() || format == "minio-audit" { String::new() } else { format!(" at {s}") };
        header["asked"] = json!(asked.iter().take(5).map(|((b, s), n)| format!("`{b}`{} ({n})", at(s))).collect::<Vec<_>>().join(", "));
    }
    let h = header["notes"].as_object_mut().unwrap();
    for (k, v) in notes {
        h.entry(k).or_insert(json!(v));
    }
    if format == "minio-audit" {
        h.entry("time_is_response_end").or_insert(json!("a MinIO audit entry's time is taken as when the response completed; the request starts timeToResponse earlier"));
    }
    if format == "aeiou-requests" {
        h.entry("lanes").or_insert(json!("one per client thread (pid/tid)"));
        let mut first = String::new();
        open()?.read_line(&mut first)?;
        let said: Value = serde_json::from_str(&first).unwrap_or(Value::Null);
        if let Some(why) = said["incomplete_because"].as_array() {
            h.insert(crate::strace::CAPTURE_INCOMPLETE.into(), json!(why.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("; ")));
        }
        if said["processes_not_reached"].is_string() {
            h.insert("processes_not_reached".into(), said["processes_not_reached"].clone());
        }
        h.entry("end_is_response_head").or_insert(json!("a request's end is when its response's head arrived; the body's end is not seen, and a GET's bytes are those its answer states, or those that came where its client closed the connection before them (gets_closed_early)"));
    } else {
        h.entry("lanes").or_insert(json!("one per client host; the log knows no thread"));
    }
    Ok((plan, header, parts))
}

/// What is said of a log with no request under `root`, by the header of its export: the buckets it has.
pub fn none_under(root: &str, header: &Value) -> String {
    let asked = header["asked"].as_str().filter(|a| !a.is_empty()).map_or(String::new(), |a| format!(": they are of {a}"));
    format!("no request under --root {} ({} request(s) read){asked}", root.trim_matches('/'), header["requests"].as_u64().unwrap_or(0))
}

/// Export an object log under `root` = `BUCKET[/PREFIX]`. `ahead`: as `export::strace_with_metrics`'s; with it
/// the lines are a digest's, not a replay's (`Parts::replay`).
pub fn export(open: &Opener, root: &str, exclude: &[String], format: &str, ahead: Option<&std::cell::RefCell<export::Ahead>>, out: &mut dyn Write) -> Result<Summary> {
    let root = check(root, format)?;
    let (plan, header, mut parts) = plan(open, &root, exclude, format, ahead, ahead.is_none())?;
    let lines = header["lines"].as_u64().unwrap_or(0) as usize;
    let seen = Seen { lines: header["requests"].as_u64().unwrap_or(0), calls: header["requests"].as_u64().unwrap_or(0) };
    if lines == 0 {
        return Ok(Summary { header, lines, sha256: String::new(), seen });
    }
    let sha256 = export::write_file(out, &header, |write| {
        let mut ex = Exporter::emitting(&root, plan);
        pass(open, &root, exclude, format, &mut ex, &mut parts, |ex| {
            let q = std::mem::take(&mut ex.queue);
            if q.is_empty() { Ok(()) } else { write(q) }
        })
        .map(|_| ())
    })?;
    Ok(Summary { header, lines, sha256, seen })
}

/// The `aeiou_metrics: 2` document of an object log, and the header its export would have.
pub fn metrics(open: &Opener, root: &str, exclude: &[String], format: &str, block: Option<u64>) -> Result<(Value, Value)> {
    let root = check(root, format)?;
    let (plan, header, mut parts) = plan(open, &root, exclude, format, None, false)?;
    let mut fm = export::FileMetrics::new(block);
    let mut ex = Exporter::emitting(&root, plan);
    let mut buf = Vec::new();
    pass(open, &root, exclude, format, &mut ex, &mut parts, |ex| {
        let q: Vec<Event> = std::mem::take(&mut ex.queue);
        for e in q {
            buf.clear();
            e.write(&mut buf);
            fm.line(&serde_json::from_slice(&buf)?)?;
        }
        Ok(())
    })?;
    Ok((fm.document(&header)?, header))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times() {
        assert_eq!(iso_seconds("1970-01-01T00:00:01Z"), Some(1.0));
        assert_eq!(iso_seconds("1970-01-01T01:00:00+01:00"), Some(0.0));
        assert_eq!(iso_seconds("1970-01-01 00:00:00.5-0100"), Some(3600.5));
        assert_eq!(iso_seconds("2024-02-29T00:00:00"), Some(1709164800.0));
        assert_eq!(iso_seconds("1970-01-01T00:00:00.Z"), None);
        assert_eq!(iso_seconds("1970-01-01T00:00:00+1"), None);
        assert_eq!(iso_seconds("nope"), None);
        assert_eq!(access_seconds("06/Feb/2019:00:00:38 +0000"), Some(1549411238.0));
        assert_eq!(access_seconds("06/Feb/2019:01:00:38 +0100"), Some(1549411238.0));
        assert_eq!(access_seconds("06/Fex/2019:00:00:38 +0000"), None);
        assert_eq!(access_seconds("06/Feb/2019:00:00:38 *0000"), None);
        assert_eq!(days_from_civil(1969, 12, 31), -1);
        assert_eq!(go_duration("80939ns"), Some(80939e-9));
        assert_eq!(go_duration("3µs"), Some(3e-6));
        assert_eq!(go_duration("3μs"), Some(3e-6));
        assert_eq!(go_duration("2us"), Some(2e-6));
        assert_eq!(go_duration("1h1m1.5s"), Some(3661.5));
        for bad in ["", "ms", "5", "5xs", "1..2s"] {
            assert_eq!(go_duration(bad), None, "{bad}");
        }
    }

    #[test]
    fn urls() {
        assert_eq!(unquote("a%2Fb%zz+c%", false), "a/b%zz+c%");
        assert_eq!(unquote("a+b", true), "a b");
        assert_eq!(query_value("list-type=2&prefix=d%2Fe&x=", "prefix"), Some("d/e".into()));
        assert_eq!(query_value("prefix=", "prefix"), None);
        assert_eq!(query_value("", "prefix"), None);
        assert_eq!(query_value("fetch-owner&prefix=p&x", "prefix"), Some("p".into()));
        assert_eq!(query_value("prefix&x=1", "prefix"), None);
    }

    fn lib(method: &str, target: &str, status: Option<i64>, request: Value, response: Value) -> Value {
        json!({"start": 1.0, "end": 1.5, "pid": 7, "tid": 8, "method": method, "target": target, "request": request, "status": status, "response": response})
    }

    #[test]
    fn the_library_s_requests_are_named_as_the_s3_api_names_them() {
        let op = |m: &str, t: &str, req: Value| library_request(&lib(m, t, Some(200), req, json!({})), 2).unwrap().unwrap().op;
        let h = json!({"host": "127.0.0.1:9000"});
        for (m, t, want) in [
            ("GET", "/b/k%20x", "GetObject"),
            ("GET", "/b?list-type=2&prefix=d", "ListObjectsV2"),
            ("GET", "/b", "ListObjects"),
            ("GET", "/b?uploads", "ListMultipartUploads"),
            ("GET", "/b/k?uploadId=u", "ListParts"),
            ("GET", "/b/k?tagging", "GET?tagging"),
            ("GET", "/b?location", "GET?location"),
            ("HEAD", "/b", "HeadBucket"),
            ("HEAD", "/b/k", "HeadObject"),
            ("PUT", "/b", "MakeBucket"),
            ("PUT", "/b/k?partNumber=2&uploadId=u", "PutObjectPart"),
            ("PUT", "/b/k", "PutObject"),
            ("PUT", "/b/k?acl", "PUT?acl"),
            ("POST", "/b/k?uploads", "NewMultipartUpload"),
            ("POST", "/b/k?uploadId=u", "CompleteMultipartUpload"),
            ("POST", "/b?delete", "DeleteMultipleObjects"),
            ("POST", "/b/k", "POST?"),
            ("DELETE", "/b/k?uploadId=u", "AbortMultipartUpload"),
            ("DELETE", "/b", "DeleteBucket"),
            ("DELETE", "/b/k", "DeleteObject"),
            ("DELETE", "/b/k?versionId=1", "DELETE?versionId"),
        ] {
            assert_eq!(op(m, t, h.clone()), want, "{m} {t}");
        }
        assert_eq!(op("PUT", "/b/k", json!({"x-amz-copy-source": "/b/j"})), "CopyObject");
        assert_eq!(op("PUT", "/b/k?partNumber=2&uploadId=u", json!({"x-amz-copy-source": "/b/j"})), "CopyObjectPart");
        // virtual-hosted style under an s3. host; a port is not part of the name
        let r = library_request(&lib("GET", "/k/x", Some(206), json!({"host": "data.s3.us-east-1.amazonaws.com:443", "range": "bytes=10-19"}), json!({"content-range": "bytes 10-19/100", "content-length": "10"})), 2).unwrap().unwrap();
        assert_eq!((r.bucket.as_str(), r.key.as_str(), r.offset, r.length, r.size, r.tx, r.host.as_str()), ("data", "k/x", Some(10), Some(10), Some(100), 10, "7/8"));
        let r = library_request(&lib("GET", "/b/k%2Fx", Some(200), h.clone(), json!({"content-length": "4"})), 2).unwrap().unwrap();
        assert_eq!((r.bucket.as_str(), r.key.as_str(), r.size, r.offset), ("b", "k/x", Some(4), None));
        // through a proxy the target is absolute, its authority the store; a key may hold `://`
        for (t, host) in [("http://s:9000/b/k/x", "s:9000"), ("http://data.s3.amazonaws.com/k/x?a=1", "proxy"), ("/b/s3://y", "s")] {
            let r = library_request(&lib("GET", t, Some(200), json!({"host": host}), json!({})), 2).unwrap().unwrap();
            let want = if t.contains("data.") { ("data", "k/x") } else if t.starts_with("/b") { ("b", "s3://y") } else { ("b", "k/x") };
            assert_eq!((r.bucket.as_str(), r.key.as_str()), want, "{t}");
        }
        assert_eq!(library_request(&lib("GET", "http://s:9000", Some(200), h.clone(), json!({})), 2).unwrap().unwrap().op, "ListObjects");
        // a PUT's bytes: the decoded length of an aws-chunked body, else its length
        let r = library_request(&lib("PUT", "/b/k", Some(200), json!({"content-length": "120", "x-amz-decoded-content-length": "100"}), json!({})), 2).unwrap().unwrap();
        assert_eq!((r.rx, r.tx), (100, 0));
        assert_eq!(library_request(&lib("HEAD", "/b/k", Some(200), h.clone(), json!({"content-length": "4"})), 2).unwrap().unwrap().tx, 0);
        // never answered: left out, and the pass notes it
        assert!(library_request(&lib("GET", "/b/k", None, h.clone(), Value::Null), 2).unwrap().is_none());
        // nor answered by the 100 Continue a capture before 2026-12-29 took for the answer
        assert!(library_request(&lib("PUT", "/b/k", Some(100), h.clone(), json!({})), 2).unwrap().is_none());
        assert_eq!(library_request(&lib("GET", "/b/k", Some(101), h.clone(), json!({})), 2).unwrap().unwrap().status, 101);
        assert!(library_request(&json!({"target": "/"}), 3).unwrap_err().to_string().contains("line 3: no method"));
        assert!(library_request(&json!({"method": "GET"}), 3).unwrap_err().to_string().contains("line 3: no target"));
        assert_eq!(range_total("bytes 0-1/*"), None);
    }

    /// RC13: a GET whose client closed the connection early counts, and replays, what came of it.
    #[test]
    fn a_get_closed_early_has_the_bytes_that_came() {
        let cut = |target: &str, status: i64, req: Value, resp: Value, n: i64| {
            let mut l = lib("GET", target, Some(status), req, resp);
            l["received"] = json!(n);
            l
        };
        let lines = [
            json!({"aeiou_requests": 1, "requests": 3}),
            cut("/bench/a", 200, json!({}), json!({"content-length": "1000000"}), 5000),
            cut("/bench/a", 206, json!({"range": "bytes=100-999"}), json!({"content-range": "bytes 100-999/1000000", "content-length": "900"}), 300),
            cut("/bench/a", 200, json!({}), json!({"content-length": "1000000"}), 0),
        ];
        let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
        let open = || -> std::io::Result<Box<dyn std::io::BufRead>> { Ok(Box::new(std::io::Cursor::new(text.clone().into_bytes()))) };
        let (doc, _) = metrics(&open, "bench", &[], "aeiou-requests", None).unwrap();
        assert_eq!((doc["total"]["bytes_read"].as_u64(), doc["notes"][CLOSED_EARLY].as_u64(), doc["notes"].get("ranges_unknown")), (Some(5300), Some(3), None), "{doc}");
        let mut out = Vec::new();
        export(&open, "bench", &[], "aeiou-requests", None, &mut out).unwrap();
        let reads: Vec<Value> = String::from_utf8(out).unwrap().lines().skip(1).map(|l| serde_json::from_str::<Value>(l).unwrap()).filter(|l| l["op"] == "read").collect();
        assert_eq!(reads.iter().map(|r| (r["offset"].as_i64(), r["len"].as_i64(), r["ret"].as_i64())).collect::<Vec<_>>(), [(None, Some(5000), Some(5000)), (Some(100), Some(300), Some(300)), (None, Some(0), None)], "{reads:?}");
    }

    /// RC8's review: the capture's request library tells the process, so uploads by a thread a save are
    /// one writer's, and those of four processes alive are not.
    #[test]
    fn a_request_s_thread_is_its_process_s() {
        let saves = |pid: &dyn Fn(u64) -> u64, process: &dyn Fn(u64) -> Value| {
            let log: String = std::iter::once(format!("{}\n", json!({"aeiou_requests": 1, "requests": 8})))
                .chain((0..8u64).map(|i| {
                    let t = 1_700_000_000.0 + i as f64;
                    format!("{}\n", json!({"start": t, "end": t + 0.01, "pid": pid(i), "tid": 100 + i, "process": process(i), "method": "PUT", "target": format!("/bkt/ck/ep{i}.ckpt"), "request": {"content-length": "4096"}, "status": 200, "response": {}}))
                }))
                .collect();
            let first = log.split_inclusive('\n').next().unwrap().to_string();
            let opener = || -> std::io::Result<Box<dyn BufRead + '_>> { Ok(Box::new(log.as_bytes())) };
            let an = crate::digest::analyze(&opener, &first, Some("bkt/ck"), &[], None, &Default::default()).unwrap();
            let s = an.document(&crate::digest::Opts { epochs: 1, candidates: None, paths: false }, &[], None, None, &Value::Null)["sites"][0]["saves"].take();
            (s["count"].as_u64().unwrap(), s["verdict"].as_str().unwrap().to_string())
        };
        assert_eq!(saves(&|_| 7, &|_| Value::Null), (8, "one_writer".into()));
        assert_eq!(saves(&|i| 7 + i % 4, &|_| Value::Null), (8, "staggered".into()));
        assert_eq!(saves(&|_| 7, &|i| json!(1 + i % 2)), (8, "staggered".into()), "two processes of one number");
    }

    #[test]
    fn the_library_s_requests_export_on_a_lane_per_thread() {
        let lines = [
            json!({"aeiou_requests": 1, "requests": 4}),
            lib("GET", "/bench/a", Some(206), json!({"host": "h", "range": "bytes=0-99"}), json!({"content-range": "bytes 0-99/4096", "content-length": "100"})),
            json!({"start": 2.0, "end": 2.1, "pid": 7, "tid": 9, "method": "PUT", "target": "/bench/b", "request": {"content-length": "5"}, "status": 200, "response": {}}),
            lib("GET", "/bench/c", None, json!({}), Value::Null),
            lib("GET", "/other/d", Some(200), json!({}), json!({"content-length": "1"})),
        ];
        let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
        assert_eq!(source_of(text.lines().next().unwrap()), Some("aeiou-requests"));
        let open = || -> std::io::Result<Box<dyn std::io::BufRead>> { Ok(Box::new(std::io::Cursor::new(text.clone().into_bytes()))) };
        let (doc, header) = metrics(&open, "bench", &[], "aeiou-requests", None).unwrap();
        assert_eq!(header["requests"], 3);
        assert_eq!((doc["total"]["bytes_read"].as_u64(), doc["total"]["bytes_written"].as_u64()), (Some(100), Some(5)), "{}", doc["total"]);
        assert_eq!(doc["notes"]["requests_unanswered"], 1, "{}", doc["notes"]);
        assert_eq!(doc["notes"]["requests_outside_root"], 1, "{}", doc["notes"]);
        assert_eq!(doc["notes"].get("sizes_unknown"), None);
        assert!(doc["notes"]["end_is_response_head"].is_string());
        let mut out = Vec::new();
        let s = export(&open, "bench", &[], "aeiou-requests", None, &mut out).unwrap();
        assert_eq!(s.header["lanes"], 2, "{}", s.header);
    }

    /// RC7 (2026-12-30): the two requests `aeiou-trace capture` sends each `--endpoint` to mark its
    /// start and end (`capture.rs`) were counted as the application's in the store's own log.
    #[test]
    fn the_captures_anchors_are_not_the_applications_requests() {
        let entry = |api: &str, object: &str, status: i64| json!({"time": "2026-12-30T10:00:00.5Z", "api": {"name": api, "bucket": "b", "object": object, "statusCode": status, "rx": 0, "tx": 10, "timeToResponse": "1000000ns"}, "remotehost": "h"});
        for under in ["", "run/7/"] {
            let lines = [
                entry("HeadObject", &format!("{under}aeiou-anchor-job-1-start"), 403),
                entry("GetObject", &format!("{under}a"), 200),
                // names that are the application's
                entry("HeadObject", &format!("{under}my-aeiou-anchor-x"), 200),
                entry("HeadObject", &format!("{under}aeiou-anchor-notes/a"), 200),
                entry("GetObject", &format!("{under}aeiou-anchor-job-1-start"), 200),
                entry("HeadObject", &format!("{under}aeiou-anchor-job-1-end"), 403),
            ];
            let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
            let open = || -> std::io::Result<Box<dyn std::io::BufRead>> { Ok(Box::new(std::io::Cursor::new(text.clone().into_bytes()))) };
            let (doc, header) = metrics(&open, "b", &[], "minio-audit", None).unwrap();
            assert_eq!((doc["total"]["counts"]["stat"].as_u64(), doc["total"]["counts"]["open"].as_u64()), (Some(2), Some(2)), "{}", doc["total"]);
            assert_eq!((header["requests"].as_u64(), doc["notes"]["anchors_left_out"].as_u64()), (Some(6), Some(2)), "{}", doc["notes"]);
        }
    }

    /// A body of no stated length (`chunked`) is not one of no bytes: said, unless the answer's
    /// range says it.
    #[test]
    fn a_request_whose_bytes_the_log_does_not_hold_is_counted() {
        let chunked = json!({"transfer-encoding": "chunked"});
        let mut cut = lib("PUT", "/b/cut", Some(200), json!({}), json!({}));
        cut["truncated"] = json!(true);
        let lines = [
            json!({"aeiou_requests": 1}),
            lib("GET", "/b/a", Some(200), json!({}), chunked.clone()),
            lib("GET", "/b/r", Some(206), json!({"range": "bytes=0-99"}), json!({"transfer-encoding": "chunked", "content-range": "bytes 0-99/400"})),
            lib("PUT", "/b/p", Some(200), chunked.clone(), json!({})),
            lib("PUT", "/b/s", Some(200), json!({"transfer-encoding": "chunked", "x-amz-decoded-content-length": "7"}), json!({})),
            lib("PUT", "/b/none", Some(200), json!({}), json!({})),
            cut,
            lib("GET", "/b/gone", Some(404), json!({}), chunked.clone()),
            lib("GET", "/other/a", Some(200), json!({}), chunked),
        ];
        let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
        let open = || -> std::io::Result<Box<dyn std::io::BufRead>> { Ok(Box::new(std::io::Cursor::new(text.clone().into_bytes()))) };
        let (doc, _) = metrics(&open, "b", &[], "aeiou-requests", None).unwrap();
        assert_eq!(doc["notes"]["sizes_unknown"], 3, "{}", doc["notes"]);
        assert_eq!((doc["total"]["bytes_read"].as_u64(), doc["total"]["bytes_written"].as_u64()), (Some(100), Some(7)), "{}", doc["total"]);
    }

    #[test]
    fn formats_from_the_first_line() {
        assert_eq!(source_of(r#"{"api": {"name": "GetObject"}}"#), Some("minio-audit"));
        assert_eq!(source_of(r#"{"api": 1}"#), None);
        assert_eq!(source_of(r#"{"api": "#), None);
        assert_eq!(source_of("x"), None);
        let owner = "a".repeat(64);
        assert_eq!(source_of(&format!("{owner} b [06/Feb/2019:00:00:38 +0000] rest")), Some("s3-access"));
        assert_eq!(source_of(&format!("{owner} b [06/Feb/2019:00:00:38 +0000]rest")), None);
        assert_eq!(int_of(Some(&json!(2.7)), 0), 2);
        assert_eq!(int_of(Some(&json!(true)), 0), 1);
        assert_eq!(int_of(Some(&json!(" 5 ")), 0), 5);
        assert_eq!(int_of(None, 3), 3);
    }
}
