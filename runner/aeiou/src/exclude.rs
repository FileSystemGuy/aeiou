//! `--exclude` on an exported trace file (`aeiou-trace digest` and `metrics`): the file read
//! without the calls on the paths a glob matches, as an strace of the same run is read
//! (`strace.rs`, `under`). An open's descriptor goes with it, and every call on it; a rename goes
//! when either of its names does; a submit keeps its other members. The header's lists of names
//! lose theirs. A line left out is left blank, so an error names the file's own line.

use std::collections::HashSet;
use std::io::{self, BufRead, BufReader, Read};

use serde::Deserialize;
use serde_json::Value;

use crate::strace::glob;

/// What of an exported line says which paths it is of.
#[derive(Deserialize)]
struct Call {
    #[serde(default)]
    op: String,
    fd: Option<i64>,
    path: Option<String>,
    to: Option<String>,
    #[serde(default)]
    ops: Vec<Call>,
}

struct Excluding<R> {
    input: R,
    globs: Vec<String>,
    /// The descriptors of the opens left out.
    out: HashSet<i64>,
    header: bool,
    line: Vec<u8>,
    at: usize,
}

/// `input` without the calls on the paths `globs` match; itself when there is none.
pub fn excluding<'a>(input: Box<dyn BufRead + 'a>, globs: &[String]) -> Box<dyn BufRead + 'a> {
    if globs.is_empty() {
        return input;
    }
    Box::new(BufReader::new(Excluding { input, globs: globs.to_vec(), out: HashSet::new(), header: true, line: vec![], at: 0 }))
}

/// Whether a path as exported (relative to the root, the root itself `.`) matches a glob.
pub fn matches(rel: &str, globs: &[String]) -> bool {
    let rel = if rel == "." { "" } else { rel };
    globs.iter().any(|g| glob(rel, g))
}

impl<R: BufRead> Excluding<R> {
    fn named(&self, path: &Option<String>) -> bool {
        path.as_deref().is_some_and(|p| matches(p, &self.globs))
    }

    /// The line to read in place of `line`; None for the line as it is, which a line that is
    /// not an exported one stays, for its reader to refuse.
    fn kept(&mut self, line: &[u8]) -> Option<String> {
        if std::mem::take(&mut self.header) {
            let mut h: Value = serde_json::from_slice(line).ok()?;
            let root = format!("{}/", h["root"].as_str().unwrap_or("").trim_end_matches('/'));
            for list in ["creates", "in_doubt", "moved_to", "missing_opens", "unfilled"] {
                if let Some(l) = h.get_mut(list).and_then(Value::as_array_mut) {
                    l.retain(|x| x.as_str().or(x["path"].as_str()).is_none_or(|p| !matches(p.strip_prefix(root.as_str()).unwrap_or(p), &self.globs)));
                }
            }
            if let Some(s) = h.get_mut("in_doubt_sizes").and_then(Value::as_object_mut) {
                s.retain(|p, _| !matches(p, &self.globs));
            }
            return Some(h.to_string());
        }
        let c: Call = serde_json::from_slice(line).ok()?;
        if c.op == "open" {
            let gone = self.named(&c.path);
            if let Some(fd) = c.fd {
                if gone {
                    self.out.insert(fd);
                } else {
                    self.out.remove(&fd);
                }
            }
            return gone.then(String::new);
        }
        if self.named(&c.path) || self.named(&c.to) || c.fd.is_some_and(|fd| self.out.contains(&fd)) {
            return Some(String::new());
        }
        let gone = |m: &Call| m.fd.is_some_and(|fd| self.out.contains(&fd));
        if !c.ops.iter().any(gone) {
            return None;
        }
        if c.ops.iter().all(gone) {
            return Some(String::new());
        }
        let mut v: Value = serde_json::from_slice(line).ok()?;
        let mut keep = c.ops.iter().map(|m| !gone(m));
        v["ops"].as_array_mut()?.retain(|_| keep.next().unwrap_or(true));
        Some(v.to_string())
    }
}

impl<R: BufRead> Read for Excluding<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.at == self.line.len() {
            let mut line = Vec::new();
            if self.input.read_until(b'\n', &mut line)? == 0 {
                return Ok(0);
            }
            self.line = match self.kept(&line) {
                Some(s) => (s + "\n").into_bytes(),
                None => line,
            };
            self.at = 0;
        }
        let n = buf.len().min(self.line.len() - self.at);
        buf[..n].copy_from_slice(&self.line[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_calls_on_an_excluded_path_are_left_out_and_the_lines_keep_their_numbers() {
        let file = concat!(
            r#"{"aeiou_trace":1,"root":"/d","creates":["p/a","s/b"],"in_doubt":["p/l","s/l"],"in_doubt_sizes":{"p/l":3,"s/l":4},"unfilled":[{"path":"s/u","call":"splice"},{"path":"p/u","call":"splice"}],"missing_opens":[{"path":"/d/s/c","lane":0},{"path":"/d/p/c","lane":0}]}"#, "\n",
            r#"{"lane":0,"op":"open","fd":0,"path":"s/b"}"#, "\n",
            r#"{"lane":0,"op":"open","fd":1,"path":"p/a"}"#, "\n",
            r#"{"lane":0,"op":"read","fd":0,"ret":4}"#, "\n",
            r#"{"lane":0,"op":"read","fd":1,"ret":4}"#, "\n",
            r#"{"lane":0,"op":"submit","ops":[{"op":"read","fd":0},{"op":"read","fd":1}]}"#, "\n",
            r#"{"lane":0,"op":"submit","ops":[{"op":"read","fd":0}]}"#, "\n",
            r#"{"lane":0,"op":"rename","path":"p/a","to":"s/z"}"#, "\n",
            r#"{"lane":0,"op":"stat","path":"."}"#, "\n",
            "not json\n",
            r#"{"lane":0,"op":"open","fd":0,"path":"p/x"}"#, "\n",
            r#"{"lane":0,"op":"close","fd":0}"#, "\n",
        );
        let read = |globs: &[&str]| {
            let globs: Vec<String> = globs.iter().map(|g| g.to_string()).collect();
            let mut s = String::new();
            excluding(Box::new(file.as_bytes()), &globs).read_to_string(&mut s).unwrap();
            s
        };
        assert_eq!(read(&[]), file);
        let got = read(&["s/*"]);
        assert_eq!(got.lines().count(), file.lines().count());
        assert!(!got.contains("s/"), "{got}");
        let l: Vec<&str> = got.lines().collect();
        let h: Value = serde_json::from_str(l[0]).unwrap();
        assert_eq!((h["creates"].to_string(), h["missing_opens"].as_array().unwrap().len()), (r#"["p/a"]"#.to_string(), 1));
        assert_eq!(h["in_doubt_sizes"].to_string(), r#"{"p/l":3}"#);
        assert_eq!((h["in_doubt"].to_string(), h["unfilled"].to_string()), (r#"["p/l"]"#.to_string(), r#"[{"call":"splice","path":"p/u"}]"#.to_string()));
        assert_eq!((l[1], l[3], l[6], l[7]), ("", "", "", ""));
        let submit: Value = serde_json::from_str(l[5]).unwrap();
        assert_eq!(submit["ops"].to_string(), r#"[{"fd":1,"op":"read"}]"#);
        assert_eq!((l[4], l[8], l[9]), (r#"{"lane":0,"op":"read","fd":1,"ret":4}"#, r#"{"lane":0,"op":"stat","path":"."}"#, "not json"));
        assert_eq!(l[11], r#"{"lane":0,"op":"close","fd":0}"#, "a descriptor's number taken again is the new open's");
        assert_eq!(read(&["*"]).lines().filter(|l| !l.is_empty()).count(), 2, "the header, and the line that is no call");
    }
}
