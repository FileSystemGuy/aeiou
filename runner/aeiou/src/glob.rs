//! The globs of `name_matches` (contract 0.43, rule V51; `DESIGN_REVIEW.md` §3.100, "String
//! operations and the contract's complex operations"): `*` any run of characters, `?` one, and
//! `[...]` one of a class, `[!...]` one outside it, `a-z` a range within one, a `]` first in a
//! class one of its members; anchored, the whole name matched. No escapes: a special character is
//! written as a class of itself, `[*]`. As `schema/check.py`'s and the builder's `glob_matches`.

/// One piece of a parsed glob.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Piece {
    Char(char),
    Any,
    Star,
    /// The ranges a class holds (a single character a range of one), and whether negated.
    Class(Vec<(char, char)>, bool),
}

/// A glob, parsed once.
#[derive(Debug, Clone)]
pub struct Glob(Vec<Piece>);

impl Glob {
    /// The glob of `text`, or why it is none: an empty glob, or a class not closed.
    pub fn parse(text: &str) -> Result<Glob, String> {
        if text.is_empty() {
            return Err("an empty glob".into());
        }
        let c: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < c.len() {
            match c[i] {
                '*' => {
                    if out.last() != Some(&Piece::Star) {
                        out.push(Piece::Star);
                    }
                    i += 1;
                }
                '?' => {
                    out.push(Piece::Any);
                    i += 1;
                }
                '[' => {
                    let mut j = i + 1;
                    let neg = j < c.len() && c[j] == '!';
                    if neg {
                        j += 1;
                    }
                    let start = j;
                    let mut ranges = Vec::new();
                    loop {
                        if j >= c.len() {
                            return Err(format!("an unterminated class at character {}", i + 1));
                        }
                        if c[j] == ']' && j > start {
                            break;
                        }
                        if j + 2 < c.len() && c[j + 1] == '-' && c[j + 2] != ']' {
                            ranges.push((c[j], c[j + 2]));
                            j += 3;
                        } else {
                            ranges.push((c[j], c[j]));
                            j += 1;
                        }
                    }
                    out.push(Piece::Class(ranges, neg));
                    i = j + 1;
                }
                ch => {
                    out.push(Piece::Char(ch));
                    i += 1;
                }
            }
        }
        Ok(Glob(out))
    }

    /// Whether `name` matches, the whole of it. A `*` remembered, retried one character
    /// further on a mismatch: linear in the name for each `*`.
    pub fn matches(&self, name: &str) -> bool {
        let p = &self.0;
        let n: Vec<char> = name.chars().collect();
        let (mut pi, mut ni) = (0, 0);
        let mut star: Option<(usize, usize)> = None;
        while ni < n.len() {
            let step = match p.get(pi) {
                Some(Piece::Star) => {
                    star = Some((pi, ni));
                    pi += 1;
                    continue;
                }
                Some(Piece::Any) => true,
                Some(Piece::Char(c)) => *c == n[ni],
                Some(Piece::Class(r, neg)) => r.iter().any(|&(lo, hi)| lo <= n[ni] && n[ni] <= hi) != *neg,
                None => false,
            };
            if step {
                pi += 1;
                ni += 1;
            } else if let Some((sp, sn)) = star {
                pi = sp + 1;
                ni = sn + 1;
                star = Some((sp, sn + 1));
            } else {
                return false;
            }
        }
        p[pi..].iter().all(|x| *x == Piece::Star)
    }
}

/// The last component of a path, as `readdir` gives it.
pub fn name_of(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(g: &str, n: &str) -> bool {
        Glob::parse(g).unwrap().matches(n)
    }

    #[test]
    fn a_glob_matches_the_whole_name() {
        assert!(m("*01*", "file.mdtest.3.01") && m("*01*", "01") && !m("*01*", "0_1"));
        assert!(m("a?c", "abc") && !m("a?c", "ac") && !m("a?c", "abbc"));
        assert!(m("[ab]x", "bx") && !m("[ab]x", "cx") && m("[!ab]x", "cx") && !m("[!ab]x", "ax"));
        assert!(m("[a-c]", "b") && !m("[a-c]", "d") && m("[]a]", "]") && m("[a-]", "-"));
        assert!(m("[*]", "*") && !m("[*]", "x") && m("*", "") && m("**a", "ba") && !m("a*", "ba"));
        assert!(m("*a*b*", "xaybz") && !m("*a*b*", "xbya") && m("é?", "éé"));
    }

    #[test]
    fn a_glob_that_does_not_parse_says_why() {
        assert_eq!(Glob::parse("").unwrap_err(), "an empty glob");
        assert!(Glob::parse("a[bc").unwrap_err().contains("unterminated class"));
        assert!(Glob::parse("[]").unwrap_err().contains("unterminated class"));
        assert!(Glob::parse("[!]").unwrap_err().contains("unterminated class"));
    }

    /// `schema/glob-cases.json`, the cases check.py and the builder are held to as well.
    #[test]
    fn the_shared_glob_cases_match_as_check_py_matches_them() {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../schema/glob-cases.json")).unwrap();
        let cases: serde_json::Value = serde_json::from_str(&text).unwrap();
        for c in cases["matches"].as_array().unwrap() {
            let (g, n, want) = (c[0].as_str().unwrap(), c[1].as_str().unwrap(), c[2].as_bool().unwrap());
            assert_eq!(m(g, n), want, "{g} on {n}");
        }
        for c in cases["refusals"].as_array().unwrap() {
            assert_eq!(Glob::parse(c[0].as_str().unwrap()).unwrap_err(), c[1].as_str().unwrap());
        }
    }

    #[test]
    fn a_name_is_the_last_component() {
        assert_eq!(name_of("a/b/c.1"), "c.1");
        assert_eq!(name_of("c.1"), "c.1");
    }
}
