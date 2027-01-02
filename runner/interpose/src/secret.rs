//! What a capture never keeps of a URL: a password in its user part, and the values of the
//! query parameters that sign it or let its holder in. One definition for the library, which
//! records request lines and `Location` headers, and `aeiou-trace capture`, which records the
//! command line. Nothing here allocates: the library calls it inside the application.

/// The words of a name (an option's, a variable's, a parameter's) whose value is taken for a
/// secret, case ignored.
pub const WORDS: [&str; 10] = ["password", "passwd", "secret", "token", "key", "credential", "auth", "signature", "session", "cookie"];

/// Parameters that are secrets by their whole name: an Azure SAS's `sig`, and usual short ones.
const EXACT: [&str; 5] = ["sig", "pass", "pwd", "code", "hmac"];

/// Of the parameters under a signer's own prefix, the ones that sign nothing.
const SIGNERS: [&str; 2] = ["x-amz-", "x-goog-"];
const OPEN: [&str; 4] = ["algorithm", "date", "expires", "signedheaders"];

/// A listing's parameters, which a word would take.
const LISTING: [&str; 2] = ["max-keys", "key-marker"];

/// The words that make a parameter's value a URL of its own with a secret in it.
const NESTED: [&str; 7] = ["password", "secret", "token", "credential", "signature", "sig=", "sig%3d"];

fn is(a: &[u8], b: &str) -> bool {
    a.eq_ignore_ascii_case(b.as_bytes())
}

fn holds(a: &[u8], b: &str) -> bool {
    a.windows(b.len()).any(|w| is(w, b))
}

/// Whether `name` holds a word of `WORDS`.
pub fn secret_word(name: &[u8]) -> bool {
    WORDS.iter().any(|w| holds(name, w))
}

fn secret_param(name: &[u8], value: &[u8]) -> bool {
    // a second `?` or a `#` begins the name again
    let last = name.iter().rposition(|c| b"?#".contains(c)).map_or(name, |i| &name[i + 1..]);
    if LISTING.iter().any(|l| is(name, l)) {
        return false;
    }
    if let Some(p) = SIGNERS.iter().find(|p| last.len() >= p.len() && is(&last[..p.len()], p)) {
        return !OPEN.iter().any(|o| is(&last[p.len()..], o));
    }
    // a name written with escapes cannot be judged
    name.contains(&b'%')
        || secret_word(name)
        || EXACT.iter().any(|e| is(last, e))
        || nested(value)
}

/// Whether `value` is a URL of its own with a secret in it, escaped or not.
fn nested(value: &[u8]) -> bool {
    (value.contains(&b'=') || holds(value, "%3d") || holds(value, "%253d")) && NESTED.iter().any(|w| holds(value, w))
}

/// `u` into `put`, the password of every `scheme://user:password@host` in it as `with`: a password
/// with a `/` in it, not escaped, too, unless what stands before that `/` reads as a port.
fn passwords(mut u: &[u8], with: &[u8], put: &mut impl FnMut(&[u8])) {
    while let Some(s) = u.windows(3).position(|w| w == b"://") {
        let (scheme, rest) = u.split_at(s + 3);
        put(scheme);
        let mut end = rest.iter().position(|c| b"/?#".contains(c)).unwrap_or(rest.len());
        let host = &rest[..end];
        let port = host.iter().rposition(|&c| c == b':').map_or(host, |i| &host[i + 1..]);
        if !host.contains(&b'@') && !host.starts_with(b"[") && host.contains(&b':') && !port.iter().all(u8::is_ascii_digit) {
            // no host: the user and the start of the password
            end = rest.windows(3).position(|w| w == b"://").unwrap_or(rest.len());
        }
        u = rest;
        if let Some(at) = rest[..end].iter().rposition(|&c| c == b'@') {
            if let Some(colon) = rest[..at].iter().position(|&c| c == b':') {
                put(&rest[..=colon]);
                put(with);
                u = &rest[at..];
            }
        }
    }
    put(u);
}

/// `u`, a URL or a request's target, into `put` piece by piece, each secret's value as `with`.
pub fn url(u: &[u8], with: &[u8], put: &mut impl FnMut(&[u8])) {
    let Some(q) = u.iter().position(|c| b"?#".contains(c)) else { return passwords(u, with, put) };
    passwords(&u[..q], with, put);
    put(&u[q..=q]);
    for (i, param) in u[q + 1..].split(|&c| c == b'&').enumerate() {
        if i > 0 {
            put(b"&");
        }
        match param.iter().position(|&c| c == b'=') {
            Some(e) if secret_param(&param[..e], &param[e + 1..]) => {
                put(&param[..=e]);
                put(with);
            }
            _ => passwords(param, with, put),
        }
    }
}

/// The parameters that sign a URL or say who did, whatever stands beside them: AWS's signature
/// version 4 and Google's.
const SIGNS: [&str; 6] = ["x-amz-signature", "x-amz-credential", "x-amz-security-token", "x-amz-s3session-token", "x-goog-signature", "x-goog-credential"];
/// Whose `Signature` it is, in AWS's version 2, CloudFront's, and Google's: with one of these, or
/// `Expires`, beside it, the word is no name's own.
const SIGNERS_IDS: [&str; 3] = ["awsaccesskeyid", "googleaccessid", "key-pair-id"];
/// What a parameter that lets its holder in ends with (`private_token`, `x-oss-signature`,
/// `apiKey`): its value is taken where it is `long`. Tencent's `q-ak` is the signer's id.
const CREDENTIALS: [&str; 14] = ["token", "jwt", "signature", "sig", "credential", "credentials", "authorization", "auth", "password", "passwd", "secret", "key", "session", "q-ak"];
/// A value shorter is a name's own: every service's tokens and signatures are longer.
const LONG: usize = 16;

/// `s` with its percent escapes read.
fn unescaped(mut s: &[u8]) -> impl Iterator<Item = u8> + Clone + '_ {
    let hex = |c: u8| (c as char).to_digit(16);
    std::iter::from_fn(move || {
        let (c, n) = match *s {
            [] => return None,
            [b'%', a, b, ..] if hex(a).is_some() && hex(b).is_some() => ((hex(a)? * 16 + hex(b)?) as u8, 3),
            [c, ..] => (c, 1),
        };
        s = &s[n..];
        Some(c)
    })
}

/// Whether the end of `name`, a parameter's, is `want`, case ignored and its escapes read.
fn ends_with(name: &[u8], want: &str) -> bool {
    let n = unescaped(name).count();
    n >= want.len() && unescaped(name).skip(n - want.len()).map(|c| c.to_ascii_lowercase()).eq(want.bytes())
}

/// Whether `value` is long and not words and numbers alone (`train-images-0001`, a date): a run of
/// letters and digits in it is neither a word, with a number after it or none, nor a number.
fn long(value: &[u8]) -> bool {
    /// More letters than a word of a name has; fewer letters and digits than say anything.
    const WORD: usize = 15;
    const RUN: usize = 6;
    if unescaped(value).count() < LONG {
        return false;
    }
    let mut left = unescaped(value).peekable();
    while left.peek().is_some() {
        let (mut n, mut letters, mut upper, mut zone, mut first, mut mixed) = (0, 0, 0, 0, false, false);
        while let Some(c) = left.next().filter(u8::is_ascii_alphanumeric) {
            if c.is_ascii_alphabetic() {
                mixed |= letters < n;
                letters += 1;
                upper += c.is_ascii_uppercase() as usize;
                zone += b"TZ".contains(&c) as usize;
                first |= n == 0 && c.is_ascii_uppercase();
            }
            n += 1;
        }
        // a time is a number (20240102T101112Z)
        mixed &= n > 16 || zone < letters;
        let word = letters <= WORD && (upper == 0 || upper == letters || first && upper == 1);
        if n >= RUN && (mixed || !word) {
            return true;
        }
    }
    false
}

/// Whether `name`, a parameter's, is `want`, case ignored and its escapes read.
fn is_named(name: &[u8], want: &str) -> bool {
    unescaped(name).map(|c| c.to_ascii_lowercase()).eq(want.bytes())
}

/// How a name has the `?` of its URL: as it is, escaped (`urllib.parse.quote`, a cache's), escaped
/// twice, or as an `@` (wget's for Windows).
#[derive(Clone, Copy)]
enum Form {
    Plain,
    Escaped,
    Twice,
    At,
}

impl Form {
    fn next(self) -> Option<Form> {
        match self {
            Form::Plain => Some(Form::Escaped),
            Form::Escaped => Some(Form::Twice),
            Form::Twice => Some(Form::At),
            Form::At => None,
        }
    }

    /// Where the first of `of` stands in `s`, as it is or as this form has it, and its length.
    fn find(self, s: &[u8], of: &[u8]) -> Option<(usize, usize)> {
        let hex = |s: &[u8]| std::str::from_utf8(s.get(..2)?).ok().and_then(|h| u8::from_str_radix(h, 16).ok()).filter(|c| of.contains(c));
        (0..s.len()).find_map(|i| {
            let n = match self {
                _ if of.contains(&s[i]) => 1,
                Form::Escaped | Form::Twice if s[i] == b'%' && hex(&s[i + 1..]).is_some() => 3,
                Form::Twice if s[i..].starts_with(b"%25") && hex(&s[i + 3..]).is_some() => 5,
                _ => return None,
            };
            Some((i, n))
        })
    }

    /// `s` cut before each of `of` but at its beginning: a parameter and what ends it.
    fn params<'a>(self, mut s: &'a [u8], of: &'a [u8]) -> impl Iterator<Item = (&'a [u8], &'a [u8])> + 'a {
        std::iter::from_fn(move || {
            if s.is_empty() {
                return None;
            }
            let (at, n) = self.find(s, of).unwrap_or((s.len(), 0));
            let (param, end) = (&s[..at], &s[at..at + n]);
            s = &s[at + n..];
            Some((param, end))
        })
    }
}

/// `n`, a file's name, into `put` piece by piece, the value of each parameter that signs a URL or
/// lets its holder in as `with`: a download is named after its URL, and another file (`doc?key=17`)
/// after what it holds, so a secret's word is not enough, as it is in `url`.
pub fn file_name(n: &[u8], with: &[u8], put: &mut dyn FnMut(&[u8])) {
    name_as(Form::Plain, n, with, put)
}

fn name_as(form: Form, n: &[u8], with: &[u8], put: &mut dyn FnMut(&[u8])) {
    let begins: &[u8] = if matches!(form, Form::At) { b"@" } else { b"?" };
    let (at, len) = form.find(n, begins).unwrap_or((n.len(), 0));
    match form.next() {
        Some(next) => name_as(next, &n[..at], with, put),
        None => put(&n[..at]),
    }
    put(&n[at..at + len]);
    query(form, &n[at + len..], with, put);
}

fn query(form: Form, q: &[u8], with: &[u8], put: &mut dyn FnMut(&[u8])) {
    // what a parameter ends before
    let ends: &[u8] = if matches!(form, Form::At) { b"?&;#@" } else { b"?&;#" };
    let any = |of: &[&str]| form.params(q, ends).any(|(p, _)| form.find(p, b"=").is_some_and(|(e, _)| of.iter().any(|w| is_named(&p[..e], w))));
    let signed = any(&["signature"]) && (any(&SIGNERS_IDS) || any(&["expires"]));
    for (param, end) in form.params(q, ends) {
        match (form.find(param, b"="), form.next()) {
            (Some((e, n)), _) => {
                let (name, value) = (&param[..e], &param[e + n..]);
                let is = |of: &[&str]| of.iter().any(|w| is_named(name, w));
                let secret = is(&SIGNS) || signed && (is(&["signature"]) || is(&SIGNERS_IDS)) || (CREDENTIALS.iter().any(|w| ends_with(name, w)) || nested(value)) && long(value);
                put(&param[..e + n]);
                put(if secret { with } else { value });
            }
            // its `=` escaped, and then what is between the parameters may be too
            (None, Some(next)) if !matches!(next, Form::At) => query(next, param, with, put),
            _ => put(param),
        }
        put(end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(u: &str) -> String {
        let mut out = Vec::new();
        url(u.as_bytes(), b"R", &mut |p| out.extend_from_slice(p));
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn a_signed_url_keeps_its_object_and_loses_what_signs_it() {
        for (u, want) in [
            ("/b/k?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=A%2F1&X-Amz-Date=20261229T000000Z&X-Amz-Expires=60&X-Amz-SignedHeaders=host&X-Amz-Signature=ab", "/b/k?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=R&X-Amz-Date=20261229T000000Z&X-Amz-Expires=60&X-Amz-SignedHeaders=host&X-Amz-Signature=R"),
            ("/b/k?X-Amz-S3session-Token=t&x-amz-security-token=t&X-Goog-Signature=t&X-Amz-Later=t", "/b/k?X-Amz-S3session-Token=R&x-amz-security-token=R&X-Goog-Signature=R&X-Amz-Later=R"),
            ("https://acct.example/c/b?sv=2024&sp=r&sig=a%3D", "https://acct.example/c/b?sv=2024&sp=r&sig=R"),
            ("https://cdn.example/x?Expires=1&Signature=a&Key-Pair-Id=K", "https://cdn.example/x?Expires=1&Signature=R&Key-Pair-Id=R"),
            ("/b?list-type=2&max-keys=1000&prefix=tokens/&key-marker=a&partNumber=2&uploadId=u", "/b?list-type=2&max-keys=1000&prefix=tokens/&key-marker=a&partNumber=2&uploadId=u"),
            ("/b/k?X%2DAmz%2DSignature=a&uploads", "/b/k?X%2DAmz%2DSignature=R&uploads"),
            ("/login?next=https%3A%2F%2Fh%2Fk%3FX-Amz-Signature%3Dabc&a=1", "/login?next=R&a=1"),
            ("/login?next=/k?sig=abc", "/login?next=R"),
            ("https://h/cb#access_token=a&x=1", "https://h/cb#access_token=R&x=1"),
            ("https://u:p@h/x?proxy=http://v:q@h2/", "https://u:R@h/x?proxy=http://v:R@h2/"),
            ("http://u:p@a:1,http://u:p@b:2", "http://u:R@a:1,http://u:R@b:2"),
            ("http://user@h:80/a", "http://user@h:80/a"),
            ("s3://AK:abS3CR/zz@b/x", "s3://AK:R@b/x"),
            ("http://u:p/S3/CR@h,http://v:q@h", "http://u:R@h,http://v:R@h"),
            ("http://h:9000/a:b/c@d", "http://h:9000/a:b/c@d"),
            ("http://[::1]/a@b", "http://[::1]/a@b"),
            ("s3://b/a@b/c:d@e", "s3://b/a@b/c:d@e"),
            ("/plain", "/plain"),
            ("/b?&sig", "/b?&sig"),
        ] {
            assert_eq!(of(u), want);
        }
    }
}
