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
        || ((value.contains(&b'=') || holds(value, "%3d") || holds(value, "%253d")) && NESTED.iter().any(|w| holds(value, w)))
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
/// What stands beside the `sig` of an Azure SAS: its version, its end, what it permits.
const SAS: [&str; 3] = ["sv", "se", "sp"];

/// Whether `name`, a parameter's, is `want`, case ignored and its escapes read.
fn is_named(name: &[u8], want: &str) -> bool {
    let hex = |c: &u8| (*c as char).to_digit(16);
    let (mut at, mut left) = (0, want.bytes());
    while at < name.len() {
        let c = match name[at..] {
            [b'%', ref a, ref b, ..] => hex(a).zip(hex(b)).map(|(a, b)| (a * 16 + b) as u8),
            _ => None,
        };
        at += if c.is_some() { 3 } else { 1 };
        if left.next() != Some(c.unwrap_or(name[at - 1]).to_ascii_lowercase()) {
            return false;
        }
    }
    left.next().is_none()
}

/// `n`, a file's name, into `put` piece by piece, the value of each parameter that signs a URL as
/// `with`: a download is named after its URL, and another file (`doc?key=17`) after what it holds,
/// so only what the signers' own parameters say is taken, and not a secret's words as in `url`.
pub fn file_name(n: &[u8], with: &[u8], put: &mut impl FnMut(&[u8])) {
    let Some(q) = n.iter().position(|&c| c == b'?') else { return put(n) };
    let params = || n[q + 1..].split(|c| b"?&".contains(c)).filter_map(|p| p.iter().position(|&c| c == b'=').map(|e| &p[..e]));
    let any = |of: &[&str]| params().any(|p| of.iter().any(|w| is_named(p, w)));
    let (signed, sas) = (any(&["signature"]) && (any(&SIGNERS_IDS) || any(&["expires"])), any(&SAS));
    put(&n[..=q]);
    for param in n[q + 1..].split_inclusive(|c| b"?&".contains(c)) {
        let (body, end) = if param.ends_with(b"&") || param.ends_with(b"?") { param.split_at(param.len() - 1) } else { (param, &[][..]) };
        let e = body.iter().position(|&c| c == b'=').unwrap_or(body.len());
        let is = |of: &[&str]| e < body.len() && of.iter().any(|w| is_named(&body[..e], w));
        if is(&SIGNS) || signed && (is(&["signature"]) || is(&SIGNERS_IDS)) || sas && is(&["sig"]) {
            put(&body[..=e]);
            put(with);
        } else {
            put(body);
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
