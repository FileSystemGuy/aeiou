//! The library preloaded into a real client (`DESIGN_REVIEW.md` §3.96, phase 2 of brief item
//! 54): the system's Python talking HTTP/1.1 to a server of the test's through each of libc's
//! socket calls the library hooks (`send` and `recv`, `write` and `read`, `writev` and `readv`,
//! `sendmsg` and `recvmsg`, `recvfrom`), a peek not taken for a head, and a forked child; every
//! head is in the log, each process's record too, and no secret header. `tests/capture_requests.rs`
//! of the runner takes it through `aeiou-trace capture`, TLS included.
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;

use aeiou_interpose::capture::{self as rec, decode, Record};

/// The library a test build leaves beside the test binary (`target/release/deps/`).
fn library() -> PathBuf {
    let p = std::env::current_exe().unwrap().parent().unwrap().join("libaeiou_capture.so");
    assert!(p.is_file(), "{}: not built", p.display());
    p
}

const CLIENT: &str = r#"
import ctypes, os, socket, ssl, sys, threading
port = int(sys.argv[1])
libc = ctypes.CDLL(None, use_errno=True)
def req(name):
    return b"GET /" + name + b" HTTP/1.1\r\nHost: h\r\nAuthorization: AWS4 secret\r\n\r\n"
def conn():
    return socket.create_connection(("127.0.0.1", port))
s = conn(); s.sendall(req(b"send")); s.recv(4096, socket.MSG_PEEK); s.recv(4096); s.close()
s = conn(); os.write(s.fileno(), req(b"write")); os.read(s.fileno(), 4096); s.close()
s = conn(); os.writev(s.fileno(), [b"GET /wr", b"itev HTTP/1.1\r\nHost: h\r\n\r\n"]); os.readv(s.fileno(), [bytearray(4096)]); s.close()
s = conn(); s.sendmsg([req(b"sendmsg")]); s.recvmsg(4096); s.close()
s = conn(); s.send(req(b"recvfrom")); s.recvfrom(4096); s.close()
s = conn(); s.sendto(req(b"sendto"), ("127.0.0.1", port)); s.recv(4096); s.close()
# the fortified forms a C program built with _FORTIFY_SOURCE calls, reached through ctypes
buf = ctypes.create_string_buffer(4096)
for chk in (b"__read_chk", b"__recv_chk", b"__recvfrom_chk"):
    s = conn(); s.sendall(req(chk))
    f = getattr(libc, chk.decode())
    if chk == b"__read_chk":
        n = f(s.fileno(), buf, 4096, 4096)
    elif chk == b"__recv_chk":
        n = f(s.fileno(), buf, 4096, 4096, 0)
    else:
        n = f(s.fileno(), buf, 4096, 4096, 0, None, None)
    assert n > 0, (chk, ctypes.get_errno())
    s.close()
# Python's ssl writes and reads with SSL_write_ex and SSL_read_ex; its server's heads are not a client's
cert, key = sys.argv[2], sys.argv[3]
sctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); sctx.load_cert_chain(cert, key)
lsn = socket.socket(); lsn.bind(("127.0.0.1", 0)); lsn.listen()
def serve():
    c, _ = lsn.accept()
    t = sctx.wrap_socket(c, server_side=True)
    t.recv(4096); t.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"); t.close()
th = threading.Thread(target=serve); th.start()
cctx = ssl._create_unverified_context()
t = cctx.wrap_socket(socket.create_connection(lsn.getsockname()))
t.sendall(req(b"tls")); t.recv(4096); t.close(); th.join()
pid = os.fork()
if pid == 0:
    s = conn(); s.sendall(req(b"child")); s.recv(4096); s.close()
    sys.exit(0)
os.waitpid(pid, 0)
"#;

#[test]
fn every_hooked_socket_call_records_its_head_and_each_process_its_start() {
    let (dir, log) = place("preload");
    let (cert, key) = (dir.join("cert.pem"), dir.join("key.pem"));
    let o = Command::new("openssl").args(["req", "-x509", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=localhost", "-days", "1", "-keyout"]).arg(&key).arg("-out").arg(&cert).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = server.local_addr().unwrap().port();
    let serving = std::thread::spawn(move || {
        for _ in 0..10 {
            let (mut c, _) = server.accept().unwrap();
            let mut got = Vec::new();
            let mut buf = [0u8; 1024];
            while !got.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = c.read(&mut buf).unwrap();
                assert!(n > 0, "the request's head never ended: {:?}", String::from_utf8_lossy(&got));
                got.extend_from_slice(&buf[..n]);
            }
            c.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nSet-Cookie: k=v\r\n\r\nok").unwrap();
        }
    });
    let o = Command::new("python3").args(["-c", CLIENT, &port.to_string()]).arg(&cert).arg(&key).env("LD_PRELOAD", library()).env("AEIOU_CAPTURE_LOG", &log).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    serving.join().unwrap();

    let mut records = Vec::new();
    let r = aeiou_interpose::log::read(&std::fs::read(&log).unwrap(), |k, p| records.push(decode(k, p))).unwrap();
    assert_eq!((r.dropped, r.torn), (0, 0));
    let parent = records.iter().find_map(|r| if let Record::Process { at, how: rec::LOADED, .. } = r { Some(at.pid) } else { None }).expect("the client's record");
    let child = records.iter().find_map(|r| if let Record::Process { at, how: rec::FORKED, ppid, .. } = r { Some((at.pid, *ppid)) } else { None }).expect("the fork's record");
    assert_eq!(child.1, parent);

    let connects: Vec<u16> = records.iter().filter_map(|r| if let Record::Connect { port, errno, .. } = r { assert_eq!(*errno, 0); Some(*port) } else { None }).collect();
    // ten to the test's server, and the TLS client's to the script's own
    assert_eq!(connects.iter().filter(|p| **p == port).count(), 10, "{connects:?}");
    assert_eq!(connects.len(), 11, "{connects:?}");
    let heads: Vec<(u32, u8, u8, i32, String)> = records.iter().filter_map(|r| if let Record::Head { at, dir, via, fd, text, .. } = r { Some((at.pid, *dir, *via, *fd, text.clone())) } else { None }).collect();
    let sent: Vec<&str> = heads.iter().filter(|h| h.1 == rec::SENT).map(|h| h.4.lines().next().unwrap()).collect();
    assert_eq!(sent, ["GET /send HTTP/1.1", "GET /write HTTP/1.1", "GET /writev HTTP/1.1", "GET /sendmsg HTTP/1.1", "GET /recvfrom HTTP/1.1", "GET /sendto HTTP/1.1", "GET /__read_chk HTTP/1.1", "GET /__recv_chk HTTP/1.1", "GET /__recvfrom_chk HTTP/1.1", "GET /tls HTTP/1.1", "GET /child HTTP/1.1"]);
    // one response each: the peek is not one, and the TLS server's own heads are not a client's
    let received: Vec<&(u32, u8, u8, i32, String)> = heads.iter().filter(|h| h.1 == rec::RECEIVED).collect();
    assert_eq!(received.len(), 11, "{heads:?}");
    assert!(received.iter().all(|h| h.4 == "HTTP/1.1 200 OK\nContent-Length: 2\n" || h.4 == "HTTP/1.1 200 OK\nContent-Length: 0\n"), "{heads:?}");
    // the TLS client's heads came through libssl, on the socket learned under the SSL call
    let tls: Vec<_> = heads.iter().filter(|h| h.2 == rec::VIA_SSL).collect();
    assert_eq!(tls.len(), 2, "{heads:?}");
    assert!(tls.iter().all(|h| h.3 >= 0), "{tls:?}");
    assert!(heads.iter().filter(|h| h.2 != rec::VIA_SSL).all(|h| h.2 == rec::VIA_SOCKET));
    assert_eq!(heads.iter().filter(|h| h.0 == child.0).count(), 2);
    assert!(heads.iter().all(|h| !h.4.contains("secret") && !h.4.contains("Authorization")), "{heads:?}");
}

/// TLS that no hooked SSL call wrote is told once a connection, by its `ClientHello` and by its first
/// data, however the calls cut it, and not by a handshake's end alone; HTTP/2 by its beginning; what is
/// neither (another protocol, an object's bytes that begin as a record does) by nothing.
#[test]
fn what_a_connection_sends_that_is_not_read_is_told_once() {
    let client = r#"
import os, socket, ssl
l = socket.create_server(("127.0.0.1", 0))
o = ssl.MemoryBIO()
try: ssl._create_unverified_context().wrap_bio(ssl.MemoryBIO(), o, server_hostname="store.example").do_handshake()
except ssl.SSLWantReadError: pass
hello = o.read(); rec = lambda n, kind=23: bytes([kind, 3, 3, n >> 8, n & 255]) + b"x" * n
def conn(*sent, by=lambda s, b: s.sendall(b)):
    s = socket.create_connection(l.getsockname())
    for b in sent: by(s, b)
    keep.append(s); return s
keep = []
conn(hello, rec(1, 20) + rec(69), rec(300), rec(300))
conn(hello, rec(69) + rec(52), by=lambda s, b: os.writev(s.fileno(), [b[:3], b[3:]]))
conn(hello, rec(69), rec(19)); conn(hello); conn(b"\x16\x03\x01\xff\xff object", rec(300)); conn(b"PING\r\n", rec(300))
conn(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n" + b"x" * 40)
"#;
    let (_dir, log) = place("notread");
    let o = Command::new("python3").args(["-c", client]).env("LD_PRELOAD", library()).env("AEIOU_CAPTURE_LOG", &log).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let (mut n, mut told) = (0, Vec::new());
    aeiou_interpose::log::read(&std::fs::read(&log).unwrap(), |k, p| match decode(k, p) {
        Record::Connect { .. } => n += 1,
        Record::Tls { what, name, .. } => told.push((n, what, name)),
        _ => (),
    })
    .unwrap();
    let hello = |n| (n, rec::HELLO, "store.example".to_string());
    let data = |n| (n, rec::DATA, String::new());
    assert_eq!(told, [hello(1), data(1), hello(2), data(2), hello(3), hello(4), data(7)]);
}

/// `src` compiled into `dir/out` by the C compiler Rust links with.
fn cc(dir: &Path, out: &str, src: &str, args: &[&str]) -> PathBuf {
    let (c, out) = (dir.join(format!("{out}.c")), dir.join(out));
    std::fs::write(&c, src).unwrap();
    let o = Command::new("cc").current_dir(dir).args(["-O2", "-w", "-o"]).arg(&out).arg(&c).args(args).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    out
}

const SHARED: [&str; 2] = ["-shared", "-fPIC"];

/// A directory removed when this is dropped, on a failed test's unwind too.
struct Gone(PathBuf);

impl Drop for Gone {
    fn drop(&mut self) {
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

/// A log of its own and a directory for `tag`'s files, neither there before.
fn place(tag: &str) -> (Gone, PathBuf) {
    let dir = std::env::temp_dir().join(format!("aeiou-capture-shim-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let log = dir.join("requests.bin");
    aeiou_interpose::log::create(&log, 1 << 20).unwrap();
    (Gone(dir), log)
}

const SSL_FUNCTIONS: &str = "int SSL_read(void *s, void *b, int n) { return 0; } int SSL_write(void *s, const void *b, int n) { return 0; } int SSL_get_fd(void *s) { return -1; }\n\
int SSL_read_ex(void *s, void *b, unsigned long n, unsigned long *g) { return 0; } int SSL_write_ex(void *s, const void *b, unsigned long n, unsigned long *g) { return 0; }\n";

/// The first SSL calls of a thread, through a libssl loaded `RTLD_LOCAL` as CPython loads its
/// own, while another thread loads and unloads: neither may wait for the other for good.
#[test]
fn a_first_ssl_call_and_another_thread_s_dlopen_never_wait_for_each_other() {
    let (dir, log) = place("dlopen");
    cc(&dir, "libssl.so", SSL_FUNCTIONS, &SHARED);
    cc(&dir, "other.so", "int other(void) { return 1; }", &SHARED);
    // many objects to walk, as a Python job has
    for i in 0..150 {
        std::fs::copy(dir.join("other.so"), dir.join(format!("l{i}.so"))).unwrap();
    }
    let plug = "int SSL_read(void *, void *, int); int SSL_write(void *, const void *, int); int SSL_read_ex(void *, void *, unsigned long, unsigned long *); int SSL_write_ex(void *, const void *, unsigned long, unsigned long *);\n\
void go(void) { char b[8]; unsigned long g; SSL_read(0, b, 1); SSL_write(0, b, 1); SSL_read_ex(0, b, 1, &g); SSL_write_ex(0, b, 1, &g); }";
    cc(&dir, "plug.so", plug, &["-shared", "-fPIC", "-L.", "-l:libssl.so", "-Wl,-rpath,$ORIGIN"]);
    let main = "#include <dlfcn.h>\n#include <pthread.h>\n#include <stdio.h>\nstatic volatile int started;\n\
static void *imports(void *a) { started = 1; for (int i = 0; i < 300; i++) { void *h = dlopen(\"./other.so\", RTLD_NOW); if (h) dlclose(h); } return 0; }\n\
int main(void) { for (int i = 0; i < 150; i++) { char n[64]; sprintf(n, \"./l%d.so\", i); if (!dlopen(n, RTLD_NOW)) return 2; }\n\
void *p = dlopen(\"./plug.so\", RTLD_NOW | RTLD_LOCAL); if (!p) { puts(dlerror()); return 2; } void (*go)(void) = (void (*)(void))dlsym(p, \"go\");\n\
pthread_t t; pthread_create(&t, 0, imports, 0); while (!started); go(); pthread_join(t, 0); return 0; }";
    let main = cc(&dir, "main", main, &["-ldl", "-lpthread"]);
    // it hung in one run of four
    for i in 0..40 {
        let mut c = Command::new(&main).current_dir(&dir).env("LD_PRELOAD", library()).env("AEIOU_CAPTURE_LOG", &log).spawn().unwrap();
        let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
        let status = loop {
            if let Some(s) = c.try_wait().unwrap() {
                break s;
            }
            if std::time::Instant::now() > end {
                let _ = c.kill();
                let _ = c.wait();
                panic!("run {i}: still waiting after 20 s");
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        assert!(status.success(), "run {i}: {status}");
    }
}

/// A libssl by its shape: an `SSL`'s second word is its own library's method table, and each
/// function returns the library's `ID`, or minus it on another library's connection.
const LIBSSL: &str = "#include <stdio.h>\n#include <stdlib.h>\n#ifdef PAD\nint pad(int a) { volatile int x = a; x += a * 3; x ^= a; x += a * 5; x ^= a * 7; x += a * 9; return x; }\n#endif\n\
static const int method[4] = {ID, ID, ID, ID}; struct ssl { long version; const int *method; long rest[8]; };\n\
void *SSL_new(void *ctx) { struct ssl *s = calloc(1, sizeof *s); s->version = 0x303; s->method = method; return s; }\n\
void SSL_free(void *s) { if (s) printf(\"free %d\\n\", ((struct ssl *)s)->method != method ? -ID : ID); free(s); }\n\
int SSL_get_fd(const void *s) { return -1; }\n\
int SSL_write(void *s, const void *b, int n) { return s && ((struct ssl *)s)->method != method ? -ID : ID; }\n\
int SSL_read(void *s, void *b, int n) { return SSL_write(s, b, n); }\n\
int SSL_write_ex(void *s, const void *b, size_t n, size_t *w) { return SSL_write(s, b, 1); }\n\
int SSL_read_ex(void *s, void *b, size_t n, size_t *g) { *g = 0; return SSL_write(s, b, 1); }\n";

/// A caller of the libssl it is linked to: each function in turn, on its own connection, on
/// none, and as a tail call (at `-O2`), whose return address is its caller's.
const CALLER: &str = "#include <stddef.h>\nvoid *SSL_new(void *); void SSL_free(void *); int SSL_write(void *, const void *, int); int SSL_read(void *, void *, int); int SSL_write_ex(void *, const void *, size_t, size_t *); int SSL_read_ex(void *, void *, size_t, size_t *);\n\
void *fresh(void) { return SSL_new(0); }\n\
int drop(void *s) { SSL_free(s); SSL_free(0); return 0; }\n\
int tail(void *s) { return SSL_write(s, \"x\", 1); }\n\
int all(void *s) { size_t g; char b[4]; int a = SSL_write(s, \"x\", 1), c = SSL_read(s, b, 1), d = SSL_write_ex(s, \"x\", 1, &g), e = SSL_read_ex(s, b, 1, &g); return a == c && c == d && d == e ? a : -1; }\n";

/// Each caller of a process with two libssls reaches the one it would without the library: by
/// its connection, by itself where there is none, through a tail call from an object linked to
/// the other, and in a libssl loaded where one was unloaded.
#[test]
fn with_two_libssls_every_call_reaches_its_callers_own() {
    let (dir, log) = place("two-ssl");
    for (name, args) in [("libssla.so", vec!["-DID=111"]), ("libsslb.so", vec!["-DID=222"]), ("libsslc.so", vec!["-DID=333", "-DPAD"])] {
        cc(&dir, name, LIBSSL, &[&SHARED[..], &args].concat());
    }
    for x in ["a", "b", "c"] {
        cc(&dir, &format!("plug{x}.so"), CALLER, &["-shared", "-fPIC", "-L.", &format!("-l:libssl{x}.so"), "-Wl,-rpath,$ORIGIN"]);
    }
    // an object of the first's that calls into the second
    let outer = "int SSL_write(void *, const void *, int); int own(void) { return SSL_write(0, \"x\", 1); } int over(int (*f)(void *), void *s) { int r = f(s); return r + 0 * own(); }";
    cc(&dir, "outer.so", outer, &["-shared", "-fPIC", "-L.", "-l:libssla.so", "-Wl,-rpath,$ORIGIN"]);
    let main = "#include <dlfcn.h>\n#include <stdio.h>\nstatic void *lib(const char *n) { void *h = dlopen(n, RTLD_NOW | RTLD_LOCAL); if (!h) puts(dlerror()); return h; }\n\
int main(void) { void *a = lib(\"./pluga.so\"), *b = lib(\"./plugb.so\"), *o = lib(\"./outer.so\"), *s;\n\
#define F(h, n) ((int (*)(void *))dlsym(h, n))\n#define NEW(h) (((void *(*)(void))dlsym(h, \"fresh\"))())\n\
printf(\"own %d %d\\n\", F(a, \"all\")(NEW(a)), F(b, \"all\")(NEW(b)));\n\
printf(\"none %d %d\\n\", F(a, \"all\")(0), F(b, \"all\")(0));\n\
printf(\"tail %d\\n\", ((int (*)(void *, void *))dlsym(o, \"over\"))(dlsym(b, \"tail\"), NEW(b)));\n\
for (int i = 0; i < 3; i++) { const char *n = i % 2 ? \"./plugb.so\" : \"./plugc.so\"; dlclose(b); b = lib(n); printf(\"again %d %d\\n\", F(b, \"all\")(NEW(b)), F(b, \"tail\")(NEW(b))); }\n\
F(a, \"drop\")(NEW(a)); F(b, \"drop\")(NEW(b)); return 0; }";
    let main = cc(&dir, "main", main, &["-ldl"]);
    let run = |lib: Option<PathBuf>| {
        let mut c = Command::new(&main);
        c.current_dir(&dir).env("AEIOU_CAPTURE_LOG", &log);
        if let Some(l) = lib {
            c.env("LD_PRELOAD", l);
        }
        let o = c.output().unwrap();
        assert!(o.status.success(), "{o:?}");
        String::from_utf8(o.stdout).unwrap()
    };
    let want = "own 111 222\nnone 111 222\ntail 222\nagain 333 333\nagain 222 222\nagain 333 333\nfree 111\nfree 333\n";
    assert_eq!(run(None), want, "without the library");
    assert_eq!(run(Some(library())), want);
    // the user's own preloaded hook of it, after this library, is still called
    let hook = cc(&dir, "hook.so", "int SSL_write(void *s, const void *b, int n) { return 7; }", &SHARED);
    let both = format!("{}:{}", library().display(), hook.display());
    let plain = run(Some(hook));
    assert!(plain.starts_with("own 7 7\nnone 7 7\ntail 7\n"), "{plain}");
    assert_eq!(run(Some(both.into())), plain);
}

/// Four requests on one connection, a `vfork` child that closes it and runs a program before
/// the third (Python's `subprocess`, `posix_spawn`): the child shares this library's memory,
/// not the descriptors, and the parent's connection is still one.
#[test]
fn a_vfork_child_closing_descriptors_leaves_the_parent_s_sockets_known() {
    let (dir, log) = place("vfork");
    let main = "#define _GNU_SOURCE\n#include <arpa/inet.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <sys/socket.h>\n#include <sys/wait.h>\n#include <unistd.h>\n\
int main(int c, char **v) { struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(atoi(v[1])), .sin_addr.s_addr = htonl(0x7f000001)}; int s = socket(AF_INET, SOCK_STREAM, 0), st; char b[999];\n\
if (connect(s, (void *)&a, sizeof a)) return 1;\n\
for (int i = 0; i < 4; i++) { if (i == 2) { pid_t p = vfork(); if (!p) { close(s); execl(\"/bin/true\", \"true\", (char *)0); _exit(1); } waitpid(p, &st, 0); }\n\
int n = sprintf(b, \"GET /k%d HTTP/1.1\\r\\nHost: h\\r\\n\\r\\n\", i); if (write(s, b, n) != n || read(s, b, sizeof b) <= 0) return 2; }\n\
return 0; }";
    let main = cc(&dir, "main", main, &[]);
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = server.local_addr().unwrap().port();
    let serving = std::thread::spawn(move || {
        let (mut c, _) = server.accept().unwrap();
        let mut buf = [0u8; 1024];
        while c.read(&mut buf).unwrap() > 0 {
            c.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n").unwrap();
        }
    });
    let o = Command::new(&main).arg(port.to_string()).env("LD_PRELOAD", library()).env("AEIOU_CAPTURE_LOG", &log).output().unwrap();
    assert!(o.status.success(), "{o:?}");
    serving.join().unwrap();
    let mut heads = Vec::new();
    aeiou_interpose::log::read(&std::fs::read(&log).unwrap(), |k, p| {
        if let Record::Head { text, .. } = decode(k, p) {
            heads.push(text.lines().next().unwrap().to_string());
        }
    })
    .unwrap();
    let want: Vec<String> = (0..4).flat_map(|i| [format!("GET /k{i} HTTP/1.1"), "HTTP/1.1 200 OK".into()]).collect();
    assert_eq!(heads, want);
}

/// A C client's beginning: a listener of its own on a loopback port, `conn` a connection to it
/// (its server's end in `*c`), and `H` a request's head.
const LOOPBACK: &str = "#define _GNU_SOURCE\n#include <arpa/inet.h>\n#include <errno.h>\n#include <fcntl.h>\n#include <linux/close_range.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <sys/mman.h>\n#include <sys/socket.h>\n#include <sys/uio.h>\n#include <unistd.h>\n\
static int lsn; static struct sockaddr_in a;\n\
static void start(void) { socklen_t l = sizeof a; a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(0x7f000001); lsn = socket(AF_INET, SOCK_STREAM, 0); if (bind(lsn, (void *)&a, l) || listen(lsn, 64) || getsockname(lsn, (void *)&a, &l)) exit(9); }\n\
static int conn(int *c) { int s = socket(AF_INET, SOCK_STREAM, 0); if (connect(s, (void *)&a, sizeof a)) exit(8); *c = accept(lsn, 0, 0); return s; }\n\
#define H(n) \"GET /\" n \" HTTP/1.1\\r\\nHost: h\\r\\n\\r\\n\"\n";

/// `body`, a C program's after `LOOPBACK`, run without the library and with it: it must succeed
/// and print the same both times. The first line of each head the library recorded.
fn alike(tag: &str, body: &str) -> Vec<String> {
    let (dir, log) = place(tag);
    let main = cc(&dir, "main", &format!("{LOOPBACK}{body}"), &[]);
    let run = |c: &mut Command| {
        let o = c.output().unwrap();
        assert!(o.status.success(), "{o:?}");
        String::from_utf8(o.stdout).unwrap()
    };
    let plain = run(&mut Command::new(&main));
    assert_eq!(run(Command::new(&main).env("LD_PRELOAD", library()).env("AEIOU_CAPTURE_LOG", &log)), plain);
    let mut heads = Vec::new();
    aeiou_interpose::log::read(&std::fs::read(&log).unwrap(), |k, p| {
        if let Record::Head { text, .. } = decode(k, p) {
            heads.push(text.lines().next().unwrap_or("").to_string());
        }
    })
    .unwrap();
    heads
}

#[test]
fn a_connect_leaves_errno_as_the_real_one_does() {
    let body = "int main(void) { int s, c; start(); errno = EIO; s = conn(&c); printf(\"%d\\n\", errno);\n\
s = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0); connect(s, (void *)&a, sizeof a); printf(\"%d\\n\", errno); return errno != EINPROGRESS; }";
    assert_eq!(alike("errno", body), Vec::<String>::new());
}

/// `go`: the outgoing calls by number, the vector ones in two halves.
const GO: &str = "static ssize_t go(int how, int s, void *b, size_t n) { struct iovec v[2] = {{b, n / 2}, {(char *)b + n / 2, n - n / 2}}; struct msghdr m = {.msg_iov = v, .msg_iovlen = 2};\n\
switch (how) { case 0: return write(s, b, n); case 1: return send(s, b, n, 0); case 2: return sendto(s, b, n, 0, 0, 0); case 3: return writev(s, v, 2); default: return sendmsg(s, &m, 0); } }\n";

/// Each outgoing call made on a full socket until it is drained, then with more than it takes
/// at once: a request is one the kernel took, not each try.
#[test]
fn a_send_the_kernel_refused_is_no_request() {
    let body = "static char z[65536], big[32 << 20];\n\
int main(void) { start(); for (int how = 0; how < 5; how++) { int c, s = conn(&c); char h[99]; int n = sprintf(h, H(\"k%d\"), how); fcntl(s, F_SETFL, O_NONBLOCK); fcntl(c, F_SETFL, O_NONBLOCK);\n\
while (send(s, z, sizeof z, 0) > 0); while (send(s, z, 1, 0) > 0);\n\
for (int i = 0; i < 3; i++) printf(\"%zd %d\\n\", go(how, s, h, n), errno);\n\
ssize_t r; do { while (read(c, z, sizeof z) > 0); usleep(1000); memset(z, 0, sizeof z); r = go(how, s, h, n); } while (r < 0); printf(\"%zd\\n\", r);\n\
sprintf(big, H(\"part%d\"), how); r = go(how, s, big, sizeof big); printf(\"%d\\n\", r > 0 && r < sizeof big); close(s); close(c); }\n\
return 0; }";
    let want: Vec<String> = (0..5).flat_map(|k| [format!("GET /k{k} HTTP/1.1"), format!("GET /part{k} HTTP/1.1")]).collect();
    assert_eq!(alike("refused", &format!("{GO}{body}")), want);
}

/// A buffer that cannot be read is the kernel's to refuse.
#[test]
fn a_send_of_a_bad_buffer_is_refused_and_not_a_crash() {
    let body = "int main(void) { start(); char *bad = mmap(0, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); int c, s = conn(&c);\n\
for (int how = 0; how < 5; how++) { ssize_t r = go(how, s, bad, 100); printf(\"%zd %d\\n\", r, errno); if (r != -1 || errno != EFAULT) return 1; } return 0; }";
    assert_eq!(alike("bad", &format!("{GO}{body}")), Vec::<String>::new());
}

/// A request on each kind of duplicate of a connected socket, the last of them with the socket
/// closed, is seen; a file put over a socket's number is no socket.
#[test]
fn a_duplicate_of_a_socket_is_one_and_what_replaces_a_socket_is_not() {
    let body = "int main(void) { start(); int c, s = conn(&c), d[5]; d[0] = dup(s); d[1] = dup2(s, 100); d[2] = dup3(s, 101, O_CLOEXEC); d[3] = fcntl(s, F_DUPFD, 200); d[4] = fcntl(s, F_DUPFD_CLOEXEC, 300);\n\
printf(\"%d %d %d %d\\n\", d[1], d[2], d[3], d[4]); close(s); char h[99]; for (int i = 0; i < 5; i++) { int n = sprintf(h, H(\"k%d\"), i); if (write(d[i], h, n) != n) return 1; }\n\
int f = memfd_create(\"f\", 0); dup2(f, d[1]); if (write(d[1], H(\"file\"), 9) != 9) return 2;\n\
errno = 0; printf(\"%d %d\\n\", dup(-1), errno); printf(\"%d %d\\n\", fcntl(f, F_SETFD, FD_CLOEXEC), fcntl(f, F_GETFD)); return 0; }";
    let want: Vec<String> = (0..5).map(|k| format!("GET /k{k} HTTP/1.1")).collect();
    assert_eq!(alike("dup", body), want);
}

/// Every hooked call that carries bytes, made by a signal handler on a stack of 8 KiB
/// (`SIGSTKSZ` on Linux for decades), a guard page under it: a request in two pieces, its answer
/// read back in two, and a line that is no HTTP (a crash handler's to syslog).
#[test]
fn a_handler_on_a_small_signal_stack_sends_and_receives() {
    let body = "#include <signal.h>\nstatic int how, s, bad;\n\
static ssize_t in(int how, void *b, size_t n) { struct iovec v[2] = {{b, 20}, {(char *)b + 20, n - 20}}; struct msghdr m = {.msg_iov = v, .msg_iovlen = 2};\n\
switch (how) { case 0: return read(s, b, n); case 1: return recv(s, b, n, 0); case 2: return recvfrom(s, b, n, 0, 0, 0); case 3: return readv(s, v, 2); default: return recvmsg(s, &m, 0); } }\n\
static void handler(int sig) { char h[] = H(\"k0\"), b[64]; h[6] = '0' + how; if (go(how, s, h, sizeof h - 1) != sizeof h - 1 || in(how, b, sizeof b) != 38 || go(how, s, \"<11>app: a line\", 15) != 15) bad = 1; }\n\
int main(void) { start(); char *g = mmap(0, 4 * 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); mprotect(g + 4096, 8192, PROT_READ | PROT_WRITE); stack_t k = {.ss_sp = g + 4096, .ss_size = 8192};\n\
struct sigaction sa = {.sa_handler = handler, .sa_flags = SA_ONSTACK}; if (sigaltstack(&k, 0) || sigaction(SIGUSR1, &sa, 0)) return 1;\n\
for (how = 0; how < 5; how++) { int c; s = conn(&c); if (send(c, \"HTTP/1.1 200 OK\\r\\nContent-Length: 0\\r\\n\\r\\n\", 38, 0) != 38) return 2; raise(SIGUSR1); close(s); close(c); }\n\
printf(\"%d\\n\", bad); return bad; }";
    let want: Vec<String> = (0..5).flat_map(|k| [format!("GET /k{k} HTTP/1.1"), "HTTP/1.1 200 OK".into()]).collect();
    assert_eq!(alike("altstack", &format!("{GO}{body}")), want);
}

/// A socket closed by another call than `close`: a file that gets its number is no socket.
#[test]
fn a_socket_closed_by_any_of_libc_s_calls_is_one_no_more() {
    let body = "int main(void) { start(); for (int how = 0; how < 3; how++) { int c, s = conn(&c); char h[99]; int n = sprintf(h, H(\"k%d\"), how); if (write(s, h, n) != n) return 1;\n\
if (how == 0) fclose(fdopen(s, \"r+\")); else if (how == 1) { if (close_range(s, s, CLOSE_RANGE_CLOEXEC) || write(s, H(\"kept\"), 31) != 31) return 2; close_range(s, s, 0); } else { c = dup2(c, 300); closefrom(s); }\n\
int f = memfd_create(\"f\", 0); if (f > s || dup2(f, s) != s || write(s, H(\"file\"), 31) != 31) return 3; printf(\"%d\\n\", fcntl(300, F_GETFD)); }\n\
return 0; }";
    assert_eq!(alike("closed", body), ["GET /k0 HTTP/1.1", "GET /k1 HTTP/1.1", "GET /kept HTTP/1.1", "GET /k2 HTTP/1.1"]);
}

/// Requests sent with `Expect`, one after another on a connection, each answer read `k` bytes a
/// call by each kind of call, its body too: each answer is seen once, be it a last one at once
/// (200, 403 and 503 with a body that looks like an answer) or a `100` and then a last one. After
/// each, a `GET` with no `Expect` read whole, then its body, a byte a call, full of answers: that is
/// not searched. Last, connections closed in the middle of a head, more than there are buffers.
#[test]
fn the_answer_to_a_request_that_expects_one_is_seen_in_pieces_of_any_size() {
    let body = "static ssize_t in(int how, int s, char *b, size_t n) { struct iovec v[2] = {{b, n / 2}, {b + n / 2, n - n / 2}}; struct msghdr m = {.msg_iov = v, .msg_iovlen = 2};\n\
switch (how) { case 0: return read(s, b, n); case 1: return recv(s, b, n, 0); case 2: return recvfrom(s, b, n, 0, 0, 0); case 3: return readv(s, v, 2); default: return recvmsg(s, &m, 0); } }\n\
#define OK \"HTTP/1.1 200 OK\\r\\nContent-Length: 0\\r\\n\\r\\n\"\n#define GO \"HTTP/1.1 100 Continue\\r\\n\\r\\n\"\n#define BODY \"HTTP/1.1 299 no\\r\\n\\r\\n\"\n\
#define PUT \"PUT /k HTTP/1.1\\r\\nHost: h\\r\\nexpect: 100-continue\\r\\nContent-Length: 0\\r\\n\\r\\n\"\n\
static const char *ans[] = {OK, \"HTTP/1.1 403 Forbidden\\r\\nContent-Length: 19\\r\\n\\r\\n\" BODY, GO OK, GO GO \"HTTP/1.1 503 Slow Down\\r\\nContent-Length: 19\\r\\n\\r\\n\" BODY};\n\
static int all(int how, int s, int k, int n) { char b[4096]; for (int r; n > 0; n -= r) { r = in(how, s, b, k < n ? k : n); if (r <= 0) return 1; } return 0; }\n\
int main(void) { start(); int c, s = conn(&c); char z[4096]; if (sizeof BODY != 20) return 9;\n\
for (int how = 0; how < 5; how++) for (int k = 1; k < 7; k = 2 * k + (k < 2)) for (int i = 0; i < 4; i++) { int n = strlen(ans[i]), g = strlen(\"HTTP/1.1 200 OK\\r\\nTransfer-Encoding: chunked\\r\\n\\r\\n\");\n\
if (send(s, PUT, sizeof PUT - 1, 0) < 0 || send(c, ans[i], n, 0) != n || all(how, s, k, n)) return 1;\n\
if (send(s, H(\"get\"), 30, 0) != 30 || send(c, \"HTTP/1.1 200 OK\\r\\nTransfer-Encoding: chunked\\r\\n\\r\\n\" BODY BODY, g + 38, 0) != g + 38 || all(how, s, g, g) || all(how, s, 1, 38)) return 2; }\n\
for (int i = 0; i < 200; i++) { int d, t = conn(&d); if (send(t, PUT, sizeof PUT - 1, 0) < 0 || send(d, OK, 9, 0) != 9 || all(0, t, 1, 9)) return 3; if (i % 2) close(t); else dup2(s, t); close(d); }\n\
if (send(s, PUT, sizeof PUT - 1, 0) < 0 || send(c, \"HTTP/1.1 201 Created\\r\\n\\r\\n\", 24, 0) != 24 || all(0, s, 1, 24)) return 4; puts(\"done\"); return 0; }";
    let (put, get, ok, go) = ("PUT /k HTTP/1.1", "GET /get HTTP/1.1", "HTTP/1.1 200 OK", "HTTP/1.1 100 Continue");
    let round = [put, ok, get, ok, put, "HTTP/1.1 403 Forbidden", get, ok, put, go, ok, get, ok, put, go, go, "HTTP/1.1 503 Slow Down", get, ok];
    let mut want: Vec<String> = round.repeat(15).iter().map(|s| s.to_string()).collect();
    want.extend(vec![put.to_string(); 201]);
    want.push("HTTP/1.1 201 Created".into());
    assert_eq!(alike("expect", body), want);
}

/// A client that discards each answer's body with `MSG_TRUNC`, which leaves the buffer as it
/// was, the answer's head in it: no answer more, and the next head is where it is due.
#[test]
fn a_receive_that_discards_its_bytes_is_no_answer_again() {
    let body = "static char z[40000]; int main(void) { start(); int c, s = conn(&c); char b[4096]; const char *a = \"HTTP/1.1 200 OK\\r\\nContent-Length: 40000\\r\\n\\r\\n\"; int n = strlen(a);\n\
for (int i = 0; i < 3; i++) { if (send(s, H(\"k\"), 28, 0) != 28 || send(c, a, n, 0) != n || send(c, z, sizeof z, 0) != sizeof z || recv(s, b, n, 0) != n) return 1;\n\
struct iovec v = {b, 4096}; struct msghdr m = {.msg_iov = &v, .msg_iovlen = 1}; for (int left = sizeof z; left > 0;) { v.iov_len = left < 4096 ? left : 4096; int r = left % 3 ? recv(s, b, v.iov_len, MSG_TRUNC) : recvmsg(s, &m, MSG_TRUNC); if (r <= 0) return 2; left -= r; } }\n\
printf(\"%.15s\\n\", b); return 0; }";
    assert_eq!(alike("discard", body), ["GET /k HTTP/1.1", "HTTP/1.1 200 OK"].repeat(3));
}
