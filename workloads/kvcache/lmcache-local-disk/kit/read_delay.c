/* A storage read made slow, for a capture of LMCache's server on storage slower than the
 * lab's: an LD_PRELOAD library that sleeps before the first `read` of every file opened
 * under one of the given directories. A block-level throttle (cgroup `io.max`, `dm-delay`)
 * does not slow a load whose pages the page cache holds, and needs root; this needs neither.
 *
 *   cc -O2 -shared -fPIC -o read_delay.so read_delay.c
 *   READ_DELAY_ROOTS=DIR[:DIR...] READ_DELAY_MS=N [READ_DELAY_LOG=FILE] LD_PRELOAD=./read_delay.so COMMAND
 *
 * READ_DELAY_MS milliseconds (0 or unset: none) are slept once per open file, before its
 * first `read` of more than zero bytes: LMCache's `fs_native` adapter opens a chunk file and
 * reads it whole, so the sleep is the latency of one load, whatever the number of `read`
 * calls it takes. Only `open` (with `open64`) and `read` are interposed for it, the two the adapter's
 * library imports (`lmcache_fs`, LMCache 0.5.5); a file opened another way (`openat`, `fopen`)
 * is not delayed, and neither is a `stat` or a `write`. `close` is, to forget a file closed unread,
 * a store's: until 2026-12-30 the first `read` of a pipe or a socket given its descriptor next was
 * delayed and counted in its place. At exit the
 * count of delayed files and the nanoseconds slept are appended to READ_DELAY_LOG, by every process
 * with a delay set: `files 0` in all of them is a root that no file was opened under.
 * It changes when a read returns and nothing else: a solution could do the same under the
 * unmodified application, which is the suite's test for what belongs to the storage.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define FDS 65536
static atomic_char pending[FDS];            /* 1: opened under a root, not yet read */
static atomic_long files, slept_ns;
static long delay_ns = -1;
static const char *roots;

static void setup(void) {
    const char *ms = getenv("READ_DELAY_MS");
    roots = getenv("READ_DELAY_ROOTS");
    delay_ns = ms ? atol(ms) * 1000000L : 0;
}

static int under_a_root(const char *path) {
    if (!roots || !path) return 0;
    for (const char *r = roots; *r;) {
        size_t n = strcspn(r, ":");
        size_t len = n;
        while (len && r[len - 1] == '/') len--;     /* `DIR/` is DIR, and `/` every absolute path */
        if (n && strncmp(path, r, len) == 0 && (path[len] == '/' || (len && path[len] == 0))) return 1;
        r += n + (r[n] == ':');
    }
    return 0;
}

static int opened(const char *path, int fd) {
    if (delay_ns < 0) setup();
    if (fd >= 0 && fd < FDS) pending[fd] = delay_ns > 0 && under_a_root(path);
    return fd;
}

#define MODE(flags, mode) \
    if (flags & (O_CREAT | O_TMPFILE)) { va_list ap; va_start(ap, flags); mode = va_arg(ap, mode_t); va_end(ap); }

int open(const char *path, int flags, ...) {
    static int (*real)(const char *, int, ...);
    if (!real) real = dlsym(RTLD_NEXT, "open");
    mode_t mode = 0;
    MODE(flags, mode)
    return opened(path, real(path, flags, mode));
}

int open64(const char *path, int flags, ...) {      /* what Python's os.open calls */
    static int (*real)(const char *, int, ...);
    if (!real) real = dlsym(RTLD_NEXT, "open64");
    mode_t mode = 0;
    MODE(flags, mode)
    return opened(path, real(path, flags, mode));
}

ssize_t read(int fd, void *buf, size_t count) {
    static ssize_t (*real)(int, void *, size_t);
    if (!real) real = dlsym(RTLD_NEXT, "read");
    if (count && fd >= 0 && fd < FDS && atomic_exchange(&pending[fd], 0)) {
        struct timespec t = {delay_ns / 1000000000L, delay_ns % 1000000000L};
        while (nanosleep(&t, &t)) ;
        files++; slept_ns += delay_ns;
    }
    return real(fd, buf, count);
}

int close(int fd) {
    static int (*real)(int);
    if (!real) real = dlsym(RTLD_NEXT, "close");
    if (fd >= 0 && fd < FDS) pending[fd] = 0;      /* before the descriptor can be another's */
    return real(fd);
}

__attribute__((destructor)) static void report(void) {
    const char *log = getenv("READ_DELAY_LOG");
    if (delay_ns < 0) setup();
    if (!log || delay_ns <= 0) return;
    FILE *f = fopen(log, "a");
    if (f) { fprintf(f, "pid %d files %ld slept_ns %ld\n", (int)getpid(), (long)files, (long)slept_ns); fclose(f); }
}
