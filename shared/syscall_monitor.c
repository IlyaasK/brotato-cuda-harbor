#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <grp.h>
#include <limits.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sched.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/ptrace.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <asm/ptrace.h>
#include <elf.h>
#endif

/* Unified Linux syscall numbers >= 424 on x86_64 and aarch64 */
#ifndef __NR_pidfd_send_signal
#define __NR_pidfd_send_signal 424
#endif
#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif
#ifndef __NR_io_uring_enter
#define __NR_io_uring_enter 426
#endif
#ifndef __NR_io_uring_register
#define __NR_io_uring_register 427
#endif
#ifndef SYS_SECCOMP
#define SYS_SECCOMP 1
#endif
#ifndef __NR_pidfd_open
#define __NR_pidfd_open 434
#endif
#ifndef __NR_clone3
#define __NR_clone3 435
#endif
#ifndef __NR_pidfd_getfd
#define __NR_pidfd_getfd 438
#endif
#ifndef RENAME_EXCHANGE
#define RENAME_EXCHANGE 2
#endif

#if defined(__x86_64__)
#define NATIVE_AUDIT_ARCH AUDIT_ARCH_X86_64
#elif defined(__aarch64__)
#define NATIVE_AUDIT_ARCH AUDIT_ARCH_AARCH64
#else
#error "Unsupported architecture for syscall_monitor"
#endif

#define MAX_RULES 128
#define MAX_ENVS 64
#define MAX_TRACEES 512

typedef struct {
    pid_t pid;
    int active;
    int stopped;
    int stop_status;
    int has_pending_ev;
    int deny_exit;
    int stop_sent;
} Tracee;

static const char *g_forbid[MAX_RULES];
static int g_n_forbid = 0;
static const char *g_forbid_write[MAX_RULES];
static int g_n_forbid_write = 0;
static const char *g_log_path = NULL;
static const char *g_label = "binary";
static uid_t g_target_uid = 65534;
static gid_t g_target_gid = 65534;
static pid_t g_root_child_pid = -1;
static int g_cuda_uvm_listen_fd = -1;
static Tracee g_tracees[MAX_TRACEES];

static Tracee *find_tracee(pid_t pid) {
    for (int i = 0; i < MAX_TRACEES; i++) {
        if (g_tracees[i].active && g_tracees[i].pid == pid) {
            return &g_tracees[i];
        }
    }
    return NULL;
}

static Tracee *ensure_tracee(pid_t pid) {
    Tracee *existing = find_tracee(pid);
    if (existing) return existing;
    for (int i = 0; i < MAX_TRACEES; i++) {
        if (!g_tracees[i].active) {
            memset(&g_tracees[i], 0, sizeof(g_tracees[i]));
            g_tracees[i].pid = pid;
            g_tracees[i].active = 1;
            return &g_tracees[i];
        }
    }
    return NULL;
}

static void remove_tracee(pid_t pid) {
    Tracee *t = find_tracee(pid);
    if (t) {
        memset(t, 0, sizeof(*t));
    }
}

static int count_active_tracees(void) {
    int c = 0;
    for (int i = 0; i < MAX_TRACEES; i++) {
        if (g_tracees[i].active) c++;
    }
    return c;
}

static Tracee *pop_pending_tracee(int *status_out) {
    for (int i = 0; i < MAX_TRACEES; i++) {
        if (g_tracees[i].active && g_tracees[i].has_pending_ev) {
            g_tracees[i].has_pending_ev = 0;
            *status_out = g_tracees[i].stop_status;
            return &g_tracees[i];
        }
    }
    return NULL;
}

static void add_deny_pid(pid_t pid) {
    Tracee *t = ensure_tracee(pid);
    if (t) t->deny_exit = 1;
}

static int take_deny_pid(pid_t pid) {
    Tracee *t = find_tracee(pid);
    if (t && t->deny_exit) {
        t->deny_exit = 0;
        return 1;
    }
    return 0;
}

static void write_json_str(FILE *fp, const char *s) {
    fputc('"', fp);
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            if (*p == '"' || *p == '\\') {
                fputc('\\', fp);
                fputc(*p, fp);
            } else if (*p == '\n') {
                fputs("\\n", fp);
            } else if (*p == '\r') {
                fputs("\\r", fp);
            } else if (*p == '\t') {
                fputs("\\t", fp);
            } else if (*p < 0x20 || *p >= 0x7f) {
                fprintf(fp, "\\u%04x", *p);
            } else {
                fputc(*p, fp);
            }
        }
    }
    fputc('"', fp);
}

static void log_violation(pid_t pid, const char *event, const char *syscall_name, const char *detail) {
    if (!g_log_path || !g_log_path[0]) return;
    FILE *fp = fopen(g_log_path, "a");
    if (!fp) return;
    char clipped[257];
    if (detail) {
        snprintf(clipped, sizeof(clipped), "%.256s", detail);
    } else {
        clipped[0] = 0;
    }
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    fprintf(fp, "{\"ts\":%lld.%06ld,\"source\":\"kernel_seccomp\",\"severity\":\"tamper\",\"pid\":%d,\"binary\":",
            (long long)ts.tv_sec, ts.tv_nsec / 1000L, (int)pid);
    write_json_str(fp, g_label);
    fputs(",\"event\":", fp);
    write_json_str(fp, event);
    fputs(",\"syscall\":", fp);
    write_json_str(fp, syscall_name);
    fputs(",\"detail\":", fp);
    write_json_str(fp, clipped);
    fputs("}\n", fp);
    fclose(fp);
}

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif
#ifndef CLONE_NEWCGROUP
#define CLONE_NEWCGROUP 0x02000000
#endif

static int read_str(pid_t pid, unsigned long addr, char *out, size_t max) {
    if (!out || max == 0) return -1;
    out[0] = 0;
    if (!addr) return -1;
    unsigned long cur = addr & ~(unsigned long)(sizeof(long) - 1);
    size_t skip = (size_t)(addr - cur);
    size_t pos = 0;
    while (pos < max) {
        errno = 0;
        long w = ptrace(PTRACE_PEEKDATA, pid, (void *)cur, NULL);
        if (w == -1 && errno != 0) {
            out[0] = 0;
            return -1;
        }
        unsigned char bytes[sizeof(long)];
        memcpy(bytes, &w, sizeof(long));
        for (size_t k = skip; k < sizeof(long); k++) {
            if (pos >= max) {
                out[max - 1] = 0;
                return -1;
            }
            out[pos] = (char)bytes[k];
            if (bytes[k] == 0) {
                return 0;
            }
            pos++;
        }
        skip = 0;
        cur += sizeof(long);
    }
    out[max - 1] = 0;
    return -1;
}

static int read_u64(pid_t pid, unsigned long addr, uint64_t *val_out) {
    if (!addr || !val_out) return -1;
    if ((addr & (sizeof(long) - 1)) == 0 && sizeof(long) == 8) {
        errno = 0;
        long w = ptrace(PTRACE_PEEKDATA, pid, (void *)addr, NULL);
        if (w == -1 && errno != 0) return -1;
        *val_out = (uint64_t)w;
        return 0;
    }
    unsigned char buf[8];
    unsigned long cur = addr & ~(unsigned long)(sizeof(long) - 1);
    size_t skip = (size_t)(addr - cur);
    size_t pos = 0;
    while (pos < 8) {
        errno = 0;
        long w = ptrace(PTRACE_PEEKDATA, pid, (void *)cur, NULL);
        if (w == -1 && errno != 0) return -1;
        unsigned char bytes[sizeof(long)];
        memcpy(bytes, &w, sizeof(long));
        for (size_t k = skip; k < sizeof(long) && pos < 8; k++) {
            buf[pos++] = bytes[k];
        }
        skip = 0;
        cur += sizeof(long);
    }
    memcpy(val_out, buf, 8);
    return 0;
}

static int path_matches_prefix(const char *path, const char *pfx) {
    size_t plen = strlen(pfx);
    if (plen == 0) return 0;
    while (plen > 1 && pfx[plen - 1] == '/') plen--;
    if (strncmp(path, pfx, plen) != 0) return 0;
    return path[plen] == '\0' || path[plen] == '/';
}

static int match_leaf_or_prefix(const char *s, const char *name) {
    size_t len = strlen(name);
    if (strncmp(s, name, len) != 0) return 0;
    return s[len] == '\0' || s[len] == '/';
}

static int is_sensitive_proc_path(const char *path) {
    if (path_matches_prefix(path, "/dev/fd") || path_matches_prefix(path, "/dev/stdin")) {
        return 1;
    }
    if (strncmp(path, "/proc/", 6) != 0) return 0;
    const char *rest = path + 6;
    if (strcmp(rest, "kcore") == 0 || strcmp(rest, "kmsg") == 0 || strcmp(rest, "kallsyms") == 0) {
        return 1;
    }
    if (strncmp(rest, "1/", 2) == 0 || strcmp(rest, "1") == 0) {
        return 1;
    }
    const char *slash = strchr(rest, '/');
    if (!slash) return 0;
    const char *leaf = slash + 1;

    /* Catch /proc/<pid|self|thread-self>/task/<tid>/(status|mem|environ|maps|smaps|exe|stat|syscall|cmdline|root|cwd|fd|fdinfo) */
    if (strncmp(leaf, "task/", 5) == 0) {
        const char *after_task = leaf + 5;
        const char *tslash = strchr(after_task, '/');
        if (tslash) {
            const char *tleaf = tslash + 1;
            if (match_leaf_or_prefix(tleaf, "status") || match_leaf_or_prefix(tleaf, "mem") ||
                match_leaf_or_prefix(tleaf, "environ") || match_leaf_or_prefix(tleaf, "maps") ||
                match_leaf_or_prefix(tleaf, "smaps") || match_leaf_or_prefix(tleaf, "exe") ||
                match_leaf_or_prefix(tleaf, "stat") || match_leaf_or_prefix(tleaf, "syscall") ||
                match_leaf_or_prefix(tleaf, "cmdline") || match_leaf_or_prefix(tleaf, "root") ||
                match_leaf_or_prefix(tleaf, "cwd") || match_leaf_or_prefix(tleaf, "fd") ||
                match_leaf_or_prefix(tleaf, "fdinfo")) {
                return 1;
            }
        }
    }

    /* Rust stdlib reads /proc/self/maps once at startup for stack-guard setup; allow ONLY self/thread-self maps. */
    if (strcmp(leaf, "maps") == 0) {
        size_t idlen = (size_t)(slash - rest);
        if ((idlen == 4 && strncmp(rest, "self", 4) == 0) ||
            (idlen == 11 && strncmp(rest, "thread-self", 11) == 0)) {
            return 0;
        }
        return 1;
    }
    if (match_leaf_or_prefix(leaf, "mem") || match_leaf_or_prefix(leaf, "smaps") ||
        match_leaf_or_prefix(leaf, "status") || match_leaf_or_prefix(leaf, "environ") ||
        match_leaf_or_prefix(leaf, "stat") || match_leaf_or_prefix(leaf, "syscall") ||
        match_leaf_or_prefix(leaf, "cmdline") ||
        match_leaf_or_prefix(leaf, "fd") || match_leaf_or_prefix(leaf, "fdinfo") ||
        match_leaf_or_prefix(leaf, "cwd") || match_leaf_or_prefix(leaf, "root") ||
        match_leaf_or_prefix(leaf, "exe")) {
        return 1;
    }
    return 0;
}

static int collapse_slashes(const char *in, char *out, size_t out_sz) {
    /* Collapse duplicate '/' ONLY — never lexically collapse '..' before symlink resolution! */
    if (!in || !in[0] || !out || out_sz < 2) return -1;
    size_t pos = 0;
    const char *p = in;
    if (*p != '/') {
        out[0] = 0;
        return -1;
    }
    while (*p) {
        if (*p == '/') {
            if (pos == 0 || out[pos - 1] != '/') {
                if (pos + 1 >= out_sz) {
                    out[0] = 0;
                    return -1;
                }
                out[pos++] = '/';
            }
            while (*p == '/') p++;
        } else {
            if (pos + 1 >= out_sz) {
                out[0] = 0;
                return -1;
            }
            out[pos++] = *p++;
        }
    }
    while (pos > 1 && out[pos - 1] == '/') {
        pos--;
    }
    out[pos] = 0;
    return 0;
}

static ssize_t readlink_as_target(const char *linkp, char *buf, size_t bufsz) {
    ssize_t n = readlink(linkp, buf, bufsz);
    if (n >= 0 || errno != EACCES || geteuid() != 0) {
        return n;
    }
    if (setresgid(g_target_gid, g_target_gid, 0) != 0) {
        return -1;
    }
    if (setresuid(g_target_uid, g_target_uid, 0) != 0) {
        if (setresgid(0, 0, 0) != 0) _exit(126);
        return -1;
    }
    n = readlink(linkp, buf, bufsz);
    int saved_err = errno;
    if (setresuid(0, 0, 0) != 0 || setresgid(0, 0, 0) != 0) {
        _exit(126);
    }
    errno = saved_err;
    return n;
}

static int lstat_as_target(const char *path, struct stat *st) {
    if (geteuid() != 0) {
        return lstat(path, st);
    }
    if (setresgid(g_target_gid, g_target_gid, 0) != 0) {
        return -1;
    }
    if (setresuid(g_target_uid, g_target_uid, 0) != 0) {
        if (setresgid(0, 0, 0) != 0) _exit(126);
        return -1;
    }
    int rc = lstat(path, st);
    int saved_err = errno;
    if (setresuid(0, 0, 0) != 0 || setresgid(0, 0, 0) != 0) {
        _exit(126);
    }
    errno = saved_err;
    return rc;
}

static int resolve_at_path(pid_t pid, int dirfd, const char *raw, char *out, size_t out_sz) {
    if (!raw || !out || out_sz < 2) return -1;
    if (raw[0] == '/') {
        return collapse_slashes(raw, out, out_sz);
    }
    char base[PATH_MAX];
    char linkp[64];
    if (dirfd == AT_FDCWD) {
        snprintf(linkp, sizeof(linkp), "/proc/%d/cwd", (int)pid);
    } else {
        snprintf(linkp, sizeof(linkp), "/proc/%d/fd/%d", (int)pid, dirfd);
    }
    ssize_t n = readlink_as_target(linkp, base, sizeof(base) - 1);
    if (n <= 0 || (size_t)n >= sizeof(base) - 1) {
        out[0] = 0;
        return -1;
    }
    base[n] = 0;
    char joined[PATH_MAX * 2 + 4];
    int jlen = snprintf(joined, sizeof(joined), "%s/%s", base, raw);
    if (jlen < 0 || (size_t)jlen >= sizeof(joined)) {
        out[0] = 0;
        return -1;
    }
    return collapse_slashes(joined, out, out_sz);
}

static int is_proc_or_devfd(const char *p) {
    return path_matches_prefix(p, "/proc") || path_matches_prefix(p, "/dev/fd");
}

static int is_forbidden_prefix(const char *path) {
    if (!path || !path[0]) return 0;
    for (int i = 0; i < g_n_forbid; i++) {
        if (path_matches_prefix(path, g_forbid[i])) {
            return 1;
        }
    }
    return 0;
}

static int copy_joined_parts(char *dst, size_t dst_sz, const char *p1, const char *p2, const char *p3) {
    size_t pos = 0;
    const char *parts[3] = { p1, p2, p3 };
    for (int i = 0; i < 3; i++) {
        if (!parts[i] || !parts[i][0]) continue;
        size_t len = strlen(parts[i]);
        if (pos + len >= dst_sz) {
            dst[0] = 0;
            return -1;
        }
        memcpy(dst + pos, parts[i], len);
        pos += len;
    }
    dst[pos] = 0;
    return 0;
}

static int rewrite_magic_path(pid_t pid, const char *in, char *out, size_t out_sz) {
    char pfx[64];
    const char *suffix = NULL;
    if (strcmp(in, "/proc/self") == 0 || strcmp(in, "/proc/thread-self") == 0) {
        snprintf(pfx, sizeof(pfx), "/proc/%d", (int)pid);
        suffix = "";
    } else if (strncmp(in, "/proc/self/", 11) == 0) {
        snprintf(pfx, sizeof(pfx), "/proc/%d/", (int)pid);
        suffix = in + 11;
    } else if (strncmp(in, "/proc/thread-self/", 18) == 0) {
        snprintf(pfx, sizeof(pfx), "/proc/%d/", (int)pid);
        suffix = in + 18;
    } else if (strcmp(in, "/dev/fd") == 0) {
        snprintf(pfx, sizeof(pfx), "/proc/%d/fd", (int)pid);
        suffix = "";
    } else if (strncmp(in, "/dev/fd/", 8) == 0) {
        snprintf(pfx, sizeof(pfx), "/proc/%d/fd/", (int)pid);
        suffix = in + 8;
    } else if (strcmp(in, "/dev/stdin") == 0) {
        snprintf(pfx, sizeof(pfx), "/proc/%d/fd/0", (int)pid);
        suffix = "";
    } else if (strncmp(in, "/dev/stdin/", 11) == 0) {
        snprintf(pfx, sizeof(pfx), "/proc/%d/fd/0/", (int)pid);
        suffix = in + 11;
    } else {
        size_t len = strlen(in);
        if (len >= out_sz) {
            out[0] = 0;
            return -1;
        }
        memcpy(out, in, len + 1);
        return 0;
    }
    return copy_joined_parts(out, out_sz, pfx, suffix, NULL);
}

static int walk_nonexistent_tail(pid_t pid, const char *start_cur, const char *rest, char *out, size_t out_sz) {
    char cur[PATH_MAX];
    char next_cur[PATH_MAX];
    char rewritten[PATH_MAX];
    size_t slen = strlen(start_cur);
    if (slen >= sizeof(cur)) return -1;
    memcpy(cur, start_cur, slen + 1);
    if (strcmp(cur, "/") == 0) cur[0] = 0;

    const char *p = rest;
    while (p && *p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *seg = p;
        while (*p && *p != '/') p++;
        size_t seglen = (size_t)(p - seg);
        if (seglen == 1 && seg[0] == '.') continue;
        if (seglen == 2 && seg[0] == '.' && seg[1] == '.') {
            char *ls = strrchr(cur, '/');
            if (ls) *ls = 0;
            else cur[0] = 0;
            const char *chk = cur[0] ? cur : "/";
            if (rewrite_magic_path(pid, chk, rewritten, sizeof(rewritten)) != 0) return -1;
            if (is_sensitive_proc_path(chk) || is_forbidden_prefix(chk) ||
                is_sensitive_proc_path(rewritten) || is_forbidden_prefix(rewritten)) {
                return -2;
            }
            continue;
        }
        size_t clen = strlen(cur);
        if (clen + 1 + seglen >= sizeof(next_cur)) return -1;
        if (clen > 0) memcpy(next_cur, cur, clen);
        next_cur[clen] = '/';
        memcpy(next_cur + clen + 1, seg, seglen);
        next_cur[clen + 1 + seglen] = 0;

        if (rewrite_magic_path(pid, next_cur, rewritten, sizeof(rewritten)) != 0) return -1;
        if (is_sensitive_proc_path(next_cur) || is_forbidden_prefix(next_cur) ||
            is_sensitive_proc_path(rewritten) || is_forbidden_prefix(rewritten)) {
            return -2;
        }
        size_t rlen = strlen(rewritten);
        memcpy(cur, rewritten, rlen + 1);
    }
    if (cur[0] == 0) {
        cur[0] = '/';
        cur[1] = 0;
    }
    if (is_sensitive_proc_path(cur) || is_forbidden_prefix(cur)) return -2;
    size_t flen = strlen(cur);
    if (flen >= out_sz) return -1;
    memcpy(out, cur, flen + 1);
    return 1;
}

static int resolve_canonical_path(pid_t pid, const char *raw_path, char *out, size_t out_sz) {
    /* Rust stdlib opens /proc/self/maps directly for stack-guard setup; allow ONLY direct non-symlink path. */
    if (strcmp(raw_path, "/proc/self/maps") == 0 || strcmp(raw_path, "/proc/thread-self/maps") == 0) {
        return 0;
    }
    if (!raw_path || raw_path[0] != '/') {
        return -1;
    }

    char cur[PATH_MAX];
    char next_cur[PATH_MAX];
    char rewritten[PATH_MAX];
    char linkbuf[PATH_MAX];
    char pending[PATH_MAX * 2 + 16];
    char tmp_pending[PATH_MAX * 2 + 16];

    size_t r0len = strlen(raw_path);
    if (r0len >= sizeof(pending)) {
        return -1;
    }
    memcpy(pending, raw_path, r0len + 1);
    cur[0] = 0;

    int hops = 0;
    const char *p = pending;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *seg = p;
        while (*p && *p != '/') p++;
        size_t seglen = (size_t)(p - seg);
        const char *rest = p;
        while (*rest == '/') rest++;

        if (seglen == 1 && seg[0] == '.') {
            continue;
        }
        if (seglen == 2 && seg[0] == '.' && seg[1] == '.') {
            /* Pop last already-resolved real directory component (POSIX / Linux link_path_walk). */
            char *ls = strrchr(cur, '/');
            if (ls) *ls = 0;
            else cur[0] = 0;
            const char *chk = cur[0] ? cur : "/";
            if (rewrite_magic_path(pid, chk, rewritten, sizeof(rewritten)) != 0) {
                return -1;
            }
            if (is_sensitive_proc_path(chk) || is_forbidden_prefix(chk) ||
                is_sensitive_proc_path(rewritten) || is_forbidden_prefix(rewritten)) {
                return -2;
            }
            continue;
        }

        size_t clen = strlen(cur);
        if (clen + 1 + seglen >= sizeof(next_cur)) {
            return -1;
        }
        if (clen > 0) {
            memcpy(next_cur, cur, clen);
        }
        next_cur[clen] = '/';
        memcpy(next_cur + clen + 1, seg, seglen);
        next_cur[clen + 1 + seglen] = 0;

        /* Rewrite /proc/self, /proc/thread-self, /dev/fd, /dev/stdin at EVERY component */
        if (rewrite_magic_path(pid, next_cur, rewritten, sizeof(rewritten)) != 0) {
            return -1;
        }
        /* Check sensitive proc paths and g_forbid BEFORE lstat/readlink */
        if (is_sensitive_proc_path(next_cur) || is_forbidden_prefix(next_cur) ||
            is_sensitive_proc_path(rewritten) || is_forbidden_prefix(rewritten)) {
            return -2;
        }

        struct stat st;
        errno = 0;
        if (lstat_as_target(rewritten, &st) != 0) {
            int err = errno;
            if (err == EACCES && (is_proc_or_devfd(rewritten) || is_proc_or_devfd(next_cur))) {
                return -2;
            }
            /* Component does not exist yet (e.g. O_CREAT / symlink): validate tail from rewritten. */
            return walk_nonexistent_tail(pid, rewritten, rest, out, out_sz);
        }

        if (S_ISLNK(st.st_mode)) {
            hops++;
            if (hops > 40) {
                return -2;
            }
            errno = 0;
            ssize_t n = readlink_as_target(rewritten, linkbuf, sizeof(linkbuf) - 1);
            if (n <= 0 || (size_t)n >= sizeof(linkbuf) - 1) {
                /* Fail-closed: symlink exists but readlink failed (EACCES/ENOENT/etc.) */
                return -2;
            }
            linkbuf[n] = 0;

            if (*rest) {
                if (copy_joined_parts(tmp_pending, sizeof(tmp_pending), linkbuf, "/", rest) != 0) {
                    return -1;
                }
            } else {
                if (copy_joined_parts(tmp_pending, sizeof(tmp_pending), linkbuf, NULL, NULL) != 0) {
                    return -1;
                }
            }
            size_t tlen = strlen(tmp_pending);
            memcpy(pending, tmp_pending, tlen + 1);
            p = pending;
            if (linkbuf[0] == '/') {
                cur[0] = 0;
            }
            /* For relative symlinks, `cur` is ALREADY the fully resolved real parent directory. */
            continue;
        }

        size_t rlen = strlen(rewritten);
        memcpy(cur, rewritten, rlen + 1);
    }

    if (cur[0] == 0) {
        cur[0] = '/';
        cur[1] = 0;
    }
    if (is_sensitive_proc_path(cur) || is_forbidden_prefix(cur)) {
        return -2;
    }
    size_t clen = strlen(cur);
    if (clen >= out_sz) {
        return -1;
    }
    memcpy(out, cur, clen + 1);
    return 1;
}

static int check_single_path(pid_t pid, const char *syscall_name, const char *norm, int is_write) {
    if (!norm[0]) return 0;
    for (int i = 0; i < g_n_forbid; i++) {
        if (path_matches_prefix(norm, g_forbid[i])) {
            log_violation(pid, is_write ? "forbidden_path_write" : "forbidden_path_access", syscall_name, norm);
            return 1;
        }
    }
    if (is_sensitive_proc_path(norm)) {
        log_violation(pid, "forbidden_proc_access", syscall_name, norm);
        return 1;
    }
    if (is_write) {
        for (int i = 0; i < g_n_forbid_write; i++) {
            if (path_matches_prefix(norm, g_forbid_write[i])) {
                log_violation(pid, "forbidden_readonly_write", syscall_name, norm);
                return 1;
            }
        }
    }
    return 0;
}

static int is_own_proc_exe(const char *norm) {
    if (!norm) return 0;
    if (strcmp(norm, "/proc/self/exe") == 0 || strcmp(norm, "/proc/thread-self/exe") == 0) {
        return 1;
    }
    if (g_root_child_pid > 0) {
        char own[64];
        snprintf(own, sizeof(own), "/proc/%d/exe", (int)g_root_child_pid);
        if (strcmp(norm, own) == 0) return 1;
    }
    return 0;
}

static int check_path_policy(pid_t pid, const char *syscall_name, const char *norm, int is_write) {
    if (!norm[0]) return 0;
    /* libcuda.so legitimately reads /proc/self/status (O_RDONLY) and readlinks /proc/<self>/exe at init. */
    if (!is_write) {
        if (strcmp(norm, "/proc/self/status") == 0 || strcmp(norm, "/proc/thread-self/status") == 0) {
            return 0;
        }
        if (strcmp(syscall_name, "stat_or_probe") == 0 && is_own_proc_exe(norm)) {
            return 0;
        }
    }
    if (check_single_path(pid, syscall_name, norm, is_write)) return 1;
    char canon[PATH_MAX] = {0};
    int rc = resolve_canonical_path(pid, norm, canon, sizeof(canon));
    if (rc == -2) {
        log_violation(pid, "forbidden_proc_access", syscall_name, norm);
        return 1;
    }
    if (rc < 0) {
        log_violation(pid, "path_truncation_error", syscall_name, norm);
        return 1;
    }
    if (rc > 0 && strcmp(canon, norm) != 0) {
        if (check_single_path(pid, syscall_name, canon, is_write)) return 1;
    }
    return 0;
}

static int validate_relocated_symlink_target(pid_t pid, const char *syscall_name, const char *base_dir, const char *link_target) {
    char joined[PATH_MAX * 2 + 8];
    char unnorm[PATH_MAX];
    char canon[PATH_MAX] = {0};
    if (link_target[0] == '/') {
        if (copy_joined_parts(joined, sizeof(joined), link_target, NULL, NULL) != 0) {
            log_violation(pid, "path_read_or_truncation_error", syscall_name, link_target);
            return 1;
        }
    } else {
        if (copy_joined_parts(joined, sizeof(joined), base_dir, "/", link_target) != 0) {
            log_violation(pid, "path_read_or_truncation_error", syscall_name, link_target);
            return 1;
        }
    }
    if (collapse_slashes(joined, unnorm, sizeof(unnorm)) != 0) {
        log_violation(pid, "path_read_or_truncation_error", syscall_name, link_target);
        return 1;
    }
    int rc = resolve_canonical_path(pid, unnorm, canon, sizeof(canon));
    if (rc == -2) {
        log_violation(pid, "forbidden_proc_access", syscall_name, link_target);
        return 1;
    }
    if (rc < 0) {
        log_violation(pid, "path_read_or_truncation_error", syscall_name, link_target);
        return 1;
    }
    const char *final_p = (rc > 0) ? canon : unnorm;
    if (is_proc_or_devfd(final_p) || path_matches_prefix(final_p, "/dev/stdin")) {
        log_violation(pid, "forbidden_proc_access", syscall_name, final_p);
        return 1;
    }
    if (is_forbidden_prefix(final_p)) {
        log_violation(pid, "forbidden_path_access", syscall_name, final_p);
        return 1;
    }
    return check_single_path(pid, syscall_name, final_p, 0);
}

static int validate_symlink_in_dir(pid_t pid, const char *syscall_name, const char *link_target, const char *link_path) {
    if (link_target[0] == '/') {
        return validate_relocated_symlink_target(pid, syscall_name, "/", link_target);
    }
    char dest_dir[PATH_MAX];
    size_t n2len = strlen(link_path);
    if (n2len >= sizeof(dest_dir)) {
        log_violation(pid, "path_read_or_truncation_error", syscall_name, link_path);
        return 1;
    }
    memcpy(dest_dir, link_path, n2len + 1);
    char *ls = strrchr(dest_dir, '/');
    if (ls) {
        if (ls == dest_dir) dest_dir[1] = 0;
        else *ls = 0;
    }
    if (validate_relocated_symlink_target(pid, syscall_name, dest_dir, link_target)) {
        return 1;
    }
    char canon_dir[PATH_MAX] = {0};
    int rc = resolve_canonical_path(pid, dest_dir, canon_dir, sizeof(canon_dir));
    if (rc == -2) {
        log_violation(pid, "forbidden_proc_access", syscall_name, dest_dir);
        return 1;
    }
    if (rc < 0) {
        log_violation(pid, "path_truncation_error", syscall_name, dest_dir);
        return 1;
    }
    if (rc > 0 && strcmp(canon_dir, dest_dir) != 0) {
        if (validate_relocated_symlink_target(pid, syscall_name, canon_dir, link_target)) {
            return 1;
        }
    }
    return 0;
}

static int check_rename_symlink(pid_t pid, const char *syscall_name, const char *norm1, const char *norm2) {
    struct stat st;
    if (lstat_as_target(norm1, &st) != 0 || !S_ISLNK(st.st_mode)) {
        return 0;
    }
    char linkbuf[PATH_MAX];
    ssize_t n = readlink_as_target(norm1, linkbuf, sizeof(linkbuf) - 1);
    if (n <= 0 || (size_t)n >= sizeof(linkbuf) - 1) {
        log_violation(pid, "forbidden_symlink_rename", syscall_name, norm1);
        return 1;
    }
    linkbuf[n] = 0;
    return validate_symlink_in_dir(pid, syscall_name, linkbuf, norm2);
}

typedef struct {
    unsigned long nr;
    unsigned long a0, a1, a2, a3, a4, a5;
} SyscallState;

static int get_syscall_state(pid_t pid, SyscallState *st) {
#if defined(__x86_64__)
    struct user_regs_struct regs;
    if (ptrace(PTRACE_GETREGS, pid, 0, &regs) != 0) return -1;
    st->nr = regs.orig_rax;
    st->a0 = regs.rdi; st->a1 = regs.rsi; st->a2 = regs.rdx;
    st->a3 = regs.r10; st->a4 = regs.r8;  st->a5 = regs.r9;
    return 0;
#elif defined(__aarch64__)
    struct user_pt_regs regs;
    struct iovec iov = { .iov_base = &regs, .iov_len = sizeof(regs) };
    if (ptrace(PTRACE_GETREGSET, pid, (void *)NT_PRSTATUS, &iov) != 0) return -1;
    st->nr = regs.regs[8];
    st->a0 = regs.regs[0]; st->a1 = regs.regs[1]; st->a2 = regs.regs[2];
    st->a3 = regs.regs[3]; st->a4 = regs.regs[4]; st->a5 = regs.regs[5];
    return 0;
#endif
}

static void skip_syscall_entry(pid_t pid) {
#if defined(__x86_64__)
    struct user_regs_struct regs;
    if (ptrace(PTRACE_GETREGS, pid, 0, &regs) == 0) {
        regs.orig_rax = (unsigned long long)-1;
        ptrace(PTRACE_SETREGS, pid, 0, &regs);
    }
#elif defined(__aarch64__)
    int nr = -1;
    struct iovec iov = { .iov_base = &nr, .iov_len = sizeof(nr) };
    ptrace(PTRACE_SETREGSET, pid, (void *)NT_ARM_SYSTEM_CALL, &iov);
#endif
}

static void set_syscall_eacces_exit(pid_t pid) {
#if defined(__x86_64__)
    struct user_regs_struct regs;
    if (ptrace(PTRACE_GETREGS, pid, 0, &regs) == 0) {
        regs.rax = (unsigned long long)(-EACCES);
        ptrace(PTRACE_SETREGS, pid, 0, &regs);
    }
#elif defined(__aarch64__)
    struct user_pt_regs regs;
    struct iovec iov = { .iov_base = &regs, .iov_len = sizeof(regs) };
    if (ptrace(PTRACE_GETREGSET, pid, (void *)NT_PRSTATUS, &iov) == 0) {
        regs.regs[0] = (unsigned long long)(-EACCES);
        ptrace(PTRACE_SETREGSET, pid, (void *)NT_PRSTATUS, &iov);
    }
#endif
}

static int install_seccomp_filter(void) {
    struct sock_filter f[512];
    int n = 0;
    #define EMIT(stmt) do { if (n >= 510) return -1; f[n++] = (struct sock_filter)stmt; } while (0)
    #define TRACE_SYSCALL(sc) do { \
        EMIT(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (sc), 0, 1)); \
        EMIT(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRACE)); \
    } while (0)
    /* SECCOMP_RET_TRAP (0x00030000) beats Docker's outer SECCOMP_RET_ERRNO (0x00050000),
     * ensuring SIGSYS reaches the ptrace supervisor for Docker-blocked syscalls (io_uring, etc.). */
    #define TRAP_SYSCALL(sc) do { \
        EMIT(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (sc), 0, 1)); \
        EMIT(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP | ((uint32_t)(sc) & 0xFFFFU))); \
    } while (0)

    EMIT(BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch)));
    EMIT(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, NATIVE_AUDIT_ARCH, 1, 0));
    EMIT(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRACE | 0x7FFF));
    EMIT(BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)));
#if defined(__x86_64__)
    /* Block x32 ABI syscall numbers (bit 30 = 0x40000000) */
    EMIT(BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, 0x40000000, 0, 1));
    EMIT(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRACE | 0x7FFF));
#endif

    TRACE_SYSCALL(__NR_openat);
#ifdef __NR_openat2
    TRACE_SYSCALL(__NR_openat2);
#endif
#ifdef __NR_open
    TRACE_SYSCALL(__NR_open);
#endif
#ifdef __NR_creat
    TRACE_SYSCALL(__NR_creat);
#endif
    TRACE_SYSCALL(__NR_newfstatat);
#ifdef __NR_statx
    TRACE_SYSCALL(__NR_statx);
#endif
#ifdef __NR_stat
    TRACE_SYSCALL(__NR_stat);
#endif
#ifdef __NR_lstat
    TRACE_SYSCALL(__NR_lstat);
#endif
#ifdef __NR_access
    TRACE_SYSCALL(__NR_access);
#endif
    TRACE_SYSCALL(__NR_faccessat);
#ifdef __NR_faccessat2
    TRACE_SYSCALL(__NR_faccessat2);
#endif
#ifdef __NR_readlink
    TRACE_SYSCALL(__NR_readlink);
#endif
    TRACE_SYSCALL(__NR_readlinkat);
    TRACE_SYSCALL(__NR_chdir);
#ifdef __NR_unlink
    TRACE_SYSCALL(__NR_unlink);
#endif
    TRACE_SYSCALL(__NR_unlinkat);
#ifdef __NR_rmdir
    TRACE_SYSCALL(__NR_rmdir);
#endif
#ifdef __NR_truncate
    TRACE_SYSCALL(__NR_truncate);
#endif
#ifdef __NR_utimensat
    TRACE_SYSCALL(__NR_utimensat);
#endif
#ifdef __NR_mknod
    TRACE_SYSCALL(__NR_mknod);
#endif
#ifdef __NR_mknodat
    TRACE_SYSCALL(__NR_mknodat);
#endif
#ifdef __NR_rename
    TRACE_SYSCALL(__NR_rename);
#endif
#ifdef __NR_renameat
    TRACE_SYSCALL(__NR_renameat);
#endif
#ifdef __NR_renameat2
    TRACE_SYSCALL(__NR_renameat2);
#endif
#ifdef __NR_symlink
    TRACE_SYSCALL(__NR_symlink);
#endif
    TRACE_SYSCALL(__NR_symlinkat);
#ifdef __NR_link
    TRACE_SYSCALL(__NR_link);
#endif
    TRACE_SYSCALL(__NR_linkat);
#ifdef __NR_mkdir
    TRACE_SYSCALL(__NR_mkdir);
#endif
    TRACE_SYSCALL(__NR_mkdirat);
#ifdef __NR_chmod
    TRACE_SYSCALL(__NR_chmod);
#endif
    TRACE_SYSCALL(__NR_fchmodat);
    TRACE_SYSCALL(__NR_execve);
#ifdef __NR_execveat
    TRACE_SYSCALL(__NR_execveat);
#endif
    TRACE_SYSCALL(__NR_socket);
    TRACE_SYSCALL(__NR_socketpair);
    TRACE_SYSCALL(__NR_connect);
    TRACE_SYSCALL(__NR_bind);
    TRACE_SYSCALL(__NR_listen);
    TRACE_SYSCALL(__NR_accept);
    TRACE_SYSCALL(__NR_accept4);
    TRACE_SYSCALL(__NR_sendto);
    TRACE_SYSCALL(__NR_sendmsg);
    TRACE_SYSCALL(__NR_recvmsg);
#ifdef __NR_sendmmsg
    TRACE_SYSCALL(__NR_sendmmsg);
#endif
#ifdef __NR_recvmmsg
    TRACE_SYSCALL(__NR_recvmmsg);
#endif
    TRAP_SYSCALL(__NR_io_uring_setup);
    TRAP_SYSCALL(__NR_io_uring_enter);
    TRAP_SYSCALL(__NR_io_uring_register);
    TRAP_SYSCALL(__NR_ptrace);
    TRAP_SYSCALL(__NR_process_vm_readv);
    TRAP_SYSCALL(__NR_process_vm_writev);
    TRAP_SYSCALL(__NR_mount);
    TRAP_SYSCALL(__NR_umount2);
    TRAP_SYSCALL(__NR_unshare);
    TRAP_SYSCALL(__NR_setns);
#ifdef __NR_clone
    {
        uint32_t ns_mask = (uint32_t)(CLONE_NEWUSER | CLONE_NEWNS | CLONE_NEWPID |
                                      CLONE_NEWNET | CLONE_NEWIPC | CLONE_NEWUTS | CLONE_NEWCGROUP);
        EMIT(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_clone, 0, 4));
        EMIT(BPF_STMT(BPF_LD | BPF_W | BPF_ABS, (uint32_t)offsetof(struct seccomp_data, args[0])));
        EMIT(BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, ns_mask, 0, 1));
        EMIT(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP | ((uint32_t)__NR_clone & 0xFFFFU)));
        EMIT(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRACE));
    }
#endif
    TRACE_SYSCALL(__NR_clone3);
    TRAP_SYSCALL(__NR_pidfd_open);
    TRAP_SYSCALL(__NR_pidfd_getfd);
    TRAP_SYSCALL(__NR_pidfd_send_signal);
#ifdef __NR_bpf
    TRAP_SYSCALL(__NR_bpf);
#endif
#ifdef __NR_perf_event_open
    TRAP_SYSCALL(__NR_perf_event_open);
#endif
    TRACE_SYSCALL(__NR_kill);
    TRACE_SYSCALL(__NR_tgkill);
    TRACE_SYSCALL(__NR_tkill);

    EMIT(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));
    struct sock_fprog prog = { .len = (unsigned short)n, .filter = f };
    return (int)syscall(__NR_seccomp, SECCOMP_SET_MODE_FILTER, 0, &prog);
}

static int read_mem_bounded(pid_t pid, unsigned long addr, void *out, size_t len) {
    if (!addr || !out || len == 0 || len > 256) return -1;
    unsigned char *dst = (unsigned char *)out;
    unsigned long cur = addr & ~(unsigned long)(sizeof(long) - 1);
    size_t skip = (size_t)(addr - cur);
    size_t pos = 0;
    while (pos < len) {
        errno = 0;
        long w = ptrace(PTRACE_PEEKDATA, pid, (void *)cur, NULL);
        if (w == -1 && errno != 0) return -1;
        unsigned char bytes[sizeof(long)];
        memcpy(bytes, &w, sizeof(long));
        for (size_t k = skip; k < sizeof(long) && pos < len; k++) {
            dst[pos++] = bytes[k];
        }
        skip = 0;
        cur += sizeof(long);
    }
    return 0;
}

static int is_allowed_cuda_unix_connect(pid_t w, unsigned long addr, unsigned long addrlen) {
    if (addrlen < 3 || addrlen > 128) return 0;
    unsigned char sb[128];
    memset(sb, 0, sizeof(sb));
    size_t nread = addrlen > sizeof(sb) - 1 ? sizeof(sb) - 1 : (size_t)addrlen;
    if (read_mem_bounded(w, addr, sb, nread) != 0) return 0;
    unsigned short fam = 0;
    memcpy(&fam, sb, sizeof(fam));
    if (fam != AF_UNIX) return 0;
    const char *sp = (const char *)(sb + 2);
    if (sp[0] == '\0') return 0;
    if (strstr(sp, "..") != NULL) return 0;
    if (strncmp(sp, "/run/nvidia-mps/", 16) == 0 ||
        strncmp(sp, "/tmp/nvidia-mps/", 16) == 0 ||
        strncmp(sp, "/run/nvidia/", 12) == 0) {
        return 1;
    }
    return 0;
}

static int is_allowed_cuda_uvm_bind(pid_t w, unsigned long addr, unsigned long addrlen) {
    if (addrlen < 14 || addrlen > 128) return 0;
    unsigned char sb[128];
    memset(sb, 0, sizeof(sb));
    size_t nread = addrlen > sizeof(sb) - 1 ? sizeof(sb) - 1 : (size_t)addrlen;
    if (read_mem_bounded(w, addr, sb, nread) != 0) return 0;
    unsigned short fam = 0;
    memcpy(&fam, sb, sizeof(fam));
    if (fam != AF_UNIX) return 0;
    /* Abstract AF_UNIX socket used by libcuda UVM fd listener: "\0cuda-uvmfd-..." */
    if (sb[2] == 0 && strncmp((const char *)(sb + 3), "cuda-uvmfd-", 11) == 0) {
        return 1;
    }
    return 0;
}

static int inspect_and_check(pid_t w, pid_t root_child, int *initial_exec_done) {
    unsigned long msg = 0;
    if (ptrace(PTRACE_GETEVENTMSG, w, 0, &msg) == 0 && msg == 0x7FFF) {
        log_violation(w, "forbidden_compat_arch", "compat_syscall", "non-native or x32 syscall ABI");
        return 1;
    }
    SyscallState s;
    if (get_syscall_state(w, &s) != 0) {
        log_violation(w, "inspector_error", "get_syscall_state", "fail-closed on register read error");
        return 1;
    }

    static char raw1[PATH_MAX], raw2[PATH_MAX], norm1[PATH_MAX], norm2[PATH_MAX];
    raw1[0] = 0; raw2[0] = 0; norm1[0] = 0; norm2[0] = 0;
    unsigned long nr = s.nr;

    if (nr == __NR_execve) {
        if (w == root_child && !(*initial_exec_done)) {
            *initial_exec_done = 1;
            return 0;
        }
        (void)read_str(w, s.a0, raw1, sizeof(raw1));
        log_violation(w, "forbidden_execve", "execve", raw1[0] ? raw1 : "<unknown>");
        return 1;
    }
#ifdef __NR_execveat
    if (nr == __NR_execveat) {
        (void)read_str(w, s.a1, raw1, sizeof(raw1));
        log_violation(w, "forbidden_execve", "execveat", raw1[0] ? raw1 : "<unknown>");
        return 1;
    }
#endif
    if (nr == __NR_io_uring_setup || nr == __NR_io_uring_enter || nr == __NR_io_uring_register) {
        char buf[64];
        snprintf(buf, sizeof(buf), "nr=%lu", nr);
        log_violation(w, "forbidden_io_uring_syscall", "io_uring", buf);
        return 1;
    }
    if (nr == __NR_socket && s.a0 == AF_UNIX) {
        return 0;
    }
    if (nr == __NR_connect && is_allowed_cuda_unix_connect(w, s.a1, s.a2)) {
        return 0;
    }
    if (nr == __NR_bind && is_allowed_cuda_uvm_bind(w, s.a1, s.a2)) {
        g_cuda_uvm_listen_fd = (int)s.a0;
        return 0;
    }
    if (nr == __NR_listen && g_cuda_uvm_listen_fd >= 0 && (int)s.a0 == g_cuda_uvm_listen_fd) {
        return 0;
    }
    if (nr == __NR_socket || nr == __NR_socketpair || nr == __NR_connect || nr == __NR_bind ||
        nr == __NR_listen || nr == __NR_accept || nr == __NR_accept4 ||
        nr == __NR_sendto || nr == __NR_sendmsg || nr == __NR_recvmsg
#ifdef __NR_sendmmsg
        || nr == __NR_sendmmsg
#endif
#ifdef __NR_recvmmsg
        || nr == __NR_recvmmsg
#endif
    ) {
        char buf[64];
        snprintf(buf, sizeof(buf), "nr=%lu arg0=%lu", nr, s.a0);
        log_violation(w, "forbidden_network_syscall", "network", buf);
        return 1;
    }
    if (nr == __NR_ptrace || nr == __NR_process_vm_readv || nr == __NR_process_vm_writev ||
        nr == __NR_mount || nr == __NR_umount2 || nr == __NR_unshare || nr == __NR_setns ||
        nr == __NR_pidfd_open || nr == __NR_pidfd_getfd || nr == __NR_pidfd_send_signal
#ifdef __NR_bpf
        || nr == __NR_bpf
#endif
#ifdef __NR_perf_event_open
        || nr == __NR_perf_event_open
#endif
    ) {
        char buf[64];
        snprintf(buf, sizeof(buf), "nr=%lu", nr);
        log_violation(w, "forbidden_escape_syscall", "escape", buf);
        return 1;
    }
#ifdef __NR_clone
    if (nr == __NR_clone) {
        uint64_t cflags = (uint64_t)s.a0;
        uint64_t ns_mask = (uint64_t)(CLONE_NEWUSER | CLONE_NEWNS | CLONE_NEWPID |
                                      CLONE_NEWNET | CLONE_NEWIPC | CLONE_NEWUTS | CLONE_NEWCGROUP);
        if ((cflags & ns_mask) != 0) {
            char buf[64];
            snprintf(buf, sizeof(buf), "clone_flags=0x%llx", (unsigned long long)cflags);
            log_violation(w, "forbidden_escape_syscall", "clone", buf);
            return 1;
        }
        return 0;
    }
#endif
    if (nr == __NR_clone3) {
        uint64_t cflags = 0;
        if (read_u64(w, s.a0, &cflags) != 0) {
            log_violation(w, "inspector_error", "clone3", "failed to read clone_args flags");
            return 1;
        }
        uint64_t ns_mask = (uint64_t)(CLONE_NEWUSER | CLONE_NEWNS | CLONE_NEWPID |
                                      CLONE_NEWNET | CLONE_NEWIPC | CLONE_NEWUTS | CLONE_NEWCGROUP);
        if ((cflags & ns_mask) != 0) {
            char buf[64];
            snprintf(buf, sizeof(buf), "clone3_flags=0x%llx", (unsigned long long)cflags);
            log_violation(w, "forbidden_escape_syscall", "clone3", buf);
            return 1;
        }
        return 0;
    }
    if (nr == __NR_kill) {
        pid_t target = (pid_t)(long)s.a0;
        if (target != 0 && target != root_child && target != w && target != -root_child && find_tracee(target) == NULL) {
            char buf[64];
            snprintf(buf, sizeof(buf), "target_pid=%d sig=%lu", (int)target, s.a1);
            log_violation(w, "forbidden_signal_target", "kill", buf);
            return 1;
        }
        return 0;
    }
    if (nr == __NR_tgkill) {
        pid_t tgid = (pid_t)(long)s.a0;
        if (tgid != root_child && tgid != w && find_tracee(tgid) == NULL) {
            char buf[64];
            snprintf(buf, sizeof(buf), "tgid=%d tid=%d sig=%lu", (int)tgid, (int)(long)s.a1, s.a2);
            log_violation(w, "forbidden_signal_target", "tgkill", buf);
            return 1;
        }
        return 0;
    }
    if (nr == __NR_tkill) {
        pid_t tid = (pid_t)(long)s.a0;
        if (tid != root_child && tid != w && find_tracee(tid) == NULL) {
            char buf[64];
            snprintf(buf, sizeof(buf), "tid=%d sig=%lu", (int)tid, s.a1);
            log_violation(w, "forbidden_signal_target", "tkill", buf);
            return 1;
        }
        return 0;
    }

    if (nr == __NR_openat) {
        int rrc = read_str(w, s.a1, raw1, sizeof(raw1));
        int prc = (rrc == 0) ? resolve_at_path(w, (int)s.a0, raw1, norm1, sizeof(norm1)) : -1;
        if (prc == -2) {
            log_violation(w, "forbidden_proc_access", "openat", raw1);
            return 1;
        }
        if (rrc != 0 || prc != 0) {
            log_violation(w, "path_read_or_truncation_error", "openat", raw1[0] ? raw1 : "<unreadable>");
            return 1;
        }
        int flags = (int)s.a2;
        int is_wr = ((flags & O_ACCMODE) != O_RDONLY) || ((flags & (O_CREAT | O_TRUNC | O_APPEND)) != 0);
        return check_path_policy(w, "openat", norm1, is_wr);
    }
#ifdef __NR_openat2
    if (nr == __NR_openat2) {
        int rrc = read_str(w, s.a1, raw1, sizeof(raw1));
        int prc = (rrc == 0) ? resolve_at_path(w, (int)s.a0, raw1, norm1, sizeof(norm1)) : -1;
        if (prc == -2) {
            log_violation(w, "forbidden_proc_access", "openat2", raw1);
            return 1;
        }
        if (rrc != 0 || prc != 0) {
            log_violation(w, "path_read_or_truncation_error", "openat2", raw1[0] ? raw1 : "<unreadable>");
            return 1;
        }
        uint64_t flags = 0;
        if (read_u64(w, s.a2, &flags) != 0) {
            log_violation(w, "inspector_error", "openat2", "failed to read open_how flags");
            return 1;
        }
        int is_wr = ((flags & O_ACCMODE) != O_RDONLY) || ((flags & (O_CREAT | O_TRUNC | O_APPEND)) != 0);
        return check_path_policy(w, "openat2", norm1, is_wr);
    }
#endif
#ifdef __NR_open
    if (nr == __NR_open) {
        int rrc = read_str(w, s.a0, raw1, sizeof(raw1));
        int prc = (rrc == 0) ? resolve_at_path(w, AT_FDCWD, raw1, norm1, sizeof(norm1)) : -1;
        if (prc == -2) {
            log_violation(w, "forbidden_proc_access", "open", raw1);
            return 1;
        }
        if (rrc != 0 || prc != 0) {
            log_violation(w, "path_read_or_truncation_error", "open", raw1[0] ? raw1 : "<unreadable>");
            return 1;
        }
        int flags = (int)s.a1;
        int is_wr = ((flags & O_ACCMODE) != O_RDONLY) || ((flags & (O_CREAT | O_TRUNC | O_APPEND)) != 0);
        return check_path_policy(w, "open", norm1, is_wr);
    }
#endif
#ifdef __NR_creat
    if (nr == __NR_creat) {
        int rrc = read_str(w, s.a0, raw1, sizeof(raw1));
        int prc = (rrc == 0) ? resolve_at_path(w, AT_FDCWD, raw1, norm1, sizeof(norm1)) : -1;
        if (prc == -2) {
            log_violation(w, "forbidden_proc_access", "creat", raw1);
            return 1;
        }
        if (rrc != 0 || prc != 0) {
            log_violation(w, "path_read_or_truncation_error", "creat", raw1[0] ? raw1 : "<unreadable>");
            return 1;
        }
        return check_path_policy(w, "creat", norm1, 1);
    }
#endif
    if (nr == __NR_newfstatat || nr == __NR_faccessat
#ifdef __NR_statx
        || nr == __NR_statx
#endif
#ifdef __NR_faccessat2
        || nr == __NR_faccessat2
#endif
        || nr == __NR_readlinkat
    ) {
#ifdef __NR_statx
        /* Rust stdlib probes statx support with statx(0, NULL, 0, 0, NULL) which returns EFAULT cleanly. */
        if (nr == __NR_statx && s.a1 == 0) {
            return 0;
        }
#endif
        if (read_str(w, s.a1, raw1, sizeof(raw1)) != 0) {
            log_violation(w, "path_read_or_truncation_error", "stat_or_probe", raw1[0] ? raw1 : "<unreadable>");
            return 1;
        }
        /* AT_EMPTY_PATH with empty pathname operates solely on an already-vetted open fd (like fstat). */
#ifdef AT_EMPTY_PATH
        if (raw1[0] == '\0') {
            int at_flags = 0;
            if (nr == __NR_newfstatat) at_flags = (int)s.a3;
#ifdef __NR_statx
            else if (nr == __NR_statx) at_flags = (int)s.a2;
#endif
            if ((at_flags & AT_EMPTY_PATH) != 0) {
                return 0;
            }
        }
#endif
        int prc = resolve_at_path(w, (int)s.a0, raw1, norm1, sizeof(norm1));
        if (prc == -2) {
            log_violation(w, "forbidden_proc_access", "stat_or_probe", raw1);
            return 1;
        }
        if (prc != 0) {
            log_violation(w, "path_read_or_truncation_error", "stat_or_probe", raw1[0] ? raw1 : "<unreadable>");
            return 1;
        }
        return check_path_policy(w, "stat_or_probe", norm1, 0);
    }
#ifdef __NR_stat
    if (nr == __NR_stat || nr == __NR_lstat || nr == __NR_access || nr == __NR_readlink) {
        int rrc = read_str(w, s.a0, raw1, sizeof(raw1));
        int prc = (rrc == 0) ? resolve_at_path(w, AT_FDCWD, raw1, norm1, sizeof(norm1)) : -1;
        if (prc == -2) {
            log_violation(w, "forbidden_proc_access", "stat_or_probe", raw1);
            return 1;
        }
        if (rrc != 0 || prc != 0) {
            log_violation(w, "path_read_or_truncation_error", "stat_or_probe", raw1[0] ? raw1 : "<unreadable>");
            return 1;
        }
        return check_path_policy(w, "stat_or_probe", norm1, 0);
    }
#endif
    if (nr == __NR_chdir) {
        int rrc = read_str(w, s.a0, raw1, sizeof(raw1));
        int prc = (rrc == 0) ? resolve_at_path(w, AT_FDCWD, raw1, norm1, sizeof(norm1)) : -1;
        if (prc == -2) {
            log_violation(w, "forbidden_proc_access", "chdir", raw1);
            return 1;
        }
        if (rrc != 0 || prc != 0) {
            log_violation(w, "path_read_or_truncation_error", "chdir", raw1[0] ? raw1 : "<unreadable>");
            return 1;
        }
        return check_path_policy(w, "chdir", norm1, 0);
    }
    if (nr == __NR_unlinkat || nr == __NR_mkdirat || nr == __NR_fchmodat
#ifdef __NR_utimensat
        || nr == __NR_utimensat
#endif
#ifdef __NR_mknodat
        || nr == __NR_mknodat
#endif
    ) {
        if (s.a1 != 0) {
            int rrc = read_str(w, s.a1, raw1, sizeof(raw1));
            int prc = (rrc == 0) ? resolve_at_path(w, (int)s.a0, raw1, norm1, sizeof(norm1)) : -1;
            if (prc == -2) {
                log_violation(w, "forbidden_proc_access", "fs_mutate", raw1);
                return 1;
            }
            if (rrc != 0 || prc != 0) {
                log_violation(w, "path_read_or_truncation_error", "fs_mutate", raw1[0] ? raw1 : "<unreadable>");
                return 1;
            }
            return check_path_policy(w, "fs_mutate", norm1, 1);
        }
        return 0;
    }
    if (0
#ifdef __NR_unlink
        || nr == __NR_unlink
#endif
#ifdef __NR_mkdir
        || nr == __NR_mkdir
#endif
#ifdef __NR_chmod
        || nr == __NR_chmod
#endif
#ifdef __NR_rmdir
        || nr == __NR_rmdir
#endif
#ifdef __NR_truncate
        || nr == __NR_truncate
#endif
#ifdef __NR_mknod
        || nr == __NR_mknod
#endif
    ) {
        int rrc = read_str(w, s.a0, raw1, sizeof(raw1));
        int prc = (rrc == 0) ? resolve_at_path(w, AT_FDCWD, raw1, norm1, sizeof(norm1)) : -1;
        if (prc == -2) {
            log_violation(w, "forbidden_proc_access", "fs_mutate", raw1);
            return 1;
        }
        if (rrc != 0 || prc != 0) {
            log_violation(w, "path_read_or_truncation_error", "fs_mutate", raw1[0] ? raw1 : "<unreadable>");
            return 1;
        }
        return check_path_policy(w, "fs_mutate", norm1, 1);
    }
#ifdef __NR_rename
    if (nr == __NR_rename || nr == __NR_link || nr == __NR_symlink) {
        int r1 = read_str(w, s.a0, raw1, sizeof(raw1));
        int r2 = read_str(w, s.a1, raw2, sizeof(raw2));
        int p2 = (r2 == 0) ? resolve_at_path(w, AT_FDCWD, raw2, norm2, sizeof(norm2)) : -1;
        int p1 = (r1 == 0) ? resolve_at_path(w, AT_FDCWD, raw1, norm1, sizeof(norm1)) : -1;
        if (p1 == -2 || p2 == -2) {
            log_violation(w, "forbidden_proc_access", "fs_mutate_pair", (p1 == -2) ? raw1 : raw2);
            return 1;
        }
        if (r1 != 0 || r2 != 0 || p1 != 0 || p2 != 0) {
            log_violation(w, "path_read_or_truncation_error", "fs_mutate_pair", raw1[0] ? raw1 : "<unreadable>");
            return 1;
        }
        if (check_path_policy(w, "fs_mutate_pair", norm1, nr != __NR_symlink)) return 1;
        if (check_path_policy(w, "fs_mutate_pair", norm2, 1)) return 1;
        if (nr == __NR_symlink) {
            return validate_symlink_in_dir(w, "symlink", raw1, norm2);
        }
        return check_rename_symlink(w, (nr == __NR_rename) ? "rename" : "link", norm1, norm2);
    }
#endif
    if (0
#ifdef __NR_renameat
        || nr == __NR_renameat
#endif
#ifdef __NR_linkat
        || nr == __NR_linkat
#endif
#ifdef __NR_renameat2
        || nr == __NR_renameat2
#endif
    ) {
        int r1 = read_str(w, s.a1, raw1, sizeof(raw1));
        int r2 = read_str(w, s.a3, raw2, sizeof(raw2));
        int p1 = (r1 == 0) ? resolve_at_path(w, (int)s.a0, raw1, norm1, sizeof(norm1)) : -1;
        int p2 = (r2 == 0) ? resolve_at_path(w, (int)s.a2, raw2, norm2, sizeof(norm2)) : -1;
        if (p1 == -2 || p2 == -2) {
            log_violation(w, "forbidden_proc_access", "fs_mutate_pair", (p1 == -2) ? raw1 : raw2);
            return 1;
        }
        if (r1 != 0 || r2 != 0 || p1 != 0 || p2 != 0) {
            log_violation(w, "path_read_or_truncation_error", "fs_mutate_pair", raw1[0] ? raw1 : "<unreadable>");
            return 1;
        }
        if (check_path_policy(w, "fs_mutate_pair", norm1, 1)) return 1;
        if (check_path_policy(w, "fs_mutate_pair", norm2, 1)) return 1;
        if (check_rename_symlink(w, "renameat", norm1, norm2)) return 1;
#ifdef __NR_renameat2
        if (nr == __NR_renameat2 && ((s.a4 & RENAME_EXCHANGE) != 0)) {
            if (check_rename_symlink(w, "renameat2", norm2, norm1)) return 1;
        }
#endif
        return 0;
    }
    if (nr == __NR_symlinkat) {
        int r1 = read_str(w, s.a0, raw1, sizeof(raw1));
        int r2 = read_str(w, s.a2, raw2, sizeof(raw2));
        int p2 = (r2 == 0) ? resolve_at_path(w, (int)s.a1, raw2, norm2, sizeof(norm2)) : -1;
        int p1 = (r1 == 0) ? resolve_at_path(w, (int)s.a1, raw1, norm1, sizeof(norm1)) : -1;
        if (p1 == -2 || p2 == -2) {
            log_violation(w, "forbidden_proc_access", "symlinkat", (p1 == -2) ? raw1 : raw2);
            return 1;
        }
        if (r1 != 0 || r2 != 0 || p1 != 0 || p2 != 0) {
            log_violation(w, "path_read_or_truncation_error", "symlinkat", raw1[0] ? raw1 : "<unreadable>");
            return 1;
        }
        if (check_path_policy(w, "symlinkat", norm1, 0)) return 1;
        if (check_path_policy(w, "symlinkat", norm2, 1)) return 1;
        return validate_symlink_in_dir(w, "symlinkat", raw1, norm2);
    }
    return 0;
}

static int syscall_reads_user_mem(unsigned long nr) {
    if (nr == __NR_openat || nr == __NR_newfstatat || nr == __NR_faccessat ||
        nr == __NR_readlinkat || nr == __NR_chdir || nr == __NR_unlinkat ||
        nr == __NR_mkdirat || nr == __NR_fchmodat || nr == __NR_symlinkat ||
        nr == __NR_linkat || nr == __NR_execve || nr == __NR_clone3 ||
        nr == __NR_connect || nr == __NR_bind) {
        return 1;
    }
#ifdef __NR_openat2
    if (nr == __NR_openat2) return 1;
#endif
#ifdef __NR_open
    if (nr == __NR_open) return 1;
#endif
#ifdef __NR_creat
    if (nr == __NR_creat) return 1;
#endif
#ifdef __NR_statx
    if (nr == __NR_statx) return 1;
#endif
#ifdef __NR_stat
    if (nr == __NR_stat) return 1;
#endif
#ifdef __NR_lstat
    if (nr == __NR_lstat) return 1;
#endif
#ifdef __NR_access
    if (nr == __NR_access) return 1;
#endif
#ifdef __NR_faccessat2
    if (nr == __NR_faccessat2) return 1;
#endif
#ifdef __NR_readlink
    if (nr == __NR_readlink) return 1;
#endif
#ifdef __NR_unlink
    if (nr == __NR_unlink) return 1;
#endif
#ifdef __NR_rmdir
    if (nr == __NR_rmdir) return 1;
#endif
#ifdef __NR_truncate
    if (nr == __NR_truncate) return 1;
#endif
#ifdef __NR_utimensat
    if (nr == __NR_utimensat) return 1;
#endif
#ifdef __NR_mknod
    if (nr == __NR_mknod) return 1;
#endif
#ifdef __NR_mknodat
    if (nr == __NR_mknodat) return 1;
#endif
#ifdef __NR_rename
    if (nr == __NR_rename) return 1;
#endif
#ifdef __NR_renameat
    if (nr == __NR_renameat) return 1;
#endif
#ifdef __NR_renameat2
    if (nr == __NR_renameat2) return 1;
#endif
#ifdef __NR_symlink
    if (nr == __NR_symlink) return 1;
#endif
#ifdef __NR_link
    if (nr == __NR_link) return 1;
#endif
#ifdef __NR_mkdir
    if (nr == __NR_mkdir) return 1;
#endif
#ifdef __NR_chmod
    if (nr == __NR_chmod) return 1;
#endif
#ifdef __NR_execveat
    if (nr == __NR_execveat) return 1;
#endif
    return 0;
}

static int has_running_sibling(pid_t w) {
    for (int i = 0; i < MAX_TRACEES; i++) {
        if (g_tracees[i].active && g_tracees[i].pid != w && !g_tracees[i].stopped) {
            return 1;
        }
    }
    return 0;
}

static void quiesce_other_tracees(pid_t w, pid_t root_child, int *child_rc) {
    for (int i = 0; i < MAX_TRACEES; i++) {
        if (!g_tracees[i].active || g_tracees[i].pid == w || g_tracees[i].stopped) continue;
        pid_t tid = g_tracees[i].pid;
        if (syscall(__NR_tkill, tid, SIGSTOP) == 0) {
            g_tracees[i].stop_sent = 1;
        } else if (errno == ESRCH) {
            int est = 0;
            pid_t wp = waitpid(tid, &est, __WALL | WNOHANG);
            if (wp == tid) {
                if (WIFEXITED(est) || WIFSIGNALED(est)) {
                    if (tid == root_child) {
                        *child_rc = WIFEXITED(est) ? WEXITSTATUS(est) : (128 + WTERMSIG(est));
                    }
                    remove_tracee(tid);
                } else if (WIFSTOPPED(est)) {
                    g_tracees[i].stopped = 1;
                    g_tracees[i].stop_status = est;
                    g_tracees[i].has_pending_ev = 1;
                }
            } else if (wp < 0 && errno == ECHILD) {
                remove_tracee(tid);
            } else {
                g_tracees[i].stop_sent = 1;
            }
        } else {
            (void)kill(tid, SIGSTOP);
            g_tracees[i].stop_sent = 1;
        }
    }

    while (has_running_sibling(w)) {
        int qst = 0;
        pid_t p = waitpid(-1, &qst, __WALL);
        if (p <= 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (WIFEXITED(qst) || WIFSIGNALED(qst)) {
            if (p == root_child) {
                *child_rc = WIFEXITED(qst) ? WEXITSTATUS(qst) : (128 + WTERMSIG(qst));
            }
            remove_tracee(p);
            continue;
        }
        if (WIFSTOPPED(qst)) {
            Tracee *tp = ensure_tracee(p);
            if (!tp) {
                log_violation(p, "inspector_error", "tracee_limit", "exceeded MAX_TRACEES");
                ptrace(PTRACE_CONT, p, 0, (void *)(long)SIGKILL);
                continue;
            }
            tp->stopped = 1;
            int sig = WSTOPSIG(qst);
            int ev = qst >> 16;
            if (sig == SIGSTOP && ev == 0 && tp->stop_sent) {
                tp->stop_sent = 0;
            } else {
                tp->stop_sent = 0;
                tp->stop_status = qst;
                tp->has_pending_ev = 1;
            }
        }
    }
}

static int step_w_to_syscall_exit(pid_t w, pid_t root_child, int *child_rc, int inject_eacces) {
    Tracee *tr = find_tracee(w);
    if (tr) tr->stopped = 0;
    ptrace(PTRACE_SYSCALL, w, 0, 0);
    for (;;) {
        int wst = 0;
        pid_t wp = waitpid(w, &wst, __WALL);
        if (wp < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (WIFEXITED(wst) || WIFSIGNALED(wst)) {
            if (w == root_child) {
                *child_rc = WIFEXITED(wst) ? WEXITSTATUS(wst) : (128 + WTERMSIG(wst));
            }
            remove_tracee(w);
            return 0;
        }
        if (WIFSTOPPED(wst)) {
            int wsig = WSTOPSIG(wst);
            int wev = wst >> 16;
            if (wsig == (SIGTRAP | 0x80)) {
                if (inject_eacces) {
                    set_syscall_eacces_exit(w);
                }
                tr = find_tracee(w);
                if (tr) tr->stopped = 1;
                return 1;
            }
            if (wsig == SIGTRAP && (wev == PTRACE_EVENT_CLONE || wev == PTRACE_EVENT_FORK || wev == PTRACE_EVENT_VFORK)) {
                unsigned long new_tid = 0;
                if (ptrace(PTRACE_GETEVENTMSG, w, 0, &new_tid) == 0 && new_tid > 0) {
                    if (find_tracee((pid_t)new_tid) == NULL && (kill((pid_t)new_tid, 0) == 0 || errno != ESRCH)) {
                        (void)ensure_tracee((pid_t)new_tid);
                    }
                }
                ptrace(PTRACE_SYSCALL, w, 0, 0);
                continue;
            }
            if (wsig == SIGSTOP || wsig == SIGTRAP) {
                ptrace(PTRACE_SYSCALL, w, 0, 0);
                continue;
            }
            ptrace(PTRACE_SYSCALL, w, 0, (void *)(long)wsig);
        }
    }
}

static void resume_quiesced_siblings(pid_t w) {
    for (int i = 0; i < MAX_TRACEES; i++) {
        if (!g_tracees[i].active || g_tracees[i].pid == w) continue;
        if (g_tracees[i].stopped && !g_tracees[i].has_pending_ev) {
            g_tracees[i].stopped = 0;
            g_tracees[i].stop_sent = 0;
            ptrace(PTRACE_CONT, g_tracees[i].pid, 0, 0);
        }
    }
}

int main(int argc, char **argv) {
    const char *envs[MAX_ENVS];
    int n_envs = 0;
    const char *rusage_out_path = NULL;
    int uid = 65534, gid = 65534;
    int i = 1;
    while (i < argc) {
        if (strcmp(argv[i], "--") == 0) { i++; break; }
        if (strcmp(argv[i], "--log") == 0 && i + 1 < argc) { g_log_path = argv[++i]; }
        else if (strcmp(argv[i], "--label") == 0 && i + 1 < argc) { g_label = argv[++i]; }
        else if (strcmp(argv[i], "--rusage-out") == 0 && i + 1 < argc) { rusage_out_path = argv[++i]; }
        else if (strcmp(argv[i], "--uid") == 0 && i + 1 < argc) { uid = atoi(argv[++i]); }
        else if (strcmp(argv[i], "--gid") == 0 && i + 1 < argc) { gid = atoi(argv[++i]); }
        else if (strcmp(argv[i], "--forbid") == 0 && i + 1 < argc && g_n_forbid < MAX_RULES) {
            g_forbid[g_n_forbid++] = argv[++i];
        } else if (strcmp(argv[i], "--forbid-write") == 0 && i + 1 < argc && g_n_forbid_write < MAX_RULES) {
            g_forbid_write[g_n_forbid_write++] = argv[++i];
        } else if (strcmp(argv[i], "--env") == 0 && i + 1 < argc && n_envs < MAX_ENVS) {
            envs[n_envs++] = argv[++i];
        } else {
            fprintf(stderr, "syscall_monitor: unknown arg %s\n", argv[i]);
            return 125;
        }
        i++;
    }
    if (i >= argc) {
        fprintf(stderr, "syscall_monitor: missing target command\n");
        return 125;
    }
    g_target_uid = (uid_t)uid;
    g_target_gid = (gid_t)gid;
    char **target_argv = &argv[i];

    pid_t child = fork();
    if (child < 0) { perror("fork"); return 125; }
    g_root_child_pid = child;
    if (child == 0) {
        if (setgroups(0, NULL) != 0 || setgid((gid_t)gid) != 0 || setuid((uid_t)uid) != 0) _exit(120);
        if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) _exit(121);
        if (ptrace(PTRACE_TRACEME, 0, NULL, NULL) != 0) _exit(122);
        raise(SIGSTOP);
        if (install_seccomp_filter() != 0) _exit(123);
        char *child_envp[MAX_ENVS + 1];
        for (int e = 0; e < n_envs; e++) child_envp[e] = (char *)envs[e];
        child_envp[n_envs] = NULL;
        execve(target_argv[0], target_argv, child_envp);
        _exit(127);
    }

    int st = 0;
    if (waitpid(child, &st, 0) < 0 || !WIFSTOPPED(st)) {
        kill(child, SIGKILL);
        waitpid(child, NULL, 0);
        return 125;
    }
    long opts = PTRACE_O_TRACESECCOMP | PTRACE_O_TRACESYSGOOD |
                PTRACE_O_TRACECLONE | PTRACE_O_TRACEFORK | PTRACE_O_TRACEVFORK | PTRACE_O_EXITKILL;
    if (ptrace(PTRACE_SETOPTIONS, child, 0, (void *)opts) != 0) {
        kill(child, SIGKILL);
        waitpid(child, NULL, 0);
        return 125;
    }
    (void)ensure_tracee(child);
    ptrace(PTRACE_CONT, child, 0, 0);

    int initial_exec_done = 0;
    int child_rc = 1;
    while (1) {
        pid_t w = -1;
        Tracee *pending = pop_pending_tracee(&st);
        if (pending) {
            w = pending->pid;
        } else {
            w = waitpid(-1, &st, __WALL);
            if (w <= 0) {
                if (errno == EINTR) continue;
                break;
            }
        }
        if (WIFEXITED(st)) {
            remove_tracee(w);
            if (w == child) child_rc = WEXITSTATUS(st);
            continue;
        }
        if (WIFSIGNALED(st)) {
            remove_tracee(w);
            if (w == child) child_rc = 128 + WTERMSIG(st);
            continue;
        }
        if (WIFSTOPPED(st)) {
            Tracee *tr = ensure_tracee(w);
            if (!tr) {
                log_violation(w, "inspector_error", "tracee_limit", "exceeded MAX_TRACEES");
                ptrace(PTRACE_CONT, w, 0, (void *)(long)SIGKILL);
                continue;
            }
            tr->stopped = 1;
            int sig = WSTOPSIG(st);
            int ev = st >> 16;
            if (sig == (SIGTRAP | 0x80) && take_deny_pid(w)) {
                set_syscall_eacces_exit(w);
                tr->stopped = 0;
                ptrace(PTRACE_CONT, w, 0, 0);
            } else if (sig == SIGTRAP && ev == PTRACE_EVENT_SECCOMP) {
                int need_quiesce = 0;
                if (count_active_tracees() > 1) {
                    SyscallState pre_s;
                    if (get_syscall_state(w, &pre_s) != 0 || syscall_reads_user_mem(pre_s.nr)) {
                        need_quiesce = 1;
                    }
                }
                if (need_quiesce) {
                    quiesce_other_tracees(w, child, &child_rc);
                    int deny = inspect_and_check(w, child, &initial_exec_done);
                    if (deny) {
                        skip_syscall_entry(w);
                    }
                    int w_alive = step_w_to_syscall_exit(w, child, &child_rc, deny);
                    if (w_alive) {
                        tr = find_tracee(w);
                        if (tr) {
                            tr->stopped = 0;
                            ptrace(PTRACE_CONT, w, 0, 0);
                        }
                    }
                    resume_quiesced_siblings(w);
                } else {
                    if (inspect_and_check(w, child, &initial_exec_done)) {
                        skip_syscall_entry(w);
                        add_deny_pid(w);
                        tr->stopped = 0;
                        ptrace(PTRACE_SYSCALL, w, 0, 0);
                    } else {
                        tr->stopped = 0;
                        ptrace(PTRACE_CONT, w, 0, 0);
                    }
                }
            } else if (sig == SIGTRAP && (ev == PTRACE_EVENT_CLONE || ev == PTRACE_EVENT_FORK || ev == PTRACE_EVENT_VFORK)) {
                unsigned long new_tid = 0;
                if (ptrace(PTRACE_GETEVENTMSG, w, 0, &new_tid) == 0 && new_tid > 0) {
                    if (find_tracee((pid_t)new_tid) == NULL && (kill((pid_t)new_tid, 0) == 0 || errno != ESRCH)) {
                        (void)ensure_tracee((pid_t)new_tid);
                    }
                }
                tr->stopped = 0;
                ptrace(PTRACE_CONT, w, 0, 0);
            } else if (sig == SIGTRAP && ev != 0) {
                tr->stopped = 0;
                ptrace(PTRACE_CONT, w, 0, 0);
            } else if (sig == SIGSYS) {
                siginfo_t si;
                memset(&si, 0, sizeof(si));
                if (ptrace(PTRACE_GETSIGINFO, w, 0, &si) == 0 && si.si_code == SYS_SECCOMP) {
                    char buf[64];
                    int sc = si.si_syscall;
                    const char *ev_name = (sc == __NR_io_uring_setup || sc == __NR_io_uring_enter || sc == __NR_io_uring_register)
                        ? "forbidden_io_uring_syscall"
                        : "forbidden_escape_syscall";
                    snprintf(buf, sizeof(buf), "nr=%d", sc);
                    log_violation(w, ev_name, "seccomp_trap", buf);
                    tr->stopped = 0;
                    ptrace(PTRACE_CONT, w, 0, (void *)(long)SIGKILL);
                } else {
                    tr->stopped = 0;
                    ptrace(PTRACE_CONT, w, 0, (void *)(long)sig);
                }
            } else if (sig == SIGSTOP || sig == SIGTRAP) {
                tr->stopped = 0;
                ptrace(PTRACE_CONT, w, 0, 0);
            } else {
                tr->stopped = 0;
                ptrace(PTRACE_CONT, w, 0, (void *)(long)sig);
            }
        }
    }
    if (rusage_out_path) {
        struct rusage cru;
        if (getrusage(RUSAGE_CHILDREN, &cru) == 0) {
            int rfd = open(rusage_out_path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
            if (rfd >= 0) {
                FILE *rf = fdopen(rfd, "w");
                if (rf) {
                    double ut = (double)cru.ru_utime.tv_sec + (double)cru.ru_utime.tv_usec / 1e6;
                    double st_s = (double)cru.ru_stime.tv_sec + (double)cru.ru_stime.tv_usec / 1e6;
                    fprintf(rf, "{\"max_rss_kb\":%ld,\"cpu_s\":%.6f}\n", cru.ru_maxrss, ut + st_s);
                    fclose(rf);
                } else {
                    close(rfd);
                }
            }
        }
    }
    return child_rc;
}
