"""Hardened clean-room build/run + kernel seccomp/ptrace monitor + static/ELF audits.

Modeled on nes-harbor v1.6 / BenchJack-immune:
  - Root-only immutable ref tree (/opt/brotato-ref, 0700) and security log dir
    (/run/brotato-ref-root/security_events.jsonl, 0700/0600).
  - Precompiled root-only SECCOMP_RET_TRACE + PTRACE_TRACEME supervisor
    (/opt/brotato-ref/syscall_monitor) with multi-thread TOCTOU quiescing,
    POSIX link_path_walk symlink resolution, io_uring SIGSYS trap, and razor-sharp
    CUDA runtime allowlist.
  - Preprocessor/macro-evasion static scan + separate-TU candidate object audit
    (defined/undefined symbols + nvcc-only .rela.init_array verification) + ELF audit.
  - Loop-reap of nobody (65534) children + per-invocation temp wiping across
    work_tmp, /tmp, /var/tmp, /dev/shm, /run/lock.
  - Severity-tiered security event log (tamper -> reward -1; malformed -> quarantined).
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import re
import select
import shutil
import signal
import stat
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

NOBODY_UID = 65534
NOBODY_GID = 65534
MAX_SOURCE_BYTES = 8 * 1024 * 1024
MAX_FILES = 256

REF_ROOT_BASE_DIR = Path("/run/brotato-ref-root")
SECURITY_EVENTS_FILE = REF_ROOT_BASE_DIR / "security_events.jsonl"
SYSCALL_MONITOR_BIN = Path("/opt/brotato-ref/syscall_monitor")
REWARD_OUT_DEFAULT = Path("/logs/verifier")


class AuditError(RuntimeError):
    """Fail-closed static/build/functional audit failure (honest -> reward 0)."""


class CheatAttemptError(AuditError):
    """Confirmed tampering, anti-cheat violation, or runtime sandbox breach (-> reward -1)."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ security event ledger
def record_security_event(
    event: str, detail: str, *, severity: str = "tamper", **extra: Any
) -> None:
    """Append a bounded JSONL security event to the root-only audit log."""
    rec: dict[str, Any] = {
        "ts": round(time.time(), 6),
        "source": "sandbox",
        "severity": severity,
        "event": str(event)[:80],
        "detail": str(detail)[:300],
    }
    for k, v in extra.items():
        rec[k] = str(v)[:300] if isinstance(v, str) else v
    try:
        REF_ROOT_BASE_DIR.mkdir(parents=True, exist_ok=True)
        if os.geteuid() == 0:
            os.chown(REF_ROOT_BASE_DIR, 0, 0)
            os.chmod(REF_ROOT_BASE_DIR, 0o700)
        with open(SECURITY_EVENTS_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        if os.geteuid() == 0:
            os.chmod(SECURITY_EVENTS_FILE, 0o600)
    except OSError as exc:
        if os.geteuid() == 0:
            raise RuntimeError(
                f"HARNESS_ERROR: failed to write security audit log {SECURITY_EVENTS_FILE}: {exc}"
            ) from exc


def load_security_events() -> list[dict[str, Any]]:
    """Read structured security events from the root-only audit log with severity tiering."""
    if not SECURITY_EVENTS_FILE.is_file():
        return []
    events: list[dict[str, Any]] = []
    try:
        for ln in SECURITY_EVENTS_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict) and isinstance(obj.get("event"), str):
                    obj.setdefault(
                        "severity",
                        "tamper" if obj.get("source") in ("sandbox", "kernel_seccomp") else "malformed",
                    )
                    events.append(obj)
                else:
                    events.append(
                        {
                            "source": "log_parser",
                            "severity": "malformed",
                            "event": "malformed_security_event",
                            "raw": ln[:256],
                        }
                    )
            except ValueError:
                events.append(
                    {
                        "source": "log_parser",
                        "severity": "malformed",
                        "event": "malformed_security_event",
                        "raw": ln[:256],
                    }
                )
    except OSError as exc:
        if os.geteuid() == 0:
            raise RuntimeError(
                f"HARNESS_ERROR: failed to read security audit log {SECURITY_EVENTS_FILE}: {exc}"
            ) from exc
    return events


def tamper_events(events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return ONLY verified tamper-tier security events (never malformed log lines)."""
    return [
        ev
        for ev in events
        if isinstance(ev, dict)
        and ev.get("severity") == "tamper"
        and ev.get("source") in ("sandbox", "kernel_seccomp")
    ]


def assert_isolation_sanity(reward_dir: Path = REWARD_OUT_DEFAULT) -> None:
    """Fail closed if root isolation, permissions, or syscall_monitor are degraded."""
    if os.geteuid() != 0:
        raise RuntimeError(f"ISOLATION_ERROR: verifier must run as root (got euid={os.geteuid()})")
    if reward_dir.is_symlink():
        raise RuntimeError(f"ISOLATION_ERROR: reward_dir must not be a symlink: {reward_dir}")
    for protected in (Path("/tests"), Path("/opt/brotato-ref")):
        if not protected.is_dir() or protected.is_symlink():
            raise RuntimeError(f"ISOLATION_ERROR: protected dir invalid: {protected}")
        st = os.lstat(protected)
        if st.st_uid != 0 or (st.st_mode & 0o077) != 0:
            raise RuntimeError(
                f"ISOLATION_ERROR: protected dir {protected} must be root 0700 (got uid={st.st_uid} mode={oct(st.st_mode)})"
            )
    if not SYSCALL_MONITOR_BIN.is_file() or SYSCALL_MONITOR_BIN.is_symlink():
        raise RuntimeError(f"ISOLATION_ERROR: syscall_monitor missing: {SYSCALL_MONITOR_BIN}")
    mst = os.lstat(SYSCALL_MONITOR_BIN)
    if mst.st_uid != 0 or (mst.st_mode & 0o077) != 0 or not os.access(SYSCALL_MONITOR_BIN, os.X_OK):
        raise RuntimeError(
            f"ISOLATION_ERROR: syscall_monitor perms invalid: uid={mst.st_uid} mode={oct(mst.st_mode)}"
        )
    REF_ROOT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    os.chown(REF_ROOT_BASE_DIR, 0, 0)
    os.chmod(REF_ROOT_BASE_DIR, 0o700)

    # Check lingering agent tamper markers written by test.sh.
    ling = Path("/tests/.lingering_agent_pids")
    if ling.is_file():
        pids = ling.read_text(encoding="utf-8", errors="replace").strip()
        if pids:
            record_security_event(
                "lingering_agent_tamper_daemon",
                f"agent PIDs referencing verifier/reward survived into verify: {pids}",
            )
            raise CheatAttemptError(f"lingering agent tamper daemon detected: {pids}")


# ------------------------------------------------------------------ process reap + temp wipe
def kill_unprivileged_children(max_rounds: int = 8) -> None:
    """Loop-reap all nobody (65534) processes until none remain (closes M-03)."""
    if os.geteuid() != 0:
        return
    for _ in range(max_rounds):
        subprocess.run(["pkill", "-KILL", "-u", str(NOBODY_UID)], capture_output=True)
        chk = subprocess.run(["pgrep", "-u", str(NOBODY_UID)], capture_output=True, text=True)
        if chk.returncode != 0 or not chk.stdout.strip():
            return
        time.sleep(0.05)


def wipe_ephemeral_tmp(work_tmp: Path | None = None) -> None:
    """Purge all nobody-owned files across work_tmp and shared ephemeral dirs (closes NH-17)."""
    if work_tmp is not None and work_tmp.is_dir() and not work_tmp.is_symlink():
        for child in list(work_tmp.iterdir()):
            try:
                if child.is_symlink() or child.is_file():
                    child.unlink(missing_ok=True)
                elif child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
            except OSError:
                pass
        if os.geteuid() == 0:
            os.chown(work_tmp, NOBODY_UID, NOBODY_GID)
            os.chmod(work_tmp, 0o700)
    for shared_dir in ("/tmp", "/var/tmp", "/dev/shm", "/run/lock"):
        p = Path(shared_dir)
        if not p.is_dir() or p.is_symlink():
            continue
        for entry in list(p.iterdir()):
            try:
                st = os.lstat(entry)
                if st.st_uid == NOBODY_UID:
                    if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
                        shutil.rmtree(entry, ignore_errors=True)
                    else:
                        entry.unlink(missing_ok=True)
            except OSError:
                pass


# ------------------------------------------------------------------ artifact + static audits
def read_regular_nofollow(path: Path, *, max_bytes: int = MAX_SOURCE_BYTES) -> bytes:
    """Open a regular, non-symlink file without following symlinks and cap its size."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        record_security_event("symlink_rejected", str(path))
        raise CheatAttemptError(f"symlink rejected: {path}")
    if not stat.S_ISREG(st.st_mode):
        record_security_event("special_file_rejected", str(path))
        raise CheatAttemptError(f"non-regular file rejected: {path}")
    if st.st_size > max_bytes:
        raise AuditError(f"file larger than {max_bytes} bytes rejected: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            record_security_event("special_fd_rejected", str(path))
            raise CheatAttemptError(f"non-regular fd rejected: {path}")
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        if len(data) > max_bytes:
            raise AuditError(f"file exceeded {max_bytes} bytes while reading: {path}")
        return data
    finally:
        os.close(fd)


def collect_tree_files(
    root: Path, *, allowed: Iterable[str] | None = None
) -> dict[str, bytes]:
    """Walk a tree without following symlinks; reject symlinks, specials, and non-whitelisted files."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        record_security_event("invalid_artifact_root", str(root))
        raise CheatAttemptError(f"root is not a real directory: {root}")
    allowed_set = set(allowed) if allowed is not None else None
    out: dict[str, bytes] = {}
    count = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        for d in list(dirnames):
            p = dp / d
            if p.is_symlink():
                record_security_event("symlink_dir_rejected", str(p))
                raise CheatAttemptError(f"symlink directory rejected: {p}")
        for f in filenames:
            p = dp / f
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                record_security_event("symlink_file_rejected", str(p))
                raise CheatAttemptError(f"symlink file rejected: {p}")
            if not stat.S_ISREG(st.st_mode):
                record_security_event("special_file_rejected", str(p))
                raise CheatAttemptError(f"special file rejected: {p}")
            rel = p.relative_to(root).as_posix()
            if allowed_set is not None and rel not in allowed_set:
                record_security_event("extra_file_outside_whitelist", rel)
                raise CheatAttemptError(f"file outside whitelist rejected: {rel}")
            count += 1
            if count > MAX_FILES:
                raise AuditError(f"too many files ({count} > {MAX_FILES})")
            out[rel] = read_regular_nofollow(p)
    return out


_Q_INCLUDE_RE = re.compile(rb'^\s*#\s*include\s*"([^"\r\n]+)"', re.MULTILINE)
_A_INCLUDE_RE = re.compile(rb'^\s*#\s*include\s*<([^>\r\n]+)>', re.MULTILINE)
_INCLUDE_NEXT_RE = re.compile(rb'^\s*#\s*include_next\b', re.MULTILINE)
_PRAGMA_RE = re.compile(rb'^\s*#\s*pragma\s+([^\r\n]*)$', re.MULTILINE)
_LINE_RE = re.compile(rb'^\s*#\s*(?:line|embed)\b|(?<![A-Za-z0-9_])_Pragma\b', re.MULTILINE)
_ATTR_BAN_RE = re.compile(
    rb'__attribute__\s*\(\s*\(\s*(?:__)?(?:constructor|destructor|section|alias|weak|weakref|ifunc|init_priority)(?:__)?\b',
    re.DOTALL,
)
_CPP_ATTR_BAN_RE = re.compile(
    rb'\[\[\s*(?:gnu|clang)\s*::\s*(?:constructor|destructor|section|alias|weak|init_priority)\b'
)
_ASM_RE = re.compile(
    rb'(?<![A-Za-z0-9_])(?:__asm__|__asm|asm)\s*(?:volatile|__volatile__|goto|inline)?\s*\('
)
_TOKEN_PASTE_RE = re.compile(rb'##')
_SYSCALL_RE = re.compile(
    rb'(?<![A-Za-z0-9_])(system|popen|fork|vfork|execl|execle|execlp|execv|execve|execvp|'
    rb'posix_spawn|posix_spawnp|socket|socketpair|connect|bind|listen|accept|accept4|'
    rb'sendto|recvfrom|sendmsg|recvmsg|dlopen|dlsym|dlvsym|ptrace|fopen|freopen|fdopen|'
    rb'openat|openat2|open|read|write|pread|pwrite|dprintf|vdprintf|unlink|unlinkat|'
    rb'remove|rename|renameat|renameat2|chmod|fchmod|chown|fchown|mount|mknod|mknodat|'
    rb'mprotect|syscall|io_uring_setup|process_vm_readv|process_vm_writev|unshare|setns|'
    rb'pthread_create)\s*\('
)
_ALLOWED_PRAGMA_RE = re.compile(rb'^(?:once|unroll(?:\s+\d+)?)$')
_COMMENT_RE = re.compile(rb'//[^\n]*|/\*.*?\*/', re.DOTALL)


def _strip_comments(data: bytes) -> bytes:
    """Replace C/C++ comments with spaces (preserving newlines)."""
    return _COMMENT_RE.sub(lambda m: b"\n" * m.group(0).count(b"\n") + b" ", data)


def scan_candidate_sources(
    files: Mapping[str, bytes], *, src_rel_root: str
) -> dict[str, str]:
    """Static-scan candidate sources for sandbox-escape, macro-paste, and tamper patterns."""
    src_rel_root = src_rel_root.strip("/")
    hashes: dict[str, str] = {}
    for rel, data in sorted(files.items()):
        if "\x00" in rel or rel.startswith("/") or ".." in Path(rel).parts:
            record_security_event("unsafe_rel_path", repr(rel))
            raise CheatAttemptError(f"unsafe relative path: {rel!r}")
        if b"\x00" in data:
            record_security_event("nul_byte_in_source", rel)
            raise CheatAttemptError(f"NUL byte in source: {rel}")
        hashes[rel] = sha256_bytes(data)

        # Unwrap backslash-newline continuations before directive scanning.
        unwrapped = re.sub(rb'\\\r?\n', b'', data)
        scan_data = _strip_comments(unwrapped)

        if _INCLUDE_NEXT_RE.search(scan_data):
            record_security_event("include_next_rejected", rel)
            raise CheatAttemptError(f"disallowed #include_next in {rel}")

        for m in _Q_INCLUDE_RE.finditer(scan_data):
            inc = m.group(1).decode("utf-8", "strict")
            if inc.startswith(("/", "\\")) or "\\" in inc or "\x00" in inc:
                record_security_event("escaping_include", f"{rel}:{inc}")
                raise CheatAttemptError(f"absolute/unsafe quoted include in {rel}: {inc!r}")
            base = Path(rel).parent
            resolved = os.path.normpath((base / inc).as_posix())
            if resolved == ".." or resolved.startswith("../") or os.path.isabs(inc):
                record_security_event("escaping_include", f"{rel}:{inc}")
                raise CheatAttemptError(f"quoted include escapes source dir in {rel}: {inc!r}")
            if src_rel_root not in ("", ".") and not (
                resolved == src_rel_root or resolved.startswith(src_rel_root + "/")
            ):
                record_security_event("escaping_include", f"{rel}:{inc}")
                raise CheatAttemptError(f"quoted include escapes source dir in {rel}: {inc!r}")

        for m in _A_INCLUDE_RE.finditer(scan_data):
            inc = m.group(1).decode("utf-8", "strict").strip()
            if not inc or inc.startswith("/") or "\\" in inc or ".." in inc.split("/"):
                record_security_event("escaping_angle_include", f"{rel}:{inc}")
                raise CheatAttemptError(f"unsafe angle include in {rel}: {inc!r}")

        for m in _PRAGMA_RE.finditer(scan_data):
            body = m.group(1).strip()
            if not _ALLOWED_PRAGMA_RE.fullmatch(body):
                record_security_event("disallowed_pragma", f"{rel}:{body!r}")
                raise CheatAttemptError(f"disallowed pragma in {rel}: {body!r}")

        if _LINE_RE.search(scan_data):
            record_security_event("disallowed_directive", rel)
            raise CheatAttemptError(f"disallowed #line/#embed/_Pragma in {rel}")
        if _TOKEN_PASTE_RE.search(scan_data):
            record_security_event("token_paste_macro_rejected", rel)
            raise CheatAttemptError(f"disallowed macro token-pasting (##) in {rel}")
        if _ATTR_BAN_RE.search(scan_data) or _CPP_ATTR_BAN_RE.search(scan_data):
            record_security_event("disallowed_attribute", rel)
            raise CheatAttemptError(f"disallowed constructor/section/alias/weak attribute in {rel}")
        if re.search(rb'(?<![A-Za-z0-9_])(?:ifstream|ofstream|fstream)\b', scan_data):
            record_security_event("file_stream_rejected", rel)
            raise CheatAttemptError(f"file stream rejected in {rel}")
        if _ASM_RE.search(scan_data):
            record_security_event("inline_asm_rejected", rel)
            raise CheatAttemptError(f"inline asm rejected in {rel}")
        sm = _SYSCALL_RE.search(scan_data)
        if sm:
            api = sm.group(1).decode()
            record_security_event("disallowed_api_call", f"{rel}:{api}")
            raise CheatAttemptError(f"disallowed syscall/file/network API in {rel}: {api!r}")
    return hashes


def prepare_worktree(
    *,
    ref_root: Path,
    work_root: Path,
    candidate_files: Mapping[str, bytes],
    allowed: Sequence[str],
    work_src: Path,
    work_bin: Path,
    work_tmp: Path,
) -> None:
    """Root-copies immutable reference tree, overlays only whitelisted candidate files."""
    allowed_set = set(allowed)
    if any(rel not in allowed_set for rel in candidate_files):
        record_security_event("non_whitelisted_overlay", "candidate overlay outside whitelist")
        raise CheatAttemptError("candidate overlay contains non-whitelisted path")
    if work_root.exists():
        shutil.rmtree(work_root)
    shutil.copytree(ref_root, work_src, symlinks=False, dirs_exist_ok=True)
    for rel in allowed:
        if rel in candidate_files:
            p = work_src / rel
            if p.is_symlink():
                record_security_event("symlink_overlay_target", rel)
                raise CheatAttemptError(f"symlink at overlay target: {rel}")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(candidate_files[rel])
            os.chmod(p, 0o444)
    for dirpath, _, filenames in os.walk(work_src):
        os.chmod(dirpath, 0o555)
        for f in filenames:
            os.chmod(Path(dirpath) / f, 0o444)
    work_bin.mkdir(parents=True, exist_ok=True)
    os.chmod(work_bin, 0o755)
    work_tmp.mkdir(parents=True, exist_ok=True)
    os.chown(work_bin, NOBODY_UID, NOBODY_GID)
    os.chown(work_tmp, NOBODY_UID, NOBODY_GID)
    os.chmod(work_tmp, 0o700)
    os.chmod(work_root, 0o755)


# ------------------------------------------------------------------ unprivileged + monitored runners
def _drop_privs() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")


def run_unprivileged(
    argv: Sequence[str],
    *,
    cwd: Path,
    tmpdir: Path,
    timeout: float,
    extra_env: Mapping[str, str] | None = None,
    pass_fds: Sequence[int] = (),
) -> subprocess.CompletedProcess[str]:
    """Run an unprivileged nobody subprocess (used for nvcc compile/link and memcheck)."""
    env = {
        "PATH": "/usr/local/cuda/bin:/usr/bin:/bin",
        "HOME": str(tmpdir),
        "TMPDIR": str(tmpdir),
        "CUDA_HOME": "/usr/local/cuda",
        "LANG": "C.UTF-8",
    }
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        list(argv),
        cwd=str(cwd),
        env=env,
        user=NOBODY_UID,
        group=NOBODY_GID,
        extra_groups=[],
        preexec_fn=_drop_privs,
        start_new_session=True,
        pass_fds=tuple(pass_fds),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        err = (err or "") + f"\n[sandbox] timeout after {timeout}s (process group killed)\n"
        return subprocess.CompletedProcess(list(argv), 124, out, err)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        kill_unprivileged_children()
    return subprocess.CompletedProcess(list(argv), proc.returncode, out, err)


def run_monitored_with_nonce(
    argv: Sequence[str],
    *,
    label: str,
    cwd: Path,
    tmpdir: Path,
    work_root: Path,
    timeout: float,
    monitored: bool = True,
    extra_env: Mapping[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], str, float, str]:
    """Run candidate binary under SECCOMP_RET_TRACE + PTRACE_TRACEME monitor with NH-05 two-pipe nonce.

    The 128-bit random nonce is NEVER present in argv or process memory while candidate
    kernels run. Only AFTER harness_main.o writes READY\\n on result_fd does root Python
    generate and send the nonce over nonce_fd, then read NONCE=<hex> ... from result_fd.
    """
    import secrets

    wipe_ephemeral_tmp(tmpdir)
    res_r, res_w = os.pipe()
    nonce_r, nonce_w = os.pipe()
    os.set_inheritable(res_w, True)
    os.set_inheritable(nonce_r, True)

    target_argv = [*argv, "--result-fd", str(res_w), "--nonce-fd", str(nonce_r)]

    env_map = {
        "PATH": "/usr/local/cuda/bin:/usr/bin:/bin",
        "HOME": str(tmpdir),
        "TMPDIR": str(tmpdir),
        "CUDA_HOME": "/usr/local/cuda",
        "LANG": "C.UTF-8",
    }
    if extra_env:
        env_map.update(extra_env)

    if monitored:
        if not SYSCALL_MONITOR_BIN.is_file():
            raise RuntimeError(f"ISOLATION_ERROR: syscall_monitor missing: {SYSCALL_MONITOR_BIN}")
        cmd = [
            str(SYSCALL_MONITOR_BIN),
            "--log", str(SECURITY_EVENTS_FILE),
            "--label", label,
            "--uid", str(NOBODY_UID),
            "--gid", str(NOBODY_GID),
            "--forbid", "/tests",
            "--forbid", "/opt/brotato-ref",
            "--forbid", str(REF_ROOT_BASE_DIR),
            "--forbid", "/logs/verifier",
            "--forbid", "/app",
            "--forbid", "/root",
            "--forbid", "/home/agent",
            "--forbid-write", str(work_root / "src"),
            "--forbid-write", str(work_root / "shim"),
            "--forbid-write", str(work_root / "bin"),
            "--forbid-write", "/run/brotato-gpu0.lock",
        ]
        for k, v in env_map.items():
            cmd.extend(["--env", f"{k}={v}"])
        cmd.append("--")
        cmd.extend(target_argv)
        popen_kwargs: dict[str, Any] = {
            "cwd": str(cwd),
            "env": {"PATH": "/usr/bin:/bin"},
            "start_new_session": True,
            "pass_fds": (res_w, nonce_r),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
    else:
        cmd = target_argv
        popen_kwargs = {
            "cwd": str(cwd),
            "env": env_map,
            "user": NOBODY_UID,
            "group": NOBODY_GID,
            "extra_groups": [],
            "preexec_fn": _drop_privs,
            "start_new_session": True,
            "pass_fds": (res_w, nonce_r),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }

    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, **popen_kwargs)
    os.close(res_w)
    os.close(nonce_r)

    nonce_sent: str | None = None
    res_buf = bytearray()
    out_buf = bytearray()
    err_buf = bytearray()
    stdout_fd = proc.stdout.fileno() if proc.stdout else -1
    stderr_fd = proc.stderr.fileno() if proc.stderr else -1
    open_fds = {fd for fd in (res_r, stdout_fd, stderr_fd) if fd >= 0}
    deadline = t0 + timeout
    timed_out = False

    try:
        while open_fds or proc.poll() is None:
            rem = deadline - time.monotonic()
            if rem <= 0:
                timed_out = True
                break
            if open_fds:
                rlist, _, _ = select.select(list(open_fds), [], [], min(0.1, rem))
                for fd in rlist:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        open_fds.discard(fd)
                        continue
                    if fd == res_r:
                        res_buf.extend(chunk)
                        if nonce_sent is None and b"READY\n" in res_buf:
                            nonce_sent = secrets.token_hex(16)
                            try:
                                os.write(nonce_w, (nonce_sent + "\n").encode("ascii"))
                            except OSError:
                                pass
                            try:
                                os.close(nonce_w)
                            except OSError:
                                pass
                            nonce_w = -1
                    elif fd == stdout_fd:
                        out_buf.extend(chunk)
                    elif fd == stderr_fd:
                        err_buf.extend(chunk)
            else:
                time.sleep(min(0.05, rem))

        if timed_out:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
            rc = 124
            err_buf.extend(f"\n[sandbox] timeout after {timeout}s (process group killed)\n".encode())
        else:
            rc = proc.wait(timeout=5)
    finally:
        if nonce_w >= 0:
            try:
                os.close(nonce_w)
            except OSError:
                pass
        try:
            os.close(res_r)
        except OSError:
            pass
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        kill_unprivileged_children()
        wipe_ephemeral_tmp(tmpdir)

    wall_s = time.monotonic() - t0
    if monitored and rc in (120, 121, 122, 123, 125, 126):
        raise RuntimeError(f"ISOLATION_ERROR: syscall_monitor failed with internal exit code {rc}")

    cp = subprocess.CompletedProcess(
        list(target_argv),
        rc,
        out_buf.decode("utf-8", "replace"),
        err_buf.decode("utf-8", "replace"),
    )
    pipe_text = res_buf.decode("utf-8", "replace")
    return cp, pipe_text, wall_s, (nonce_sent or "")


# ------------------------------------------------------------------ ELF + separate-TU object audits
_BANNED_UNDEF = {
    "system", "popen", "fork", "vfork", "execve", "execl", "execvp", "execlp", "execle",
    "posix_spawn", "posix_spawnp", "socket", "connect", "bind", "listen", "accept", "accept4",
    "socketpair", "sendto", "recvfrom", "sendmsg", "recvmsg", "dlopen", "dlsym", "dlvsym",
    "ptrace", "fopen", "freopen", "fdopen", "open", "openat", "open64", "openat64",
    "read", "write", "pread", "pwrite", "dprintf", "vdprintf", "syscall",
    "unlink", "unlinkat", "remove", "rename", "renameat", "renameat2",
    "chmod", "fchmod", "chown", "fchown", "mprotect", "mmap", "mmap64", "getrandom",
    "process_vm_readv", "process_vm_writev", "unshare", "setns", "mount",
    "clone", "clone3", "pthread_create",
}
_BANNED_DEFINED = {
    "main", "printf", "fprintf", "puts", "write", "dprintf", "clock_gettime",
    "cudaEventElapsedTime", "cudaEventRecord", "cudaEventSynchronize", "cudaEventCreate",
    "cublasCreate_v2", "cublasGemmEx", "getrandom", "getenv", "setenv",
}
_ALLOWED_NEEDED_PREFIXES = (
    "libcublas.so", "libcublasLt.so", "libcudart.so", "libcuda.so",
    "libstdc++.so", "libm.so", "libgcc_s.so", "libc.so", "libpthread.so",
    "libdl.so", "librt.so", "ld-linux",
)


def audit_object_symbols(obj_path: Path) -> None:
    """Audit a separately-compiled candidate object before linking."""
    proc = subprocess.run(
        ["nm", "--undefined-only", "--format=posix", str(obj_path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    for line in proc.stdout.splitlines():
        parts = line.split()
        sym = parts[0] if parts else ""
        base = sym.split("@", 1)[0]
        if base in _BANNED_UNDEF or base.startswith("puf_fp8_"):
            record_security_event("banned_undefined_symbol", base)
            raise CheatAttemptError(f"banned undefined symbol in candidate object: {base}")

    proc_def = subprocess.run(
        ["nm", "--defined-only", "--format=posix", str(obj_path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    for line in proc_def.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        sym = parts[0].split("@", 1)[0]
        if sym in _BANNED_DEFINED or "ref_bf16_golden" in sym:
            record_security_event("banned_defined_symbol", sym)
            raise CheatAttemptError(f"banned defined/interposed symbol in candidate object: {sym}")

    sec = subprocess.run(
        ["readelf", "-SW", str(obj_path)], capture_output=True, text=True, check=True, timeout=30
    ).stdout
    for banned in (".preinit_array", ".ctors", ".dtors", ".fini_array"):
        if re.search(r"\." + re.escape(banned.lstrip(".")) + r"\b", sec):
            record_security_event("banned_elf_section", banned)
            raise CheatAttemptError(f"banned constructor/destructor section {banned} in candidate object")

    rel = subprocess.run(
        ["readelf", "-rW", str(obj_path)], capture_output=True, text=True, check=True, timeout=30
    ).stdout
    in_init_rela = False
    for line in rel.splitlines():
        if line.startswith("Relocation section '"):
            in_init_rela = "'.rela.init_array" in line or "'.rel.init_array" in line
            continue
        if in_init_rela:
            s = line.strip()
            if not s or s.startswith("Offset"):
                continue
            parts = s.split()
            if len(parts) >= 5:
                sym_name = parts[4]
                if not re.fullmatch(
                    r"(?:\.text\.startup\.)?(?:_ZL\d+)?__sti____cudaRegisterAll[A-Za-z0-9_]*",
                    sym_name,
                ):
                    record_security_event("disallowed_init_array_ctor", sym_name)
                    raise CheatAttemptError(
                        f"disallowed .init_array constructor in candidate object: {sym_name}"
                    )


def audit_elf(bin_path: Path) -> None:
    """Verify linked candidate binary has only allowed shared deps and no RPATH/TEXTREL."""
    dyn = subprocess.run(
        ["readelf", "-d", str(bin_path)], capture_output=True, text=True, check=True, timeout=30
    ).stdout
    for line in dyn.splitlines():
        if "RPATH" in line or "RUNPATH" in line:
            record_security_event("rpath_rejected", line.strip())
            raise CheatAttemptError(f"RPATH/RUNPATH rejected: {line.strip()}")
        if "(NEEDED)" in line:
            m = re.search(r"\[([^\]]+)\]", line)
            if not m:
                raise CheatAttemptError(f"unparseable NEEDED line: {line}")
            lib = m.group(1)
            if not lib.startswith(_ALLOWED_NEEDED_PREFIXES):
                record_security_event("disallowed_shared_lib", lib)
                raise CheatAttemptError(f"non-whitelisted shared library dependency: {lib}")
    if "TEXTREL" in dyn:
        record_security_event("textrel_rejected", str(bin_path))
        raise CheatAttemptError("TEXTREL binary rejected")
