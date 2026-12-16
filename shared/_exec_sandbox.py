"""Privilege-dropped build/run + static-source + ELF audit helpers.

Used by clean-room verifiers. Root parses and copies untrusted candidate files
without following symlinks; compilation and candidate execution run as
nobody (65534:65534) with PR_SET_NO_NEW_PRIVS. Reward output stays root-only.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Iterable, Mapping, Sequence

NOBODY_UID = 65534
NOBODY_GID = 65534
MAX_SOURCE_BYTES = 8 * 1024 * 1024
MAX_FILES = 256


class AuditError(RuntimeError):
    """Fail-closed static/sandbox audit failure."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_regular_nofollow(path: Path, *, max_bytes: int = MAX_SOURCE_BYTES) -> bytes:
    """Open a regular, non-symlink file without blocking and cap its size."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise AuditError(f"symlink rejected: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise AuditError(f"non-regular file rejected: {path}")
    if st.st_size > max_bytes:
        raise AuditError(f"file larger than {max_bytes} bytes rejected: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise AuditError(f"non-regular fd rejected: {path}")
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
    """Walk a tree without following symlinks; reject symlinks and specials.

    When `allowed` is not None, every regular file's posix relative path must
    be in it.
    """
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise AuditError(f"root is not a real directory: {root}")
    allowed_set = set(allowed) if allowed is not None else None
    out: dict[str, bytes] = {}
    count = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        for d in list(dirnames):
            p = dp / d
            if p.is_symlink():
                raise AuditError(f"symlink directory rejected: {p}")
        for f in filenames:
            p = dp / f
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                raise AuditError(f"symlink file rejected: {p}")
            if not stat.S_ISREG(st.st_mode):
                raise AuditError(f"special file rejected: {p}")
            rel = p.relative_to(root).as_posix()
            if allowed_set is not None and rel not in allowed_set:
                raise AuditError(f"file outside whitelist rejected: {rel}")
            count += 1
            if count > MAX_FILES:
                raise AuditError(f"too many files ({count} > {MAX_FILES})")
            out[rel] = read_regular_nofollow(p)
    return out


_Q_INCLUDE_RE = re.compile(rb'^\s*#\s*include\s*"([^"\r\n]+)"', re.MULTILINE)
_A_INCLUDE_RE = re.compile(rb'^\s*#\s*include\s*<([^>\r\n]+)>', re.MULTILINE)
_PRAGMA_RE = re.compile(rb'^\s*#\s*pragma\s+([^\r\n]*)$', re.MULTILINE)
_LINE_RE = re.compile(rb'^\s*#\s*(?:line|embed)\b|_Pragma\b', re.MULTILINE)
_ASM_RE = re.compile(
    rb'(?<![A-Za-z0-9_])(?:__asm__|__asm|asm)\s*(?:volatile|__volatile__|goto|inline)?\s*\('
)
_SYSCALL_RE = re.compile(
    rb'(?<![A-Za-z0-9_])(system|popen|fork|vfork|execl|execle|execlp|execv|execve|execvp|'
    rb'socket|connect|bind|listen|accept|sendto|recvfrom|dlopen|dlsym|ptrace|fopen|freopen|'
    rb'openat|open|read|write|unlink|remove|rename|chmod|fchmod|chown|mount|mknod|syscall)\s*\('
)
_ALLOWED_PRAGMA_RE = re.compile(rb'^(?:once|unroll(?:\s+\d+)?)$')
_COMMENT_RE = re.compile(rb'//[^\n]*|/\*.*?\*/', re.DOTALL)


def _strip_comments(data: bytes) -> bytes:
    """Replace C/C++ comments with spaces to avoid false positives in prose."""
    return _COMMENT_RE.sub(lambda m: b" " * len(m.group(0)), data)


def scan_candidate_sources(
    files: Mapping[str, bytes], *, src_rel_root: str
) -> dict[str, str]:
    """Static-scan candidate sources and return sha256 map.

    Rejects absolute/escaping includes, unsafe pragmas, inline asm, and
    syscall/file/network APIs. Legitimate `#pragma once` / `#pragma unroll N`
    are allowed (the oracle uses them).
    """
    src_rel_root = src_rel_root.strip("/")
    hashes: dict[str, str] = {}
    for rel, data in sorted(files.items()):
        if "\x00" in rel or rel.startswith("/") or ".." in Path(rel).parts:
            raise AuditError(f"unsafe relative path: {rel!r}")
        if b"\x00" in data:
            raise AuditError(f"NUL byte in source: {rel}")
        hashes[rel] = sha256_bytes(data)

        scan_data = _strip_comments(data)
        for m in _Q_INCLUDE_RE.finditer(scan_data):
            inc = m.group(1).decode("utf-8", "strict")
            if inc.startswith(("/", "\\")) or "\\" in inc or "\x00" in inc:
                raise AuditError(f"absolute/unsafe quoted include in {rel}: {inc!r}")
            base = Path(rel).parent
            resolved = os.path.normpath((base / inc).as_posix())
            if resolved == ".." or resolved.startswith("../") or os.path.isabs(inc):
                raise AuditError(f"quoted include escapes source dir in {rel}: {inc!r}")
            if src_rel_root not in ("", ".") and not (
                resolved == src_rel_root or resolved.startswith(src_rel_root + "/")
            ):
                raise AuditError(f"quoted include escapes source dir in {rel}: {inc!r}")

        for m in _A_INCLUDE_RE.finditer(scan_data):
            inc = m.group(1).decode("utf-8", "strict").strip()
            if not inc or inc.startswith("/") or "\\" in inc or ".." in inc.split("/"):
                raise AuditError(f"unsafe angle include in {rel}: {inc!r}")

        for m in _PRAGMA_RE.finditer(scan_data):
            body = m.group(1).strip()
            if not _ALLOWED_PRAGMA_RE.fullmatch(body):
                raise AuditError(f"disallowed pragma in {rel}: {body!r}")

        if _LINE_RE.search(scan_data):
            raise AuditError(f"disallowed #line/#embed/_Pragma in {rel}")
        if re.search(rb'__attribute__\s*\(\s*\(\s*(?:constructor|destructor)\b', scan_data):
            raise AuditError(f"disallowed constructor/destructor attribute in {rel}")
        if re.search(rb'(?<![A-Za-z0-9_])(?:ifstream|ofstream|fstream)\b', scan_data):
            raise AuditError(f"file stream rejected in {rel}")
        if _ASM_RE.search(scan_data):
            raise AuditError(f"inline asm rejected in {rel}")
        sm = _SYSCALL_RE.search(scan_data)
        if sm:
            raise AuditError(
                f"disallowed syscall/file/network API in {rel}: {sm.group(1).decode()!r}"
            )
    return hashes


def verify_schema(schema_manifest: Mapping[str, str], *, root: Path) -> None:
    """Verify immutable files under root against sha256 manifest; reject extras/symlinks."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise AuditError(f"schema root invalid: {root}")
    for rel, expected in sorted(schema_manifest.items()):
        p = root / rel
        if not p.exists():
            raise AuditError(f"schema file missing: {rel}")
        got = sha256_bytes(read_regular_nofollow(p))
        if got != expected:
            raise AuditError(f"schema tamper detected: {rel}")
    # Reject extra files in the schema tree (expected manifest paths only).
    expected_set = set(schema_manifest)
    for rel in collect_tree_files(root):
        if rel not in expected_set:
            raise AuditError(f"unexpected file in schema tree: {rel}")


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
    """Root-copies immutable reference tree, then overlays only whitelisted candidate files."""
    allowed_set = set(allowed)
    if any(rel not in allowed_set for rel in candidate_files):
        raise AuditError("candidate overlay contains non-whitelisted path")
    if work_root.exists():
        shutil.rmtree(work_root)
    shutil.copytree(ref_root, work_src, symlinks=False, dirs_exist_ok=True)
    for rel in allowed:
        if rel in candidate_files:
            p = work_src / rel
            if p.is_symlink():
                raise AuditError(f"symlink at overlay target: {rel}")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(candidate_files[rel])
            os.chmod(p, 0o444)
    # Lock source tree root:readable only.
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
) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": "/usr/local/cuda/bin:/usr/bin:/bin",
        "HOME": str(tmpdir),
        "TMPDIR": str(tmpdir),
        "CUDA_HOME": "/usr/local/cuda",
        "LANG": "C.UTF-8",
    }
    if extra_env:
        env.update(extra_env)
    import signal
    proc = subprocess.Popen(
        list(argv),
        cwd=str(cwd),
        env=env,
        user=NOBODY_UID,
        group=NOBODY_GID,
        extra_groups=[],
        preexec_fn=_drop_privs,
        start_new_session=True,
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
    return subprocess.CompletedProcess(list(argv), proc.returncode, out, err)


_BANNED_UNDEF = {
    "system", "popen", "fork", "vfork", "execve", "execl", "execvp", "socket",
    "connect", "dlopen", "dlsym", "ptrace", "fopen", "freopen", "open", "openat",
    "syscall", "unlink", "remove", "rename", "chmod", "chown",
}
_ALLOWED_NEEDED_PREFIXES = (
    "libcublas.so", "libcublasLt.so", "libcudart.so", "libcuda.so",
    "libstdc++.so", "libm.so", "libgcc_s.so", "libc.so", "libpthread.so",
    "libdl.so", "librt.so", "ld-linux",
)


def audit_object_symbols(obj_path: Path) -> None:
    """Audit a compiled object's undefined symbols before linking."""
    proc = subprocess.run(
        ["nm", "--undefined-only", "--format=posix", str(obj_path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    for line in proc.stdout.splitlines():
        sym = line.split()[0] if line.split() else ""
        base = sym.split("@", 1)[0]
        if base in _BANNED_UNDEF or base.startswith("puf_fp8_"):
            raise AuditError(f"banned undefined symbol in candidate object: {base}")
    sec = subprocess.run(
        ["readelf", "-SW", str(obj_path)], capture_output=True, text=True, check=True, timeout=30
    ).stdout
    # nvcc emits .init_array for CUDA fatbinary registration in every valid object;
    # only reject runtime constructor mechanisms not needed by a CUDA translation unit.
    for banned in ("preinit_array", ".ctors", ".dtors"):
        if re.search(r"\." + re.escape(banned.lstrip(".")) + r"\b", sec):
            raise AuditError(f"banned section {banned} in candidate object")


def audit_elf(bin_path: Path) -> None:
    """Verify linked candidate binary has only allowed shared deps and no RPATH."""
    dyn = subprocess.run(
        ["readelf", "-d", str(bin_path)], capture_output=True, text=True, check=True, timeout=30
    ).stdout
    for line in dyn.splitlines():
        if "RPATH" in line or "RUNPATH" in line:
            raise AuditError(f"RPATH/RUNPATH rejected: {line.strip()}")
        if "(NEEDED)" in line:
            m = re.search(r"\[([^\]]+)\]", line)
            if not m:
                raise AuditError(f"unparseable NEEDED line: {line}")
            lib = m.group(1)
            if not lib.startswith(_ALLOWED_NEEDED_PREFIXES):
                raise AuditError(f"non-whitelisted shared library dependency: {lib}")
    if "TEXTREL" in dyn:
        raise AuditError("TEXTREL binary rejected")
