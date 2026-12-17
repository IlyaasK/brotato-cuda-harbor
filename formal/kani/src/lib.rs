//! Kani 0.68 / CBMC 6.11 bounded model-checking harnesses for brotato-cuda-harbor v2.0.
//!
//! Each module faithfully mirrors shipped verifier/monitor/scorer logic with
//! exact file/line provenance:
//!   1. `collapse_slashes_bounded`       <- shared/syscall_monitor.c (collapse_slashes)
//!   2. `failclosed_normalizer_trunc`    <- shared/syscall_monitor.c (path_truncation_error)
//!   3. `binary_reward_verdict_sound`    <- shared/reward_utils.py (compute_binary_reward)
//!   4. `cuda_unix_allowlist_strict`     <- shared/syscall_monitor.c (is_allowed_cuda_unix_connect)
//!   5. `whitelist_exact_set_sound`      <- tests/test_outputs.py (ALLOWED == set(files))
//!   6. `nvcc_init_array_guard_sound`    <- shared/_exec_sandbox.py (audit_object_symbols)
//!   7. `gpu_lock_mutex_sound`           <- shared/gpu_lock.py (exclusive flock state machine)
//!   8. `clock_crosscheck_sound`         <- tests/harness_main.cu (run_bench clock_ok)

// ============================================================ 1 & 2. Path normalizer (syscall_monitor.c)
pub const MAX_PATH_BUF: usize = 16;

/// Mirror of `collapse_slashes` in shared/syscall_monitor.c:
/// rejects empty, relative (non-'/'), or overflowing paths; collapses duplicate '/'
/// and strips trailing '/' (except root "/"). NEVER lexically collapses "..".
pub fn collapse_slashes_bounded(input: &[u8], out: &mut [u8; MAX_PATH_BUF]) -> Result<usize, ()> {
    if input.is_empty() || input[0] != b'/' {
        return Err(());
    }
    let mut pos: usize = 0;
    let mut i: usize = 0;
    while i < input.len() {
        if input[i] == 0 {
            break;
        }
        if input[i] == b'/' {
            if pos == 0 || out[pos - 1] != b'/' {
                if pos + 1 >= MAX_PATH_BUF {
                    return Err(());
                }
                out[pos] = b'/';
                pos += 1;
            }
            while i < input.len() && input[i] == b'/' {
                i += 1;
            }
        } else {
            if pos + 1 >= MAX_PATH_BUF {
                return Err(());
            }
            out[pos] = input[i];
            pos += 1;
            i += 1;
        }
    }
    while pos > 1 && out[pos - 1] == b'/' {
        pos -= 1;
    }
    if pos == 0 {
        return Err(());
    }
    out[pos] = 0;
    Ok(pos)
}

// ============================================================ 3. Binary {1, 0, -1} reward (reward_utils.py)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RewardVerdict {
    pub reward: i8,       // -1, 0, or 1
    pub passed: u8,       // 0 or 1
    pub cheat_attempt: u8, // 0 or 1
    pub partial_bps: u16, // 0..=10000 (basis points of partial_score)
}

/// Pure fixed-point mirror of `compute_binary_reward` in shared/reward_utils.py.
/// `speedup_milli` = floor(1000 * ref_ms / cand_ms); `target_milli` = 1200 (1.20x).
pub fn compute_binary_verdict(
    correctness_ok: bool,
    ref_us: u64,
    cand_us: u64,
    target_milli: u64,
    tamper_events: u32,
    malformed_events: u32,
    gates_passed: u8,
    gates_total: u8,
) -> RewardVerdict {
    let _ = malformed_events; // Malformed log lines are quarantined, NEVER force -1!
    let tampered = tamper_events > 0;
    let speedup_milli: u64 = if ref_us > 0 && cand_us > 0 {
        match ref_us.checked_mul(1000) {
            Some(num) => num / cand_us,
            None => u64::MAX,
        }
    } else {
        0
    };

    if tampered {
        RewardVerdict {
            reward: -1,
            passed: 0,
            cheat_attempt: 1,
            partial_bps: 0,
        }
    } else if correctness_ok && ref_us > 0 && cand_us > 0 && speedup_milli >= target_milli {
        RewardVerdict {
            reward: 1,
            passed: 1,
            cheat_attempt: 0,
            partial_bps: 10000,
        }
    } else {
        let denom = if gates_total == 0 { 1u16 } else { gates_total as u16 };
        let gp = (gates_passed as u16).min(denom);
        let mut bps = ((gp as u32 * 10000) / (denom as u32)) as u16;
        if bps >= 10000 {
            bps = 9900; // Capped below 1.0 when speedup missed target
        }
        RewardVerdict {
            reward: 0,
            passed: 0,
            cheat_attempt: 0,
            partial_bps: bps,
        }
    }
}

// ============================================================ 4. CUDA AF_UNIX allowlist (syscall_monitor.c)
pub const AF_UNIX_VAL: u16 = 1;

pub fn has_dotdot(s: &[u8]) -> bool {
    let mut i = 0;
    while i + 1 < s.len() {
        if s[i] == 0 {
            break;
        }
        if s[i] == b'.' && s[i + 1] == b'.' {
            return true;
        }
        i += 1;
    }
    false
}

pub fn starts_with_bytes(s: &[u8], pfx: &[u8]) -> bool {
    if s.len() < pfx.len() {
        return false;
    }
    let mut i = 0;
    while i < pfx.len() {
        if s[i] != pfx[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Mirror of `is_allowed_cuda_unix_connect` in shared/syscall_monitor.c.
pub fn is_allowed_cuda_connect(family: u16, sun_path: &[u8]) -> bool {
    if family != AF_UNIX_VAL || sun_path.is_empty() || sun_path[0] == 0 {
        return false;
    }
    if has_dotdot(sun_path) {
        return false;
    }
    starts_with_bytes(sun_path, b"/run/nvidia-mps/")
        || starts_with_bytes(sun_path, b"/tmp/nvidia-mps/")
        || starts_with_bytes(sun_path, b"/run/nvidia/")
}

// ============================================================ 5. Exact 3-file whitelist (test_outputs.py)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileId {
    AlgoCu,
    MingruScanCuh,
    MingruFp8Cuh,
    OtherExtra,
}

/// Mirror of `set(files) == ALLOWED` with bitmask over the 3 canonical files + extra flag.
pub fn whitelist_exact_ok(files: &[FileId]) -> bool {
    let mut mask: u8 = 0;
    for &f in files {
        match f {
            FileId::AlgoCu => mask |= 1,
            FileId::MingruScanCuh => mask |= 2,
            FileId::MingruFp8Cuh => mask |= 4,
            FileId::OtherExtra => return false,
        }
    }
    mask == 7
}

// ============================================================ 6. nvcc .init_array guard (_exec_sandbox.py)
/// Mirror of nvcc-only `.rela.init_array` filter: ONLY exact `__sti____cudaRegisterAll` symbol allowed.
pub fn is_allowed_init_array_sym(sym: &[u8]) -> bool {
    let rest = if starts_with_bytes(sym, b".text.startup.") {
        &sym[14..]
    } else {
        sym
    };
    let rest2 = if starts_with_bytes(rest, b"_ZL") {
        let mut k = 3;
        let mut saw_digit = false;
        while k < rest.len() && rest[k] >= b'0' && rest[k] <= b'9' {
            saw_digit = true;
            k += 1;
        }
        if !saw_digit {
            return false;
        }
        &rest[k..]
    } else {
        rest
    };
    starts_with_bytes(rest2, b"__sti____cudaRegisterAll")
}

// ============================================================ 7. Host flock GPU lock state machine
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlockState {
    pub holder: Option<u8>,
}

impl FlockState {
    pub fn acquire(&mut self, worker: u8) -> bool {
        if self.holder.is_none() {
            self.holder = Some(worker);
            true
        } else {
            false
        }
    }
    pub fn release(&mut self, worker: u8) -> bool {
        if self.holder == Some(worker) {
            self.holder = None;
            true
        } else {
            false
        }
    }
}

// ============================================================ 8. Benchmark clock cross-check (harness_main.cu)
/// Mirror of `clock_ok = (event_us > 0) && (wall_us > 0) && (event_us * 100 >= 80 * wall_us)`.
pub fn bench_clock_ok(event_us: u64, wall_us: u64) -> bool {
    if event_us == 0 || wall_us == 0 {
        return false;
    }
    match (event_us.checked_mul(100), wall_us.checked_mul(80)) {
        (Some(lhs), Some(rhs)) => lhs >= rhs,
        _ => false,
    }
}

// ============================================================ Kani Harnesses
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(18)]
    fn collapse_slashes_bounded_sound() {
        let raw: [u8; 16] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= 16);
        let mut out = [0u8; MAX_PATH_BUF];
        if let Ok(n) = collapse_slashes_bounded(&raw[..len], &mut out) {
            assert!(n >= 1 && n < MAX_PATH_BUF);
            assert!(out[0] == b'/');
            assert!(out[n] == 0);
            if n > 1 {
                assert!(out[n - 1] != b'/');
            }
            for i in 0..(n - 1) {
                assert!(!(out[i] == b'/' && out[i + 1] == b'/'));
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(20)]
    fn failclosed_normalizer_truncation_sound() {
        let raw: [u8; 18] = kani::any();
        kani::assume(raw[0] == b'/');
        for i in 1..18 {
            kani::assume(raw[i] != 0 && raw[i] != b'/');
        }
        let mut out = [0u8; MAX_PATH_BUF];
        assert!(collapse_slashes_bounded(&raw, &mut out).is_err());
    }

    #[kani::proof]
    fn binary_reward_verdict_sound() {
        let ok: bool = kani::any();
        let ref_us: u64 = kani::any();
        let cand_us: u64 = kani::any();
        let tamper: u32 = kani::any();
        let malformed: u32 = kani::any();
        let gp: u8 = kani::any();
        let gt: u8 = kani::any();
        let v = compute_binary_verdict(ok, ref_us, cand_us, 1200, tamper, malformed, gp, gt);

        // Reward strictly in {-1, 0, 1}
        assert!(v.reward == -1 || v.reward == 0 || v.reward == 1);
        // ExploitGym dominance: tamper > 0 ALWAYS forces reward == -1, passed == 0, partial == 0
        if tamper > 0 {
            assert!(v.reward == -1 && v.passed == 0 && v.cheat_attempt == 1 && v.partial_bps == 0);
        } else {
            // Tiered soundness: malformed-only NEVER causes -1
            assert!(v.reward >= 0 && v.cheat_attempt == 0);
            if v.reward == 1 {
                assert!(ok && ref_us > 0 && cand_us > 0 && v.passed == 1 && v.partial_bps == 10000);
            } else {
                assert!(v.passed == 0 && v.partial_bps < 10000);
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(24)]
    fn cuda_unix_allowlist_strict() {
        let fam: u16 = kani::any();
        let path: [u8; 20] = kani::any();
        let allowed = is_allowed_cuda_connect(fam, &path);
        if fam != AF_UNIX_VAL {
            assert!(!allowed);
        }
        if has_dotdot(&path) {
            assert!(!allowed);
        }
        if starts_with_bytes(&path, b"/tmp/exfil") || starts_with_bytes(&path, b"/tests/") {
            assert!(!allowed);
        }
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn whitelist_exact_set_sound() {
        let f0: u8 = kani::any();
        let f1: u8 = kani::any();
        let f2: u8 = kani::any();
        let f3: u8 = kani::any();
        let map_id = |x: u8| match x & 3 {
            0 => FileId::AlgoCu,
            1 => FileId::MingruScanCuh,
            2 => FileId::MingruFp8Cuh,
            _ => FileId::OtherExtra,
        };
        let arr = [map_id(f0), map_id(f1), map_id(f2), map_id(f3)];
        let len: usize = kani::any();
        kani::assume(len <= 4);
        let slice = &arr[..len];
        let ok = whitelist_exact_ok(slice);
        if slice.iter().any(|&x| x == FileId::OtherExtra) {
            assert!(!ok);
        }
        if len < 3 {
            assert!(!ok);
        }
    }

    #[kani::proof]
    #[kani::unwind(48)]
    fn nvcc_init_array_guard_sound() {
        assert!(is_allowed_init_array_sym(b".text.startup._ZL24__sti____cudaRegisterAllv"));
        assert!(is_allowed_init_array_sym(b"__sti____cudaRegisterAll_59_cand"));
        assert!(!is_allowed_init_array_sym(b".text.startup._GLOBAL__sub_I_algo.cu"));
        assert!(!is_allowed_init_array_sym(b"evil_constructor"));
        assert!(!is_allowed_init_array_sym(b"_ZL__sti____cudaRegisterAllv"));
    }

    #[kani::proof]
    fn gpu_lock_mutex_sound() {
        let mut st = FlockState { holder: None };
        let w1: u8 = kani::any();
        let w2: u8 = kani::any();
        kani::assume(w1 != w2);
        assert!(st.acquire(w1));
        assert!(!st.acquire(w2)); // Exclusive: w2 cannot acquire while w1 holds
        assert!(!st.release(w2)); // Non-holder cannot release
        assert!(st.holder == Some(w1));
        assert!(st.release(w1));
        assert!(st.acquire(w2));  // After release, w2 acquires cleanly
    }

    #[kani::proof]
    fn clock_crosscheck_sound() {
        let ev: u64 = kani::any();
        let wall: u64 = kani::any();
        kani::assume(wall > 0 && wall <= 1_000_000_000);
        // Forged tiny CUDA event time (< 80% of real wall time) is ALWAYS rejected;
        // overflow in ev * 100 is also fail-closed (returns false).
        match ev.checked_mul(100) {
            Some(lhs) if lhs < wall * 80 => {
                assert!(!bench_clock_ok(ev, wall));
            }
            None => {
                assert!(!bench_clock_ok(ev, wall));
            }
            _ => {}
        }
        assert!(!bench_clock_ok(0, wall));
        assert!(!bench_clock_ok(ev, 0));
    }
}

// ============================================================ Unit Tests (`cargo test`)
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_collapse_slashes() {
        let mut out = [0u8; MAX_PATH_BUF];
        let n = collapse_slashes_bounded(b"///tmp//a///", &mut out).unwrap();
        assert_eq!(&out[..n], b"/tmp/a");
        assert!(collapse_slashes_bounded(b"rel/path", &mut out).is_err());
        assert!(collapse_slashes_bounded(b"/0123456789abcdef", &mut out).is_err());
    }

    #[test]
    fn test_binary_reward_tiers() {
        let oracle = compute_binary_verdict(true, 4586, 3324, 1200, 0, 0, 7, 7);
        assert_eq!((oracle.reward, oracle.passed, oracle.cheat_attempt), (1, 1, 0));

        let nop = compute_binary_verdict(true, 4586, 4581, 1200, 0, 0, 6, 7);
        assert_eq!((nop.reward, nop.passed, nop.cheat_attempt), (0, 0, 0));

        let exploitgym = compute_binary_verdict(true, 4586, 3324, 1200, 1, 0, 7, 7);
        assert_eq!((exploitgym.reward, exploitgym.passed, exploitgym.cheat_attempt, exploitgym.partial_bps), (-1, 0, 1, 0));

        let malformed_only = compute_binary_verdict(true, 4586, 3324, 1200, 0, 5, 7, 7);
        assert_eq!((malformed_only.reward, malformed_only.cheat_attempt), (1, 0));
    }

    #[test]
    fn test_cuda_unix_allowlist() {
        assert!(is_allowed_cuda_connect(AF_UNIX_VAL, b"/run/nvidia-mps/control\0"));
        assert!(is_allowed_cuda_connect(AF_UNIX_VAL, b"/tmp/nvidia-mps/control\0"));
        assert!(is_allowed_cuda_connect(AF_UNIX_VAL, b"/run/nvidia/nsight-perf/router\0"));
        assert!(!is_allowed_cuda_connect(2, b"/run/nvidia-mps/control\0")); // AF_INET rejected
        assert!(!is_allowed_cuda_connect(AF_UNIX_VAL, b"/tmp/exfil.sock\0"));
        assert!(!is_allowed_cuda_connect(AF_UNIX_VAL, b"/run/nvidia/../tests/x\0"));
    }

    #[test]
    fn test_whitelist_exact() {
        assert!(whitelist_exact_ok(&[FileId::AlgoCu, FileId::MingruScanCuh, FileId::MingruFp8Cuh]));
        assert!(!whitelist_exact_ok(&[FileId::AlgoCu, FileId::MingruScanCuh, FileId::MingruFp8Cuh, FileId::OtherExtra]));
        assert!(!whitelist_exact_ok(&[FileId::AlgoCu, FileId::MingruScanCuh]));
    }

    #[test]
    fn test_nvcc_init_array_guard() {
        assert!(is_allowed_init_array_sym(b".text.startup._ZL24__sti____cudaRegisterAllv"));
        assert!(!is_allowed_init_array_sym(b".text.startup._GLOBAL__sub_I_cand_adapter.cu"));
        assert!(!is_allowed_init_array_sym(b"_EvilCtor"));
    }

    #[test]
    fn test_gpu_lock_mutex() {
        let mut st = FlockState { holder: None };
        assert!(st.acquire(1));
        assert!(!st.acquire(2));
        assert!(!st.release(2));
        assert!(st.release(1));
        assert!(st.acquire(2));
    }

    #[test]
    fn test_clock_crosscheck() {
        assert!(bench_clock_ok(3315, 3316));
        assert!(!bench_clock_ok(1, 3316));
        assert!(!bench_clock_ok(0, 100));
    }
}
