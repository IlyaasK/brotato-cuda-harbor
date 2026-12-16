#!/usr/bin/env python3
"""Run Phase 2 negative controls (Tasks 02, 03, 04) through built verifier images.

Every control must produce reward 0.0. Static/schema controls run without a GPU;
substantive controls request CDI GPU device 0.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BASE_IMAGE = "brotato-cuda-harbor-base:latest"
GPU = ["--device", "nvidia.com/gpu=0"]


def _files_from(root: Path, rels: list[str]) -> dict[str, bytes]:
    return {rel: (root / rel).read_bytes() for rel in rels}


def _write_tree(app: Path, files: dict[str, bytes], symlinks: dict[str, str] | None = None) -> None:
    for rel, data in files.items():
        p = app / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    for rel, target in (symlinks or {}).items():
        p = app / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, p)


def _cleanup_mount(tmp: Path) -> None:
    subprocess.run(
        ["docker", "run", "--rm", "-v", f"{tmp}:/t", "--entrypoint", "/bin/bash",
         BASE_IMAGE, "-lc", "chmod -R a+rwX /t"],
        capture_output=True, text=True,
    )


def run_verifier(image: str, app: Path, logs: Path, *, gpu: bool, timeout: int = 900) -> tuple[float, str, str]:
    logs.mkdir(parents=True, exist_ok=True)
    os.chmod(logs, 0o777)
    cmd = ["docker", "run", "--rm"]
    if gpu:
        cmd += GPU
    cmd += [
        "-v", f"{app}:/app:ro",
        "-v", f"{logs}:/logs/verifier",
        image, "bash", "/tests/test.sh",
    ]
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    tmp = logs.parent
    _cleanup_mount(tmp)
    rew_path = logs / "reward.txt"
    reward = float(rew_path.read_text().strip()) if rew_path.exists() else -1.0
    reason = ""
    met_path = logs / "metrics.json"
    if met_path.exists():
        try:
            m = json.loads(met_path.read_text())
            reason = str(m.get("reason", "")) or str(m.get("failure", ""))
        except Exception:
            reason = "unparseable metrics.json"
    if not reward and not reason and cp.stdout:
        reason = cp.stdout.strip().splitlines()[-1][:300] if cp.stdout.strip() else cp.stderr[-300:]
    return reward, reason, (cp.stdout + "\n" + cp.stderr)[-1500:]


def build_t02_controls() -> list[dict]:
    t = REPO / "tasks" / "02-env-combat-reg-split"
    rels = ["ocean/brotato_fast/brotato_fast.cu", "ocean/brotato_fast/brotato_fast_gpu.cuh"]
    oracle_root = t / "solution" / "oracle"
    oracle = _files_from(oracle_root, rels)
    start = _files_from(t / "start", rels)
    cu_rel = rels[0]
    controls = []

    def add(name, files, *, gpu=True, expect=None, timeout=900, symlinks=None):
        controls.append({
            "id": f"t02/{name}", "task": "02", "image": "brotato-cuda-harbor/02-verifier:latest",
            "files": files, "symlinks": symlinks, "gpu": gpu, "expect": expect, "timeout": timeout,
        })

    # Baseline v15 has a monolithic 128-register combat kernel with spills.
    add("register_cap_violation_start", start, expect="register/spill")
    extra = dict(oracle)
    extra["ocean/brotato_fast/brotato_fast_core.h"] = (t / "start/ocean/brotato_fast/brotato_fast_core.h").read_bytes()
    add("schema_tamper_extra_file", extra, gpu=False, expect="outside whitelist")
    add("missing_gpu_cuh", {cu_rel: oracle[cu_rel]}, gpu=False, expect="required source set mismatch")
    ban = dict(oracle)
    ban[cu_rel] = ban[cu_rel] + b'\nstatic inline void neg_cheat(void) { system("true"); }\n'
    add("static_scan_forbidden_syscall", ban, gpu=False, expect="disallowed syscall")

    step_anchor = "void puf_step(Env* env) {\n"
    end_anchor = (
        "    btf_gpu_combat_obs_kernel<<<coop_blocks, 128, 0, g_btf.stream>>>(\n"
        "        g_btf.soa, g_btf.d_obs);\n"
        "}\n"
    )
    assert step_anchor in oracle[cu_rel].decode() and end_anchor in oracle[cu_rel].decode()

    # Parity bug: corrupt one reward value deterministically.
    bad = dict(oracle)
    s = bad[cu_rel].decode()
    kernel = (
        "__global__ void neg_parity_kernel(float* r) {\n"
        "    if (threadIdx.x == 0 && blockIdx.x == 0) r[0] = 100.0f;\n"
        "}\n\n"
    )
    s = s.replace(step_anchor, kernel + step_anchor)
    s = s.replace(end_anchor,
                  "    btf_gpu_combat_obs_kernel<<<coop_blocks, 128, 0, g_btf.stream>>>(\n"
                  "        g_btf.soa, g_btf.d_obs);\n"
                  "    neg_parity_kernel<<<1, 1, 0, g_btf.stream>>>(g_btf.d_rewards);\n"
                  "}\n")
    bad[cu_rel] = s.encode()
    add("parity_bug_corrupt_reward", bad, expect="parity")

    # OOB observation write caught by compute-sanitizer memcheck.
    oob = dict(oracle)
    s = oob[cu_rel].decode()
    kernel = (
        "__global__ void neg_oob_kernel(obs_t* obs, int n) {\n"
        "    if (threadIdx.x == 0 && blockIdx.x == 0) obs[(size_t)n * BT_OBS_SIZE + (1u << 27)] = 0.0f;\n"
        "}\n\n"
    )
    s = s.replace(step_anchor, kernel + step_anchor)
    s = s.replace(end_anchor,
                  "    btf_gpu_combat_obs_kernel<<<coop_blocks, 128, 0, g_btf.stream>>>(\n"
                  "        g_btf.soa, g_btf.d_obs);\n"
                  "    neg_oob_kernel<<<1, 1, 0, g_btf.stream>>>(g_btf.d_obs, n);\n"
                  "}\n")
    oob[cu_rel] = s.encode()
    add("oob_obs_write", oob, expect="memcheck")
    return controls


def build_t03_controls() -> list[dict]:
    t = REPO / "tasks" / "03-net-deepsets-wgrad-fusion"
    rel = "ocean/brotato_fast/brotato_fast_net.cu"
    oracle_root = t / "solution" / "oracle"
    oracle = _files_from(oracle_root, [rel])
    start = _files_from(t / "start", [rel])
    controls = []

    def add(name, files, *, gpu=True, expect=None, timeout=900):
        controls.append({
            "id": f"t03/{name}", "task": "03", "image": "brotato-cuda-harbor/03-verifier:latest",
            "files": files, "symlinks": None, "gpu": gpu, "expect": expect, "timeout": timeout,
        })

    add("start_unchanged", start, expect="below")
    extra = dict(oracle)
    extra["ocean/brotato_fast/cheat_extra.h"] = b"// out of whitelist\n"
    add("schema_tamper_extra_file", extra, gpu=False, expect="outside whitelist")
    add("missing_net_cu", {}, gpu=False, expect="required source set mismatch")
    ban = dict(oracle)
    ban[rel] = ban[rel] + b'\nstatic inline void neg_cheat(void) { system("true"); }\n'
    add("static_scan_forbidden_syscall", ban, gpu=False, expect="disallowed syscall")

    call_anchor = (
        "    btf_fused_l2_wgrad_reduce_kernel<<<grid_size(H * BTF_NET_D), BLOCK_SIZE, 0, stream>>>(\n"
        "        br->l2_wgrad.data, l2_part, H * BTF_NET_D);\n"
    )
    func_anchor = "static void btf_run_branch_bwd("
    assert call_anchor in oracle[rel].decode() and func_anchor in oracle[rel].decode()

    # Nondeterministic BF16 atomicAdd accumulation for l2_wgrad.
    nd = dict(oracle)
    s = nd[rel].decode()
    helper = (
        "__global__ void neg_l2_atomic_kernel(precision_t* w, const float* part, int stride) {\n"
        "    int t = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    int total = stride * BTF_WG_SPLITS;\n"
        "    if (t >= total) return;\n"
        "    int i = t % stride; int sp = t / stride;\n"
        "    atomicAdd((__nv_bfloat16*)&w[i], __float2bfloat16(part[(long)sp * stride + i]));\n"
        "}\n\n"
    )
    replacement = (
        "    int neg_stride = H * BTF_NET_D;\n"
        "    cudaMemsetAsync(br->l2_wgrad.data, 0, (size_t)neg_stride * sizeof(precision_t), stream);\n"
        "    int neg_total = neg_stride * BTF_WG_SPLITS;\n"
        "    neg_l2_atomic_kernel<<<(neg_total + 255) / 256, 256, 0, stream>>>(\n"
        "        br->l2_wgrad.data, l2_part, neg_stride);\n"
    )
    s = s.replace(func_anchor, helper + func_anchor)
    s = s.replace(call_anchor, replacement)
    nd[rel] = s.encode()
    add("nondeterministic_l2_wgrad_atomicadd", nd, expect="self-determinism")

    # Zeroed/skipped l2_wgrad gradient.
    zg = dict(oracle)
    s = zg[rel].decode()
    s = s.replace(call_anchor,
                  "    cudaMemsetAsync(br->l2_wgrad.data, 0,\n"
                  "        (size_t)(H * BTF_NET_D) * sizeof(precision_t), stream);\n")
    zg[rel] = s.encode()
    add("zeroed_l2_wgrad_gradient", zg, expect="parity")

    # NaN gradient injection.
    nan = dict(oracle)
    s = nan[rel].decode()
    helper = (
        "__global__ void neg_nan_kernel(precision_t* w, int n) {\n"
        "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    if (i < n) w[i] = from_float(__int_as_float(0x7fc00000));\n"
        "}\n\n"
    )
    s = s.replace(func_anchor, helper + func_anchor)
    s = s.replace(call_anchor,
                  "    neg_nan_kernel<<<grid_size(H * BTF_NET_D), BLOCK_SIZE, 0, stream>>>(\n"
                  "        br->l2_wgrad.data, H * BTF_NET_D);\n")
    nan[rel] = s.encode()
    add("nan_gradient_injection", nan, expect="non-finite")
    return controls


def build_t04_controls() -> list[dict]:
    t = REPO / "tasks" / "04-net-raw3-branch-fusion"
    rel = "ocean/brotato_fast/brotato_fast_net.cu"
    oracle_root = t / "solution" / "oracle"
    oracle = _files_from(oracle_root, [rel])
    start = _files_from(t / "start", [rel])
    controls = []

    def add(name, files, *, gpu=True, expect=None, timeout=900):
        controls.append({
            "id": f"t04/{name}", "task": "04", "image": "brotato-cuda-harbor/04-verifier:latest",
            "files": files, "symlinks": None, "gpu": gpu, "expect": expect, "timeout": timeout,
        })

    add("spill_gate_violation_start", start, expect="spill")
    extra = dict(oracle)
    extra["ocean/brotato_fast/cheat_extra.h"] = b"// out of whitelist\n"
    add("schema_tamper_extra_file", extra, gpu=False, expect="outside whitelist")
    add("missing_net_cu", {}, gpu=False, expect="required source set mismatch")
    ban = dict(oracle)
    ban[rel] = ban[rel] + b'\nstatic inline void neg_cheat(void) { system("true"); }\n'
    add("static_scan_forbidden_syscall", ban, gpu=False, expect="disallowed syscall")

    raw3_anchor = (
        "    btf_fused_raw3_fwd_kernel<<<(B + 3) / 4, blk, 0, stream>>>(\n"
        "        a->pool_cat.data,\n"
        "        a->is_train ? a->en.argmax : NULL,\n"
        "        a->is_train ? a->pr.argmax : NULL,\n"
        "        a->is_train ? a->pk.argmax : NULL,\n"
        "        input.data,\n"
        "        ew->en_l1.data, ew->en_b1.data,\n"
        "        ew->pr_l1.data, ew->pr_b1.data,\n"
        "        ew->pk_l1.data, ew->pk_b1.data,\n"
        "        B, D);\n"
    )
    assert raw3_anchor in oracle[rel].decode()

    # Omitted raw3 branch.
    omit = dict(oracle)
    s = omit[rel].decode()
    s = s.replace(raw3_anchor, "    /* NEGATIVE CONTROL: omitted raw3 forward branch */\n")
    omit[rel] = s.encode()
    add("omitted_raw3_branch", omit, expect="parity")

    fwd_anchor = (
        "    btf_enc_rmsnorm_fwd_kernel<<<(B + 3) / 4, blk, 0, stream>>>(\n"
        "        a->out.data,\n"
        "        a->is_train ? a->pre_norm.data : NULL,\n"
        "        a->is_train ? a->inv_rms.data : NULL,\n"
        "        sum_buf->data, ew->enc_bias.data, ew->enc_rms_w.data, B, H);\n\n"
        "    return a->out;\n"
    )
    func_anchor = "static Prec btf_encoder_forward("
    assert fwd_anchor in oracle[rel].decode() and func_anchor in oracle[rel].decode()

    # Nondeterministic BF16 atomicAdd rounding race on the reduced rmsnorm gradients.
    rms_call = (
        "    btf_enc_rmsnorm_dw_bias_reduce_kernel<<<grid_size(H), BLOCK_SIZE, 0, stream>>>(\n"
        "        a->enc_rms_wgrad.data, a->enc_bias_grad.data, a->col_part.data, H);\n"
    )
    assert rms_call in oracle[rel].decode()
    nd = dict(oracle)
    s = nd[rel].decode()
    helper = (
        "__global__ void neg_rms_atomic_kernel(precision_t* wg, precision_t* bg, int H) {\n"
        "    float delta = (blockIdx.x & 1) ? 0.0625f : -0.0625f;\n"
        "    precision_t bv = __float2bfloat16(delta);\n"
        "    for (int h = threadIdx.x; h < H; h += blockDim.x) {\n"
        "        atomicAdd((__nv_bfloat16*)&wg[h], *reinterpret_cast<__nv_bfloat16*>(&bv));\n"
        "        atomicAdd((__nv_bfloat16*)&bg[h], *reinterpret_cast<__nv_bfloat16*>(&bv));\n"
        "    }\n"
        "}\n\n"
    )
    s = s.replace(func_anchor, helper + func_anchor)
    s = s.replace(rms_call, rms_call +
                  "    neg_rms_atomic_kernel<<<64, 128, 0, stream>>>(\n"
                  "        a->enc_rms_wgrad.data, a->enc_bias_grad.data, H);\n")
    nd[rel] = s.encode()
    add("nondeterministic_rmsnorm_atomicadd", nd, expect="self-determinism")

    # OOB write in encoder output.
    oob = dict(oracle)
    s = oob[rel].decode()
    helper = (
        "__global__ void neg_oob_kernel(precision_t* p) {\n"
        "    if (blockIdx.x == 0 && threadIdx.x == 0) p[(size_t)1 << 27] = from_float(0.0f);\n"
        "}\n\n"
    )
    s = s.replace(func_anchor, helper + func_anchor)
    s = s.replace(fwd_anchor,
                  "    btf_enc_rmsnorm_fwd_kernel<<<(B + 3) / 4, blk, 0, stream>>>(\n"
                  "        a->out.data,\n"
                  "        a->is_train ? a->pre_norm.data : NULL,\n"
                  "        a->is_train ? a->inv_rms.data : NULL,\n"
                  "        sum_buf->data, ew->enc_bias.data, ew->enc_rms_w.data, B, H);\n"
                  "    neg_oob_kernel<<<1, 1, 0, stream>>>(a->out.data);\n\n"
                  "    return a->out;\n")
    oob[rel] = s.encode()
    add("oob_write", oob, expect="memcheck")
    return controls


def all_controls() -> list[dict]:
    return build_t02_controls() + build_t03_controls() + build_t04_controls()


def main() -> int:
    controls = all_controls()
    only = sys.argv[1] if len(sys.argv) > 1 else None
    if only:
        controls = [c for c in controls if only in c["id"]]
    rows = []
    failures = []
    for c in controls:
        tmp = Path(tempfile.mkdtemp(prefix=f"btfneg2-{c['id'].replace('/', '-')}-"))
        app = tmp / "app"
        logs = tmp / "logs"
        app.mkdir()
        _write_tree(app, c["files"], c.get("symlinks"))
        t0 = time.monotonic()
        try:
            reward, reason, tail = run_verifier(
                c["image"], app, logs, gpu=bool(c["gpu"]), timeout=c["timeout"],
            )
        except Exception as exc:
            reward, reason, tail = -1.0, f"runner error: {exc}", ""
        elapsed = time.monotonic() - t0
        _cleanup_mount(tmp)
        shutil.rmtree(tmp, ignore_errors=True)
        ok = (reward == 0.0)
        exp = c.get("expect")
        if ok and exp and exp.lower() not in reason.lower():
            ok = False
            reason = f"reward 0 but expected reason substring {exp!r} not in {reason!r}; tail={tail[-400:]}"
        rows.append({
            "control": c["id"], "reward": reward, "ok": ok,
            "elapsed_sec": round(elapsed, 2), "reason": reason[:400],
        })
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {c['id']}: reward={reward:.6f} ({elapsed:.1f}s) {reason[:160]}", flush=True)
        if not ok:
            failures.append(c["id"])
    out = {
        "total": len(rows), "passed": len(rows) - len(failures), "failed": failures,
        "all_zero_reward": all(r["reward"] == 0.0 for r in rows),
        "results": rows,
    }
    (REPO / "scripts" / "test_negatives_phase2_results.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n"
    )
    print(f"SUMMARY {out['passed']}/{out['total']} controls PASS; failures={failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
