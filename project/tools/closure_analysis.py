#!/usr/bin/env python3
"""R6: dependency closure + trimming analysis for the Inkling-only engine.

Two layers:
  A. Header/include closure from Inkling roots, with engine.cpp virtually stripped
     of the four deleted families' includes.
  B. Kept-source scan: every source file that remains after deleting
     qwen4_exp/deepseek_v41/gemma4/flint and their runtime cores is scanned for
     includes, so ops directories reachable only through kept code are found.

Read-only: reads source text, writes only analysis JSON under this dir.

Usage:
  python E:/推理引擎/docs/inkling-engine/tools/closure_analysis.py
"""
import json
import os
import re
import sys
from collections import defaultdict, deque

ROOT = r"E:/infer-build/handoff/inkling-engine-handoff-20261124/sources/ninfer-all-603a99ca"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DELETE_FAMILIES = ["qwen4_exp", "deepseek_v41", "gemma4", "flint"]
STRIP_INCLUDES = {
    "runtime/engine/qwen4_exp_core.h",
    "runtime/engine/deepseek_v41_core.h",
    "runtime/engine/gemma4_core.h",
    "runtime/engine/flint_core.h",
}
EXTS = (".h", ".hpp", ".cuh", ".cpp", ".cu", ".cc")

INC_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"')
IF_RE = re.compile(r'^\s*#\s*(if|ifdef|ifndef)\b')
ENDIF_RE = re.compile(r'^\s*#\s*endif\b')


def norm(p):
    return os.path.normpath(p).replace("\\", "/")


def rel_of(abs_path):
    return norm(os.path.relpath(abs_path, ROOT))


def read_text(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def virtual_text(rel, text):
    """engine.cpp after deleting the four family branches' includes."""
    if rel != "src/runtime/engine/engine.cpp":
        return text
    out = []
    for line in text.splitlines():
        m = INC_RE.match(line)
        if m and (m.group(1) in STRIP_INCLUDES or
                  any(m.group(1).startswith("models/%s/" % f) for f in DELETE_FAMILIES)):
            out.append("// [R6 virtual delete] " + line.strip())
        else:
            out.append(line)
    return "\n".join(out)


def build_index():
    idx = {}
    for base in ("src", "include", "third_party", "apps", "tools"):
        for dirpath, _, files in os.walk(os.path.join(ROOT, base)):
            for name in files:
                if name.endswith(EXTS):
                    abs_path = os.path.join(dirpath, name)
                    idx[rel_of(abs_path)] = abs_path
    return idx


def resolve(cur_rel, inc, idx):
    cand = norm(os.path.join(os.path.dirname(cur_rel), inc))
    if cand in idx:
        return cand
    for base in ("src", "include", "third_party", "."):
        cand = norm(os.path.join(base, inc))
        if cand in idx:
            return cand
    return None


def roots():
    r = []
    for dirpath, _, files in os.walk(os.path.join(ROOT, "src/models/inkling2")):
        for name in files:
            if name.endswith(EXTS):
                r.append(rel_of(os.path.join(dirpath, name)))
    for rel in ("src/runtime/engine/inkling2_core.cpp",
                "src/runtime/engine/inkling2_core.h",
                "src/runtime/engine/model_instance.cpp",
                "src/runtime/engine/model_instance.h",
                "src/runtime/engine/engine.cpp",
                "src/models/qwen3_5/model.h",
                "src/models/qwen3_5/load.h",
                "src/models/qwen3_5/frontend/frontend.h",
                "src/models/qwen3_5/program/runtime_types.h",
                "src/models/qwen3_5/execution/parameters.h",
                "src/models/qwen3_5/execution/expert_runtime.h",
                "src/models/qwen3_5/expert_admission.h",
                "src/models/qwen3_5/measurement.h"):
        if os.path.isfile(os.path.join(ROOT, rel)):
            r.append(rel)
    return sorted(set(r))


def area(rel):
    parts = rel.split("/")
    if len(parts) >= 3 and parts[0] == "src" and parts[1] == "ops":
        return "ops/" + parts[2]
    if rel.startswith("src/core/"):
        return "core"
    if rel.startswith("src/models/"):
        rest = rel[len("src/models/"):]
        return "models/" + (rest.split("/")[0] if "/" in rest else "(root)")
    if rel.startswith("src/runtime/"):
        return "runtime"
    if rel.startswith("src/artifact/"):
        return "artifact"
    if rel.startswith("src/text/"):
        return "text"
    if rel.startswith("src/calibration/"):
        return "calibration"
    if rel.startswith("src/media/"):
        return "media"
    if rel.startswith("src/serve/"):
        return "serve"
    if rel.startswith("src/product/"):
        return "product"
    if rel.startswith("include/"):
        return "include"
    if rel.startswith("third_party/"):
        return "third_party"
    return "other"


def is_deleted(rel):
    return any(rel.startswith("src/models/%s/" % f) for f in DELETE_FAMILIES) or any(
        rel == "src/runtime/engine/%s_core.cpp" % f or
        rel == "src/runtime/engine/%s_core.h" % f for f in DELETE_FAMILIES)


def chain(rel, parent):
    out = []
    cur = rel
    while cur is not None:
        out.append(cur)
        cur = parent.get(cur)
    return list(reversed(out))


def scan_includes(abs_path, rel):
    text = virtual_text(rel, read_text(abs_path))
    depth = 0
    incs = []
    for line in text.splitlines():
        if IF_RE.match(line):
            depth += 1
            continue
        if ENDIF_RE.match(line):
            depth = max(0, depth - 1)
            continue
        m = INC_RE.match(line)
        if m:
            incs.append((m.group(1), depth > 0))
    return incs


def main():
    idx = build_index()
    root_list = roots()
    parent = {}
    queue = deque()
    for r in root_list:
        if r in idx and r not in parent:
            parent[r] = None
            queue.append(r)
    edge = defaultdict(list)
    unresolved = defaultdict(list)
    conditional = []

    while queue:
        rel = queue.popleft()
        for inc, cond in scan_includes(idx[rel], rel):
            if cond:
                conditional.append((rel, inc))
            dst = resolve(rel, inc, idx)
            if dst is None:
                unresolved[rel].append(inc)
                continue
            edge[rel].append(dst)
            if dst not in parent:
                parent[dst] = rel
                queue.append(dst)

    closure = sorted(parent)
    by_area = defaultdict(list)
    for rel in closure:
        by_area[area(rel)].append(rel)

    # ---------- B. kept-source scan (two deletion scenarios) ----------
    deleted = [r for r in idx if is_deleted(r)]
    kept_A = [r for r in idx if not is_deleted(r)]                      # four families removed
    qwen_in_closure = {r for r in closure if r.startswith("src/models/qwen3_5/")}
    kept_B = [r for r in kept_A                                       # + qwen3_5 trimmed to shared files
              if not (r.startswith("src/models/qwen3_5/") and r not in qwen_in_closure)]

    ops_dirs = sorted(d for d in os.listdir(os.path.join(ROOT, "src/ops"))
                      if os.path.isdir(os.path.join(ROOT, "src/ops", d)))
    ops_edges = defaultdict(set)
    for rel in kept_A:
        a = area(rel)
        if not a.startswith("ops/"):
            continue
        for inc, _ in scan_includes(idx[rel], rel):
            dst = resolve(rel, inc, idx)
            if dst and area(dst).startswith("ops/") and area(dst) != a:
                ops_edges[a].add(area(dst))

    def scan_kept(kept_list):
        direct = defaultdict(list)
        for rel in kept_list:
            for inc, _ in scan_includes(idx[rel], rel):
                dst = resolve(rel, inc, idx)
                if dst:
                    direct[dst].append(rel)
        return direct

    STRONG = ("models/inkling2", "models/qwen3_5", "runtime", "serve", "text", "artifact",
              "media", "calibration", "include", "product", "core")

    # Public headers are implemented by specific ops directories; includes carry no path
    # to src/ops, so map by API name (curated from the repository layout).
    PUBLIC_TO_DIR = {
        "attn_input_proj": "attn_input_proj", "candidate_selector": "candidate_selector",
        "context_kv_materialize": "context_kv_materialize", "dspine": "dspine",
        "dynamic_grouped_conv": "dynamic_grouped_conv",
        "gdn_gating_proj": "gdn_gating_proj", "gdn_input_proj": "gdn_input_proj",
        "gated_delta_net": "linear_attention",
        "linear": "linear", "linear_add": "linear_add", "linear_pair": "linear_pair",
        "linear_swiglu": "linear_swiglu", "linear_topk": "linear_topk",
        "linear_policy": "linear", "hyper_connection": "hyper_connection",
        "kv_stream": "kv_stream", "moe_route": "moe_route", "qsa_indexer": "qsa_indexer",
        "rmsnorm_rope": "rmsnorm_rope", "gated_rmsnorm": "rmsnorm_rope",
        "sparse_attention": "sparse_attention", "sparse_moe": "sparse_moe",
        "moe_expert_cpu": "moe_experts", "moe_expert_prefetch": "moe_experts",
        "moe_experts": "moe_experts", "ple_inject": "ple_inject",
        "ngram_rows": "ple_inject", "ple": "ple_inject",
        "softmax_attention": "softmax_attention",
        "softmax_attention_envelope": "softmax_attention",
        "sliding_window_attention": "softmax_attention",
        "attention_geometry": "softmax_attention",
        "kv_cache_append": "kv_cache",
        "add_bias": "launcher", "argmax": "launcher", "cast": "launcher",
        "causal_conv1d_silu": "launcher", "embedding": "launcher", "gelu": "launcher",
        "hadamard_transform": "launcher", "l2norm": "launcher", "layer_norm": "launcher",
        "logprob_topk": "launcher", "mtp_pack": "launcher", "mtp_round": "launcher",
        "paged_kv_window": "launcher", "position": "launcher",
        "prepare_masked_block": "launcher", "prepare_ragged_prefix": "launcher",
        "readout_logprobs": "launcher", "residual_add": "launcher", "rmsnorm": "launcher",
        "rmsnorm_pack_tail": "launcher", "rope": "launcher", "sampling": "launcher",
        "scalar": "launcher", "scatter": "launcher", "sigmoid_mul": "launcher",
        "silu_mul": "launcher", "speculative_round": "launcher", "steer_residual": "launcher",
        "target_logprobs": "launcher", "vision_pos_embed": "launcher", "gdn_gating": "launcher",
        "weight_input": None,  # ops/weight_input.cpp sits at the ops root, not a directory
        "gdn_replay": None,    # core/gdn_replay_records.*, not an ops directory
    }
    public_unmapped = set()

    public_prov = defaultdict(set)

    def public_seed(kept_list):
        out = set()
        for rel in kept_list:
            if not rel.startswith("src/") or rel.startswith("src/ops/"):
                continue
            for inc, _ in scan_includes(idx[rel], rel):
                if not inc.startswith("ninfer/ops/"):
                    continue
                stem = inc[len("ninfer/ops/"):]
                stem = stem[:-2] if stem.endswith(".h") else stem
                if stem in PUBLIC_TO_DIR:
                    d = PUBLIC_TO_DIR[stem]
                    if d:
                        out.add("ops/" + d)
                        public_prov["ops/" + d].add(rel)
                else:
                    public_unmapped.add(stem)
        return out, {k: sorted(v) for k, v in public_prov.items()}

    def needed_ops_for(direct, extra_seed):
        incl = defaultdict(lambda: defaultdict(list))
        for dst, users in direct.items():
            if area(dst).startswith("ops/"):
                d = area(dst)
                for u in users:
                    if area(u) != d:
                        incl[d][area(u)].append(u)
        ink = {area(r) for r in closure if area(r).startswith("ops/")}
        seed = set(ink) | set(extra_seed)
        for d, areas in incl.items():
            if any(k in STRONG for k in areas):
                seed.add(d)
        seen = set(seed)
        dq = deque(seed)
        while dq:
            d = dq.popleft()
            for nxt in ops_edges.get(d, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    dq.append(nxt)
        return seen, incl

    direct_A = scan_kept(kept_A)
    direct_B = scan_kept(kept_B)
    needed_A, incl_A = needed_ops_for(direct_A, public_seed(kept_A)[0])
    needed_B, incl_B = needed_ops_for(direct_B, public_seed(kept_B)[0])

    core_files_early = sorted(r for r in idx if r.startswith("src/core/"))
    core_headers_early = [r for r in core_files_early if r.endswith((".h", ".cuh"))]

    def core_needed(direct):
        out = {}
        for h in core_headers_early:
            if h in parent:
                out[h] = "inkling-closure"
            elif direct.get(h):
                out[h] = "kept-engine"
        return out

    def iterate_removal(kept_list, label):
        """Greatest set of ops dirs removable together: drop a dir, rescan, repeat."""
        kept = list(kept_list)
        rounds = []
        while True:
            direct = scan_kept(kept)
            needed, _ = needed_ops_for(direct, public_seed(kept)[0])
            removable = {d for d in ops_dirs if "ops/" + d not in needed}
            gone = {d for d in removable if any(area(f) == "ops/" + d for f in kept)}
            if not gone:
                break
            rounds.append(sorted(gone))
            kept = [f for f in kept if area(f) not in {"ops/" + d for d in gone}]
        direct = scan_kept(kept)
        needed, _ = needed_ops_for(direct, public_seed(kept)[0])
        return sorted(d for d in ops_dirs if "ops/" + d not in needed), rounds, kept, direct

    removable_A, rounds_A, kept_final_A, direct_final_A = iterate_removal(kept_A, "A")
    removable_B, rounds_B, kept_final_B, direct_final_B = iterate_removal(kept_B, "B")
    core_final_A = core_needed(direct_final_A)
    core_final_B = core_needed(direct_final_B)

    ops_status = {}
    for d in ops_dirs:
        files = [r for r in closure if area(r) == "ops/" + d]
        rec = {
            "in_inkling_closure": bool(files),
            "closure_chain": chain(files[0], parent) if files else None,
            "kept_includers_A": {k: sorted(set(v))[:8]
                                 for k, v in incl_A.get("ops/" + d, {}).items()},
            "kept_includers_B": {k: sorted(set(v))[:8]
                                 for k, v in incl_B.get("ops/" + d, {}).items()},
            "needed_after_four_models_removed": "ops/" + d in needed_A,
            "needed_if_qwen35_also_trimmed": "ops/" + d in needed_B,
            "ops_deps": sorted(ops_edges.get("ops/" + d, ())),
        }
        del_users = []
        for rel in deleted:
            if area(rel) == "ops/" + d:
                continue
            for inc, _ in scan_includes(idx[rel], rel):
                dst = resolve(rel, inc, idx)
                if dst and area(dst) == "ops/" + d:
                    del_users.append(rel)
        rec["deleted_model_includers"] = sorted(set(del_users))[:8]
        if rec["needed_after_four_models_removed"]:
            rec["verdict"] = "keep"
        elif rec["kept_includers_A"]:
            rec["verdict"] = "uncertain"          # only wrapper/ops include it
        else:
            rec["verdict"] = "candidate-delete"   # no kept include at all
        ops_status[d] = rec

    # core files, both scenarios
    core_files = sorted(r for r in idx if r.startswith("src/core/"))
    core_headers = [r for r in core_files if r.endswith((".h", ".cuh"))]
    core_impl = [r for r in core_files if r.endswith((".cpp", ".cu", ".cc"))]

    def core_needed(direct):
        out = {}
        for h in core_headers:
            if h in parent:
                out[h] = "inkling-closure"
            elif direct.get(h):
                out[h] = "kept-engine"
        return out

    hn_A = core_needed(direct_A)
    hn_B = core_needed(direct_B)
    core_status = {}
    for h in core_headers:
        users = defaultdict(list)
        for u in direct_A.get(h, []):
            users[area(u)].append(u)
        core_status[h] = {
            "needed_A": hn_A.get(h),
            "needed_B": hn_B.get(h),
            "kept_includers_A": {k: sorted(set(v))[:6] for k, v in users.items()},
        }
    for c in core_impl:
        base = os.path.splitext(os.path.basename(c))[0]
        match = [h for h in core_headers if os.path.splitext(os.path.basename(h))[0] == base]
        core_status[c] = {
            "impl_of": match,
            "needed_A": next((hn_A[h] for h in match if h in hn_A), None),
            "needed_B": next((hn_B[h] for h in match if h in hn_B), None),
        }

    # ---------- CMake / registry / tests facts ----------
    def grep_lines(path, pat):
        if not os.path.isfile(path):
            return []
        return [(i + 1, line.strip())
                for i, line in enumerate(read_text(path).splitlines()) if re.search(pat, line)]

    models_cmake = grep_lines(os.path.join(ROOT, "src/models/CMakeLists.txt"),
                              r"include\(.*sources\.cmake")
    ops_cmake = grep_lines(os.path.join(ROOT, "src/ops/CMakeLists.txt"),
                           r"include\(.*sources\.cmake")
    core_cmake_sources = grep_lines(os.path.join(ROOT, "src/core/CMakeLists.txt"),
                                    r"\.(cu|cpp)$")

    # CMake manifests + bench/test consumers per ops dir
    ops_cmake_dirs = set()
    for _, line in ops_cmake:
        m = re.search(r'([a-z0-9_]+)/sources\.cmake', line)
        if m:
            ops_cmake_dirs.add(m.group(1))
    basic_text = read_text(os.path.join(ROOT, "src/ops/basic_sources.cmake"))
    basic_dirs = sorted(set(re.findall(r'CMAKE_CURRENT_LIST_DIR\}/([a-z0-9_]+)/', basic_text)))
    bench_text = {rel_of(os.path.join(dp, n)): read_text(os.path.join(dp, n))
                  for dp, _, fs in os.walk(os.path.join(ROOT, "bench")) for n in fs
                  if n.endswith(EXTS)}
    for d, rec in ops_status.items():
        rec["cmake"] = ("sources.cmake" if d in ops_cmake_dirs else
                        "basic_sources" if d in basic_dirs else "none")


    engine_refs = []
    for i, line in enumerate(read_text(os.path.join(ROOT, "src/runtime/engine/engine.cpp")).splitlines()):
        if any(f in line for f in DELETE_FAMILIES):
            engine_refs.append((i + 1, line.strip()))

    tests = []
    for dirpath, _, files in os.walk(os.path.join(ROOT, "tests")):
        for name in files:
            if name.endswith(EXTS):
                p = os.path.join(dirpath, name)
                txt = read_text(p)
                tests.append((rel_of(p), txt))

    def test_hits(name):
        return sorted({r for r, t in tests if name in t})
    for d, rec in ops_status.items():
        rec["bench_refs"] = sorted({r for r, t in bench_text.items()
                                    if ("ops/%s/" % d) in t or ("ops/%s.h" % d) in t})
        rec["test_refs"] = test_hits("ops/" + d) + test_hits("ops/%s/".format(d))
        rec["test_refs"] = sorted(set(rec["test_refs"]))

    family_test_refs = {f: test_hits(f) for f in DELETE_FAMILIES}
    test_refs = {d: s.get("test_refs", []) for d, s in ops_status.items() if s["verdict"] != "keep"}

    families = sorted({area(r).replace("models/", "", 1) for r in closure
                       if r.startswith("src/models/")})
    models_in_closure = {
        f: sorted(r for r in closure if area(r) == "models/" + f) for f in families
    }

    result = {
        "root_set": root_list,
        "deleted_families": DELETE_FAMILIES,
        "closure_size": len(closure),
        "closure": closure,
        "by_area": {k: sorted(v) for k, v in by_area.items()},
        "ops": ops_status,
        "core": core_status,
        "models_in_closure": models_in_closure,
        "unresolved_includes": {k: sorted(set(v)) for k, v in unresolved.items()},
        "conditional_includes": sorted(set(conditional)),
        "cmake": {
            "models_includes": models_cmake,
            "ops_sources_includes": ops_cmake,
            "basic_sources_ops_dirs": basic_dirs,
            "core_source_count": len(core_cmake_sources),
        },
        "engine_deleted_family_refs": engine_refs,
        "public_unmapped": sorted(public_unmapped),
        "iterative": {
            "four_models_removed": {"removable": removable_A, "rounds": rounds_A},
            "qwen35_also_trimmed": {"removable": removable_B, "rounds": rounds_B},
        },
        "core_candidates": {
            "four_models_removed": sorted(r for r in core_status if not core_final_A.get(r, core_status.get(r, {}).get("needed_A"))),
            "qwen35_also_trimmed": sorted(r for r in core_status if not core_final_B.get(r, core_status.get(r, {}).get("needed_B"))),
        },
        "public_provenance": {k: sorted(v) for k, v in public_prov.items()},
        "tests": {"candidate_ops": test_refs, "families": family_test_refs},
    }
    with open(os.path.join(OUT_DIR, "closure.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)

    print("roots", len(root_list), "closure_files", len(closure), "kept_files", len(kept_A))
    print("\n== closure by area ==")
    for k in sorted(by_area):
        print("%-24s %d" % (k, len(by_area[k])))
    print("\n== ops dirs ==")
    for d in ops_dirs:
        s = ops_status[d]
        tag = "KEEP" if s["verdict"] == "keep" else s["verdict"]
        extra = ""
        if s["in_inkling_closure"]:
            extra = " ink-closure; chain: " + " -> ".join(s["closure_chain"][-4:])
        elif s["kept_includers_A"]:
            who = ", ".join("%s(%d)" % (k, len(v)) for k, v in s["kept_includers_A"].items())
            extra = " kept-includers: " + who
        if s["needed_if_qwen35_also_trimmed"]:
            extra += " [survives qwen3_5 trim]"
        print("%-24s %-16s%s" % (d, tag, extra))
        if s["verdict"] != "keep" and s["deleted_model_includers"]:
            print("%-24s   deleted-model users: %s" % ("", ", ".join(s["deleted_model_includers"][:4])))
    print("\n== core headers/im pl (needed only) ==")
    for r, s in core_status.items():
        if s.get("needed_A"):
            print("%-46s %s%s" % (r, s["needed_A"],
                                  "" if s.get("needed_B") else " [drops if qwen3_5 trimmed]"))
    print("\n== core files without header in inkling closure or kept-engine use (count) ==")
    un = [r for r, s in core_status.items() if not s.get("needed_A")]
    print(len(un))
    print("\n== models in closure ==")
    for fam, files in sorted(result["models_in_closure"].items()):
        print("%-20s %d" % (fam, len(files)))
    print("\n== CMake: models includes ==")
    for n, line in models_cmake:
        print(n, line)
    print("\n== engine.cpp lines naming deleted families ==")
    for n, line in engine_refs:
        print(n, line)
    print("\n== tests referencing deleted families ==")
    for f, hits in family_test_refs.items():
        print(f, len(hits), hits[:3])
    print("\n== tests referencing candidate ops dirs ==")
    for d, hits in test_refs.items():
        if hits:
            print(d, len(hits), hits[:3])
    print("\nunresolved unique:", len({i for v in unresolved.values() for i in v}))
    print("conditional includes:", len(conditional), "in", len({f for f, _ in conditional}), "files")
    print("\nwrote", os.path.join(OUT_DIR, "closure.json"))


if __name__ == "__main__":
    sys.exit(main())