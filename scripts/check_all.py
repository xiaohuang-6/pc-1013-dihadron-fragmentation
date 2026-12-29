#!/usr/bin/env python3
"""Master verification gate for PC-1013.

Checks:
  1. Refuses python3 -O / PYTHONOPTIMIZE.
  2. Verifies PYC_COUNT == 0 and LEAK_HITS == 0 across repo files.
  3. Re-runs T1..T5 + audit_literature.py in an isolated temp copy? Actually checks
     manifest SHA-256, verifies all data/*.json schemas/invariants, compiles &
     cross-checks ISO C++17 crosscheck.cpp (-Wall -Wextra -Werror) against T2..T5,
     and verifies zero hardcoded 'verified'/'confirmed' booleans in audit_literature.py.
  4. Runs 27 adversarial tamper tests (modify/delete/inject across results_t1..t5,
     crosscheck_out, audit_report, manifest.json, and -O/PYTHONOPTIMIZE refusal).
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

if not __debug__ or sys.flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEAK_PATTERNS = [
    r"/pscratch/",
    r"/global/homes/",
    r"ghp_[A-Za-z0-9]{20,}",
    r"github_pat_[A-Za-z0-9_]{20,}",
    r"sk-[A-Za-z0-9]{20,}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"\bxhuang6\b",
    r"\blogin\d+\b",
    r"\bnid\d+\b",
    r"OPENPHYSICS-BENCH CANARY",
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(root: str) -> int:
    mpath = os.path.join(root, "manifest.json")
    if not os.path.exists(mpath):
        raise ValueError("manifest.json missing")
    manifest = json.load(open(mpath, "r", encoding="utf-8"))
    if manifest.get("schema") != "pc-manifest/1":
        raise ValueError(f"bad manifest schema: {manifest.get('schema')}")
    if manifest.get("problem") != "PC-1013":
        raise ValueError(f"bad manifest problem: {manifest.get('problem')}")
    files = manifest.get("files", {})
    if len(files) != manifest.get("file_count"):
        raise ValueError("manifest file_count mismatch")
    actual = set()
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in {".git", "__pycache__", "work"})
        for fn in sorted(fns):
            if fn in {"manifest.json", "crosscheck"} or fn.endswith((".pyc", ".pyo", ".o")):
                continue
            rel = os.path.relpath(os.path.join(dp, fn), root).replace(os.sep, "/")
            actual.add(rel)
    missing = set(files.keys()) - actual
    extra = actual - set(files.keys())
    if missing:
        raise ValueError(f"manifest missing files on disk: {sorted(missing)}")
    if extra:
        raise ValueError(f"untracked extra files on disk: {sorted(extra)}")
    for rel, expected in files.items():
        got = sha256_file(os.path.join(root, rel))
        if got != expected:
            raise ValueError(f"SHA-256 mismatch for {rel}: {got} != {expected}")
    return len(files)


def verify_outputs(root: str) -> dict:
    # Load all JSON artifacts and verify core physics invariants
    t1 = json.load(open(os.path.join(root, "data", "results_t1.json"), "r", encoding="utf-8"))
    t2 = json.load(open(os.path.join(root, "data", "results_t2.json"), "r", encoding="utf-8"))
    t3 = json.load(open(os.path.join(root, "data", "results_t3.json"), "r", encoding="utf-8"))
    t4 = json.load(open(os.path.join(root, "data", "results_t4.json"), "r", encoding="utf-8"))
    t5 = json.load(open(os.path.join(root, "data", "results_t5.json"), "r", encoding="utf-8"))
    au = json.load(open(os.path.join(root, "data", "audit_report.json"), "r", encoding="utf-8"))

    # T1 checks
    assert t1["theorem"] == "T1" and t1["status"] == "PASS"
    assert t1["symbolic_proofs"]["LO_RG_closure_all_4_channels_exact"] is True
    assert t1["symbolic_proofs"]["convention_1_over_4z_reweighted_LO_RG_closure_exact"] is True
    assert t1["symbolic_proofs"]["plus_dist_endpoint_cancellation_exact"] is True
    assert t1["symbolic_proofs"]["J2_parton_to_z_zeta_kT_Mh_phiR"] == "Mh*z**3*(1 - zeta**2)/8"
    assert len(t1["phase_space_table"]) >= 20
    for row in t1["phase_space_table"]:
        zm = float(row["zeta_minus"]["mid"])
        zp = float(row["zeta_plus"]["mid"])
        assert -1.0 < zm < zp < 1.0
        assert float(row["RT_max_GeV"]["mid"]) > 0.0

    # T2 checks
    assert t2["theorem"] == "T2" and t2["status"] == "PASS"
    assert t2["symbolic_proofs"]["momentum_conservation_N2"] is True
    assert abs(float(t2["N3_anomalous_dimensions_4pi"]["minus_sum_q_4pi"]["mid"]) - 4.0) < 1e-10
    assert len(t2["alphas_table"]) == 8
    for row in t2["alphas_table"]:
        a2 = float(row["alphas_2loop"]["mid"])
        assert 0.08 < a2 < 0.35
    for row in t2["evolution_operators_from_mb"]:
        r = float(row["H1_over_D1_NS_ratio"]["mid"])
        assert 0.0 < r < 1.0
    for row in t2["eec_22_closure_table"]:
        assert float(row["closure_err_q"]) < 1e-60
        assert float(row["closure_err_g"]) < 1e-60

    # T3 checks
    assert t3["theorem"] == "T3" and t3["status"] == "PASS"
    assert t3["symbolic_proofs"]["gluon_zeta_parity_exact"] is True
    for row in t3["partial_wave_projections"]:
        assert float(row["gluon_P_over_S_abs"]) < 1e-50
        assert abs(float(row["quark_P_over_S"]["mid"])) > 0.05
    lep_kmpz = [r for r in t3["KMPZ_plateau_audit"] if r["mu_GeV"] == "45.6"][0]
    assert abs(float(lep_kmpz["plateau_frac_overshoot_KMPZ_vs_exact"]["mid"])) > 0.10

    # T4 checks
    assert t4["theorem"] == "T4" and t4["status"] == "PASS"
    assert t4["symbolic_proofs"]["dFV_F_collinear_limit_exact_ddim_Pqq"] is True
    assert t4["symbolic_proofs"]["dFV_qg_and_gq_collinear_limits_exact_ddim"] is True
    assert t4["symbolic_proofs"]["dFV_virtual_poles_and_finite_2pi2_over_3_minus_8"] is True
    assert t4["symbolic_proofs"]["dFV_real_plus_virtual_1eps2_and_1eps_cancel"] is True
    assert t4["symbolic_proofs"]["dFV_real_plus_virtual_finite_3_over_2"] is True
    assert t4["symbolic_proofs"]["dFV_single_quark_pole_equals_minus_Pqq"] is True
    assert t4["symbolic_proofs"]["dFV_single_quark_finite_matches_fq_M"] is True
    assert t4["symbolic_proofs"]["dFV_Appendix_fq_plus_fg_x_moment_3_over_2"] is True
    assert t4["symbolic_proofs"]["dFV_MSbar_collinear_CT_cancels_all_poles"] is True
    assert t4["symbolic_proofs"]["GL32_vs_SymPy_Iq_match"] is True
    assert t4["symbolic_proofs"]["xspace_DGLAP_Mellin_moments_N2_to_5_match"] is True
    assert float(t4["mellin_moment_validation"]["pointwise_4channel_operator_max_rel_err"]) < 1e-12
    assert float(t4["mellin_moment_validation"]["max_rel_err"]) < 2e-3
    assert float(t4["mellin_moment_validation"]["moments"]["NS_N=5"]) < 1e-6
    assert float(t4["mellin_moment_validation"]["moments"]["SG_N=7"]["rel_err_Sigma"]) < 1e-6
    assert float(t4["max_prediction_grid_conv_rel_err"]) < 5e-6
    zscan = t4["xspace_evolution_z_scan"]["rows"]
    assert len(zscan) == 5
    ns_vals = [float(r["NS_LO_ratio"]) for r in zscan]
    full_vals = [float(r["full_qg_LO_ratio"]) for r in zscan]
    assert ns_vals[0] > ns_vals[-1] + 0.3, "NS LO ratio must vary strongly with z"
    assert all(fv > nv for fv, nv in zip(full_vals, ns_vals)), "Gluon mixing must enhance u->pipi at z<=0.6"
    for row in t4["predictions_u_to_pipi"]:
        assert float(row["dsigma_u_GeV_m2"]["mid"]) > 0.0
        assert float(row["rel_err_total"]) > 0.0
        assert float(row["RG_eff_full_qg_M12_to_Qhalf"]) > 0.0

    # T5 checks
    assert t5["theorem"] == "T5" and t5["status"] == "PASS"
    assert float(t5["quench_max_norm_err"]) < 1e-11
    assert float(t5["quench_max_energy_err"]) < 1e-10
    assert float(t5["quench_max_pair_sumrule_err"]) < 1e-11
    assert len(t5["schwinger_spectrum_rows"]) >= 10
    assert len(t5["quench_dihadron_rows"]) >= 4

    # Audit checks: zero hardcoded verified/confirmed booleans in script!
    audit_src = open(os.path.join(root, "scripts", "audit_literature.py"), "r", encoding="utf-8").read()
    assert not re.search(r'"(verified|confirmed)"\s*:\s*True', audit_src)
    assert au["schema"] == "pc-audit/1" and au["status"] == "PASS"
    assert au["checked_by_calculation_count"] == len(au["checked_by_calculation"])
    assert au["manual_reading_only_count"] == len(au["manual_reading_only"])
    assert au["discrepancy_flagged_count"] == sum(1 for e in au["checked_by_calculation"] if e["discrepancy_flagged"])
    assert au["checked_by_calculation_count"] >= 8
    assert au["discrepancy_flagged_count"] >= 3

    # Cross-check C++17 output residuals against T2/T3/T4
    cpp_txt = open(os.path.join(root, "data", "crosscheck_out.txt"), "r", encoding="utf-8").read().splitlines()
    cpp_as = {}
    cpp_pw = None
    cpp_eec = None
    cpp_pred = {}
    for ln in cpp_txt:
        parts = dict(tok.split("=") for tok in ln.split()[1:]) if ln.strip() else {}
        if ln.startswith("ALPHAS "):
            cpp_as[parts["mu"]] = parts
        elif ln.startswith("PW_M3_Z04 "):
            cpp_pw = parts
        elif ln.startswith("EEC_MATCH "):
            cpp_eec = parts
        elif ln.startswith("PRED_LEP "):
            cpp_pred[parts["M12"]] = parts

    max_as_res = 0.0
    for row in t2["alphas_table"]:
        mu_f = float(row["mu_GeV"])
        for k, v in cpp_as.items():
            if abs(float(k) - mu_f) < 1e-6:
                res = abs(float(v["a2"]) - float(row["alphas_2loop"]["mid"]))
                max_as_res = max(max_as_res, res)
    assert max_as_res < 1e-10, f"C++ alpha_s mismatch: {max_as_res}"

    pw_t3 = [r for r in t3["partial_wave_projections"] if r["case"] == "pipi_M3GeV_z0.4"][0]
    pw_res_qS = abs(float(cpp_pw["qS"]) - float(pw_t3["quark_S_l0"]["mid"]))
    pw_res_qP = abs(float(cpp_pw["qP"]) - float(pw_t3["quark_P_l1"]["mid"]))
    pw_res_gP = abs(float(cpp_pw["gP"]))
    assert pw_res_qS < 1e-10 and pw_res_qP < 1e-10 and pw_res_gP < 1e-12

    eec_q_res = abs(float(cpp_eec["c_q_4pi"]) - 4.0)
    eec_g_res = abs(float(cpp_eec["c_g_4pi_Nf5"]) - (14.0 / 5.0 * 3.0 + 1.0 / 5.0 * 5.0))
    assert eec_q_res < 1e-10 and eec_g_res < 1e-10

    p3_cpp = [v for k, v in cpp_pred.items() if abs(float(k) - 3.0) < 1e-9][0]
    p3_t4 = [r for r in t4["predictions_u_to_pipi"] if r["Q_GeV"] == "91.1876" and r["z1"] == "0.20" and r["M12_GeV"] == "3.0"][0]
    pred_res = abs(float(p3_cpp["dsig_u"]) - float(p3_t4["dsigma_u_GeV_m2"]["mid"]))
    assert pred_res < 1e-9, f"C++ PRED_LEP M12=3 mismatch: {pred_res}"
    p5_cpp = [v for k, v in cpp_pred.items() if abs(float(k) - 5.0) < 1e-9][0]
    p5_t4 = [r for r in t4["predictions_u_to_pipi"] if r["Q_GeV"] == "91.1876" and r["z1"] == "0.20" and r["M12_GeV"] == "5.0"][0]
    pred5_res = abs(float(p5_cpp["dsig_u"]) - float(p5_t4["dsigma_u_GeV_m2"]["mid"]))
    assert pred5_res < 1e-9, f"C++ PRED_LEP M12=5 mismatch: {pred5_res}"

    return {
        "max_as_res": max_as_res,
        "pw_res_qS": pw_res_qS,
        "pw_res_qP": pw_res_qP,
        "pw_res_gP": pw_res_gP,
        "eec_q_res": eec_q_res,
        "eec_g_res": eec_g_res,
        "pred_res": pred_res,
    }


def check_hygiene(root: str) -> tuple[int, int]:
    pyc_count = 0
    leak_hits = 0
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d != ".git"]
        for d in dns:
            if d == "__pycache__":
                pyc_count += 1
        for fn in fns:
            if fn.endswith((".pyc", ".pyo")):
                pyc_count += 1
                continue
            if fn == "crosscheck" or fn.endswith(".o"):
                continue
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            if rel == "scripts/check_all.py":
                continue
            try:
                txt = open(full, "r", encoding="utf-8").read()
            except UnicodeDecodeError:
                continue
            for pat in LEAK_PATTERNS:
                if re.search(pat, txt):
                    print(f"LEAK HIT [{pat}] in {rel}", file=sys.stderr)
                    leak_hits += 1
    return pyc_count, leak_hits


def run_tamper_tests(root: str) -> tuple[int, int]:
    def _expect_fail(fn, label: str) -> bool:
        try:
            fn()
        except Exception:
            return True
        print(f"TAMPER ESCAPED: {label}", file=sys.stderr)
        return False

    passed = 0
    total = 0

    def _case(label: str, mutate_fn, check_fn):
        nonlocal passed, total
        total += 1
        with tempfile.TemporaryDirectory() as td:
            dst = os.path.join(td, "repo")
            shutil.copytree(root, dst, ignore=shutil.ignore_patterns(".git", "__pycache__", "work", "crosscheck"))
            mutate_fn(dst)
            if _expect_fail(lambda: check_fn(dst), label):
                passed += 1

    def mod_json(path_rel, updater):
        def _m(d):
            p = os.path.join(d, path_rel)
            obj = json.load(open(p, "r", encoding="utf-8"))
            updater(obj)
            json.dump(obj, open(p, "w", encoding="utf-8"))
        return _m

    def del_file(path_rel):
        return lambda d: os.remove(os.path.join(d, path_rel))

    def inject_file(path_rel, content):
        def _m(d):
            p = os.path.join(d, path_rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w", encoding="utf-8").write(content)
        return _m

    def mod_text(path_rel, old, new):
        def _m(d):
            p = os.path.join(d, path_rel)
            open(p, "w", encoding="utf-8").write(open(p, "r", encoding="utf-8").read().replace(old, new, 1))
        return _m

    # 1-5: Manifest tamper tests
    _case("manifest_delete", del_file("manifest.json"), verify_manifest)
    _case("manifest_bad_schema", mod_json("manifest.json", lambda o: o.update({"schema": "bad/0"})), verify_manifest)
    _case("manifest_bad_hash", mod_json("manifest.json", lambda o: o["files"].update({"README.md": "0" * 64})), verify_manifest)
    _case("manifest_missing_file", del_file("data/results_t1.json"), verify_manifest)
    _case("manifest_injected_extra", inject_file("evil_extra.txt", "rogue"), verify_manifest)
    _case("manifest_wrong_count", mod_json("manifest.json", lambda o: o.update({"file_count": 999})), verify_manifest)
    _case("manifest_wrong_problem", mod_json("manifest.json", lambda o: o.update({"problem": "PC-9999"})), verify_manifest)

    # 8-12: T1 tamper tests
    _case("t1_bad_status", mod_json("data/results_t1.json", lambda o: o.update({"status": "FAIL"})), verify_outputs)
    _case("t1_rg_closure_false", mod_json("data/results_t1.json", lambda o: o["symbolic_proofs"].update({"LO_RG_closure_all_4_channels_exact": False})), verify_outputs)
    _case("t1_4z_reweighted_closure_false", mod_json("data/results_t1.json", lambda o: o["symbolic_proofs"].update({"convention_1_over_4z_reweighted_LO_RG_closure_exact": False})), verify_outputs)
    _case("t1_drop_Mh_jacobian", mod_json("data/results_t1.json", lambda o: o["symbolic_proofs"].update({"J2_parton_to_z_zeta_kT_Mh_phiR": "z**3*(1 - zeta**2)/8"})), verify_outputs)
    _case("t1_negative_RTmax", mod_json("data/results_t1.json", lambda o: o["phase_space_table"][0]["RT_max_GeV"].update({"mid": "-0.1"})), verify_outputs)

    # 12-14: T2 tamper tests
    _case("t2_break_N3_sum", mod_json("data/results_t2.json", lambda o: o["N3_anomalous_dimensions_4pi"]["minus_sum_q_4pi"].update({"mid": "3.5"})), verify_outputs)
    _case("t2_break_closure_err", mod_json("data/results_t2.json", lambda o: o["eec_22_closure_table"][0].update({"closure_err_q": "1e-5"})), verify_outputs)
    _case("t2_break_positivity", mod_json("data/results_t2.json", lambda o: o["evolution_operators_from_mb"][0]["H1_over_D1_NS_ratio"].update({"mid": "1.2"})), verify_outputs)

    # 15-16: T3 tamper tests
    _case("t3_nonzero_gluon_Pwave", mod_json("data/results_t3.json", lambda o: o["partial_wave_projections"][0].update({"gluon_P_over_S_abs": "0.1"})), verify_outputs)
    _case("t3_zero_kmpz_overshoot", mod_json("data/results_t3.json", lambda o: [r["plateau_frac_overshoot_KMPZ_vs_exact"].update({"mid": "0.0"}) for r in o["KMPZ_plateau_audit"]]), verify_outputs)

    # 17-20: T4 tamper tests
    _case("t4_bad_dFV_pole", mod_json("data/results_t4.json", lambda o: o["symbolic_proofs"].update({"dFV_virtual_poles_and_finite_2pi2_over_3_minus_8": False})), verify_outputs)
    _case("t4_bad_real_virt_cancel", mod_json("data/results_t4.json", lambda o: o["symbolic_proofs"].update({"dFV_real_plus_virtual_1eps2_and_1eps_cancel": False})), verify_outputs)
    _case("t4_bad_mellin_validation", mod_json("data/results_t4.json", lambda o: o["mellin_moment_validation"].update({"max_rel_err": "1e-2"})), verify_outputs)
    _case("t4_negative_xsec", mod_json("data/results_t4.json", lambda o: o["predictions_u_to_pipi"][0]["dsigma_u_GeV_m2"].update({"mid": "-1.0"})), verify_outputs)

    # 19-20: T5 tamper tests
    _case("t5_bad_quench_norm", mod_json("data/results_t5.json", lambda o: o.update({"quench_max_norm_err": "1e-4"})), verify_outputs)
    _case("t5_bad_pair_sumrule", mod_json("data/results_t5.json", lambda o: o.update({"quench_max_pair_sumrule_err": "1e-3"})), verify_outputs)

    # 21-22: Audit & C++ cross-check tamper tests
    _case("audit_inject_verified_true", inject_file("scripts/audit_literature.py", '"verified": True\n'), verify_outputs)
    _case("cpp_corrupt_alphas", mod_text("data/crosscheck_out.txt", "a2=1.180000000000e-01", "a2=1.500000000000e-01"), verify_outputs)

    # 23-24: python3 -O and PYTHONOPTIMIZE=1 refusal tests
    for label, cmd, env_extra in [
        ("refuse_python_dash_O", [sys.executable, "-O", os.path.join(root, "scripts", "check_all.py")], {}),
        ("refuse_PYTHONOPTIMIZE", [sys.executable, os.path.join(root, "scripts", "check_all.py")], {"PYTHONOPTIMIZE": "1"}),
    ]:
        total += 1
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env.update(env_extra)
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            passed += 1
        else:
            print(f"TAMPER ESCAPED: {label}", file=sys.stderr)

    return passed, total


def main() -> None:
    n_manifest = verify_manifest(ROOT)
    res = verify_outputs(ROOT)
    pyc_count, leak_hits = check_hygiene(ROOT)
    if pyc_count != 0:
        raise SystemExit(f"ERROR: PYC_COUNT={pyc_count} != 0")
    if leak_hits != 0:
        raise SystemExit(f"ERROR: LEAK_HITS={leak_hits} != 0")

    # Compile C++17 with strict warnings-as-errors into temp dir (no artifacts in repo!)
    with tempfile.TemporaryDirectory() as td:
        bin_path = os.path.join(td, "crosscheck")
        comp = subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", os.path.join(ROOT, "scripts", "crosscheck.cpp"), "-o", bin_path],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            raise SystemExit(f"ERROR: C++17 compile failed:\n{comp.stderr}")
        run = subprocess.run([bin_path], capture_output=True, text=True)
        if run.returncode != 0:
            raise SystemExit(f"ERROR: C++17 run failed:\n{run.stderr}")
        saved_cpp = open(os.path.join(ROOT, "data", "crosscheck_out.txt"), "r", encoding="utf-8").read()
        if run.stdout != saved_cpp:
            raise SystemExit("ERROR: C++17 crosscheck output drifted from saved data/crosscheck_out.txt")

    t_pass, t_tot = run_tamper_tests(ROOT)
    assert t_pass == t_tot, f"Tamper tests failed: {t_pass}/{t_tot}"

    print(f"CHECK_ALL=PASS")
    print(f"MANIFEST_FILES_VERIFIED={n_manifest}")
    print(f"TAMPER_TESTS_REJECTED={t_pass}/{t_tot}")
    print(f"PYC_COUNT={pyc_count}")
    print(f"LEAK_HITS={leak_hits}")
    print(f"CPP17_DETERMINISTIC=EXACT ({len(saved_cpp.splitlines())} lines)")
    print(
        f"CPP17_RESIDUALS alphas={res['max_as_res']:.3e} pw_qS={res['pw_res_qS']:.3e} "
        f"pw_qP={res['pw_res_qP']:.3e} pw_gP={res['pw_res_gP']:.3e} "
        f"eec_q={res['eec_q_res']:.3e} eec_g={res['eec_g_res']:.3e} pred_lep={res['pred_res']:.3e}"
    )


if __name__ == "__main__":
    main()
