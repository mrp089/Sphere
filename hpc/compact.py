"""Compact transfer of 3D results from the cluster into the repository.

The runs of the campaign jobs (hpc/make_job.py) end up on the cluster as
runs_*/<case>/<case>/{pv.csv, meta.json} in pvmeta_<tag>.tar.xz. The only
route from there into the repository goes through text, so this module packs
them small:

  python hpc/compact.py pack OUT pvmeta_a.tar.xz [...] [--drop COLS] [--coarse GLOB]
      on the cluster: writes OUT (the package, xz-compressed and base85 in
      lines of 100 characters) and prints its header (sizes, SHA-256 hashes
      and a hash per block of 100 lines) to check the copy against; --drop
      leaves out columns of pv.csv that no analysis reads (V_wall, the apex
      positions), keeping the largest relative change of V_wall in the report
      (V_wall_maxchange); --coarse rounds the volumes of the runs that match
      GLOB to 1e-4 mL instead of 1e-5 mL;
  python hpc/compact.py unpack PACKAGE [--only GLOB] [--root DIR]
      in the repository: PACKAGE is the decoded (raw) package; writes
      results/3d/<case>/pv.csv and meta.json.

What is sent:
  * the volume columns of pv.csv (V, V_rv, V_wall) in mL rounded to RES
    and the apex positions (apex_endo_z, apex_epi_z) in micrometres rounded to
    RES, each column as its ORDER-th differences along the steps (the first
    values as lower differences), zigzag varints in one byte stream;
  * the report (meta.json without its spec) flattened to dotted keys, as
    columns over the runs; floats are sent in full except the times t_mesh
    and t_solve (0.1 s) and newton.linear_its_mean (3 decimals);
  * a hash of the spec and a hash of the columns t, P and P_rv (7 significant
    digits of every value).

Given the results_<tag>.tar.gz of a job (which hold run.log) in place of its
pvmeta_<tag>.tar.xz, pack recomputes the Newton report of every run from its
log with newton_report of hpc/run_case.py and the converged flag from it
(meta["newton_recomputed"] = True): runs made with an older parser carry its
report otherwise. A case found in several archives is taken from the last.

What is not sent and is rebuilt on unpack: the spec, from hpc/make_specs.py
of the checked-out code, accepted only if its hash matches; and the columns t,
P and P_rv, computed as hpc/run_case.py computed them (the linear ramp for
the ventricles and phantoms, and for the BiV cases the pressures that
svMultiPhysics applied, from the temporal values file fem.cases.pressure_curve
writes), accepted only if their hash matches. The rebuilt pv.csv thus differs
from the original only in the rounding of the volumes and apex positions, and
meta.json only in the rounding of the times, which meta["transfer"] states."""
import argparse
import base64
import csv
import fnmatch
import glob
import hashlib
import io
import json
import lzma
import os
import struct
import subprocess
import sys
import tarfile
import tempfile

import numpy as np

MAGIC = b"SPHC1"
# column: (unit factor from the SI value in pv.csv, rounding in that unit, order of differences)
CODING = {"V": (1e6, 1e-5, 4), "V_rv": (1e6, 1e-5, 4), "V_wall": (1e6, 1e-4, 3),
          "apex_endo_z": (1e6, 0.1, 3), "apex_epi_z": (1e6, 0.1, 3)}
ROUND = {"t_mesh": 1, "t_solve": 1, "newton.linear_its_mean": 3}
ABSENT = "<absent>"


def spec_hash(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:8]


def pt_hash(rows):
    """Hash of the columns t, P and P_rv of pv.csv rows (dicts of floats)."""
    cols = [c for c in ("t", "P", "P_rv") if c in rows[0]]
    txt = "\n".join(",".join(f"{float(r[c]):.7g}" for c in cols) for r in rows)
    return hashlib.sha256(txt.encode()).hexdigest()[:8]


def _varints(values):
    out = bytearray()
    for v in values:
        v = (v << 1) ^ (v >> 63)          # zigzag: small magnitudes of either sign -> small codes
        v &= (1 << 64) - 1
        while v >= 0x80:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        out.append(v)
    return out


def _read_varints(buf, pos, n):
    vals = []
    for _ in range(n):
        shift = v = 0
        while True:
            b = buf[pos]
            pos += 1
            v |= (b & 0x7F) << shift
            shift += 7
            if b < 0x80:
                break
        v = (v >> 1) ^ -(v & 1)
        vals.append(v)
    return vals, pos


def _differences(q, order):
    d = [list(q)]
    for _ in range(order):
        d.append([b - a for a, b in zip(d[-1][:-1], d[-1][1:])])
    return [d[o][0] for o in range(min(order, len(q)))] + (d[order] if len(q) > order else [])


def _integrate(r, order, n):
    """Inverse of _differences for n values."""
    k = min(order, n)
    heads, top = r[:k], r[k:]
    for o in range(k - 1, -1, -1):
        seq = [heads[o]]
        for x in top:
            seq.append(seq[-1] + x)
        top = seq
    assert len(top) == n
    return top


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = prefix + k
        if isinstance(v, dict) and v:
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _unflatten(flat):
    out = {}
    for key, v in flat.items():
        parts = key.split(".")
        d = out
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v
    return out


def _renewton(meta, log_text):
    """Newton report and converged flag of a run from its log, as hpc/run_case.py
    makes them (the tolerance as solver.xml states it)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run_case import newton_report
    fd, path = tempfile.mkstemp(suffix=".log")
    with os.fdopen(fd, "w") as fh:
        fh.write(log_text)
    nr = newton_report(path, float(f"{meta['spec'].get('newton_tol', 1e-7):.3g}"))
    os.remove(path)
    meta["newton"] = nr
    meta["converged"] = bool(meta["complete"] and nr["unconverged"] == 0 and nr["nonfinite"] == 0
                             and nr["linear_nan"] == 0 and nr["residual_growth"] == 0 and meta["pv_finite"])
    meta["newton_recomputed"] = True


def pack(out, tar_paths, drop=(), coarse=None):
    runs, series, spec_sha, pt_sha, metas = [], [], [], [], []
    stream = bytearray()
    found = {}
    for tp in tar_paths:
        here = {}
        with tarfile.open(tp) as t:
            for m in t.getmembers():
                parts = m.name.split("/")
                if m.isfile() and len(parts) >= 3 and parts[-1] in ("pv.csv", "meta.json", "run.log"):
                    here.setdefault(parts[-2], {})[parts[-1]] = t.extractfile(m).read().decode(errors="replace")
        for case, f in here.items():
            if case in found:
                print(f"{case}: taken from {os.path.basename(tp)}, not an earlier archive", file=sys.stderr)
            found[case] = f
    for case in sorted(found):
        f = found[case]
        if "pv.csv" not in f or "meta.json" not in f:
            print(f"skipped {case}: {sorted(f)}", file=sys.stderr)
            continue
        rows = list(csv.DictReader(io.StringIO(f["pv.csv"])))
        meta = json.loads(f["meta.json"])
        if "run.log" in f:
            _renewton(meta, f["run.log"])
        known = {"step", "t", "P", "P_rv"} | set(CODING)
        assert set(rows[0]) <= known, (case, list(rows[0]))
        cols = [c for c in rows[0] if c not in drop]
        coding = {c: list(CODING[c]) for c in cols if c in CODING}
        if coarse and fnmatch.fnmatch(case, coarse):
            for c in ("V", "V_rv"):
                if c in coding:
                    coding[c][1] = 1e-4
        if [int(r["step"]) for r in rows] != list(range(len(rows))):
            print(f"skipped {case}: its steps are not 0, 1, 2, ...", file=sys.stderr)
            continue
        for c in cols:
            if c in coding:
                unit, res, order = coding[c]
                q = [int(round(float(r[c]) * unit / res)) for r in rows]
                stream += _varints(_differences(q, order))
        runs.append(case)
        series.append([list(rows[0]), len(rows), coding])
        spec_sha.append(spec_hash(meta["spec"]))
        pt_sha.append(pt_hash(rows))
        if "V_wall" in rows[0] and "V_wall" in drop:
            w = [float(r["V_wall"]) for r in rows]
            meta["V_wall_maxchange"] = float(f"{max(abs(x / w[0] - 1.0) for x in w):.3g}")
        flat = _flatten({k: v for k, v in meta.items() if k != "spec"})
        for k, nd in ROUND.items():
            if isinstance(flat.get(k), float):
                flat[k] = round(flat[k], nd)
        metas.append(flat)
    keys = sorted({k for m in metas for k in m})
    header = dict(version=1, round=ROUND, dropped=list(drop), runs=runs, series=series, spec_sha=spec_sha,
                  pt_sha=pt_sha, meta={k: [m.get(k, ABSENT) for m in metas] for k in keys})
    hj = json.dumps(header, separators=(",", ":")).encode()
    raw = MAGIC + struct.pack(">I", len(hj)) + hj + bytes(stream)
    xz = lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)
    b85 = base64.b85encode(xz).decode()
    lines = [b85[i:i + 100] for i in range(0, len(b85), 100)]
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    blocks = {str(i): hashlib.sha256(("\n".join(lines[i:i + 100]) + "\n").encode()).hexdigest()[:12]
              for i in range(0, len(lines), 100)}
    info = dict(nlines=len(lines), xz_sha=hashlib.sha256(xz).hexdigest(), xz_len=len(xz),
                raw_sha=hashlib.sha256(raw).hexdigest(), raw_len=len(raw), blocks=blocks)
    print(json.dumps(info))
    print(f"{len(runs)} runs; header {len(hj)} B, curves {len(stream)} B, raw {len(raw)} B, xz {len(xz)} B, "
          f"{len(lines)} lines", file=sys.stderr)
    return info


def _rebuild_pt(spec, meta, n_rows, here):
    """Columns step, t, P (and P_rv) as hpc/run_case.py computed them."""
    sys.path.insert(0, os.path.join(here, "fem"))
    from cases import pressure_curve
    from post import applied_values
    n_steps, T = spec.get("n_steps", 80), spec.get("T", 20.0)
    rows = [dict(step=0, t=0.0, P=0.0)]
    kind = spec["kind"]
    if kind in ("biv_patient", "biv_idealized"):
        rows[0]["P_rv"] = 0.0
        tk = np.cumsum(np.full(n_rows - 1, T / n_steps))
        ramp = spec.get("ramp", "linear")
        P = {}
        for face, key in (("P", "P_lv_max"), ("P_rv", "P_rv_max")):
            fd, path = tempfile.mkstemp(suffix=".dat")
            with os.fdopen(fd, "w") as fh:
                fh.write(pressure_curve(T, spec[key], ramp))
            P[face] = applied_values(path, tk, ramp == "linear")
            os.remove(path)
        for k in range(n_rows - 1):
            rows.append(dict(step=k + 1, t=float(tk[k]), P=float(P["P"][k]), P_rv=float(P["P_rv"][k])))
    elif kind == "phantom":
        rows[0]["P_rv"] = 0.0
        for k in range(n_rows - 1):
            t = (k + 1) * T / n_steps
            rows.append(dict(step=k + 1, t=t, P=meta["P_lv_max"] * t / T, P_rv=meta["P_rv_max"] * t / T))
    else:
        for k in range(n_rows - 1):
            t = (k + 1) * T / n_steps
            rows.append(dict(step=k + 1, t=t, P=spec["P_max"] * t / T))
    return rows


def unpack(package, root, only="*"):
    raw = open(package, "rb").read()
    assert raw[:len(MAGIC)] == MAGIC, "not a package"
    n = struct.unpack(">I", raw[len(MAGIC):len(MAGIC) + 4])[0]
    pos = len(MAGIC) + 4
    header = json.loads(raw[pos:pos + n])
    pos += n
    specdir = tempfile.mkdtemp()
    subprocess.run([sys.executable, os.path.join(root, "hpc", "make_specs.py"), specdir], check=True,
                   stdout=subprocess.DEVNULL)
    specs = {}
    for p in glob.glob(os.path.join(specdir, "*.json")):
        s = json.load(open(p))
        specs[s["name"]] = s
    written, problems = 0, []
    for i, case in enumerate(header["runs"]):
        orig, n_rows, coding = header["series"][i]
        cols = [c for c in orig if c not in header["dropped"]]
        dropped = [c for c in orig if c in header["dropped"]]
        values = {}
        for c in cols:
            if c in coding:
                unit, res, order = coding[c]
                r, pos = _read_varints(raw, pos, n_rows)
                q = _integrate(r, order, n_rows)
                values[c] = [format(x * res / unit, ".12g") for x in q]
        if not fnmatch.fnmatch(case, only):
            continue
        flat = {k: v[i] for k, v in header["meta"].items() if v[i] != ABSENT}
        meta = _unflatten(flat)
        spec = specs.get(case)
        if spec is None or spec_hash(spec) != header["spec_sha"][i]:
            problems.append(f"{case}: spec of make_specs.py {'missing' if spec is None else 'differs'}")
            continue
        pt = _rebuild_pt(spec, meta, n_rows, root)
        if pt_hash(pt) != header["pt_sha"][i]:
            problems.append(f"{case}: rebuilt t, P, P_rv differ from the run's")
            continue
        rows = []
        for k in range(n_rows):
            rows.append({c: (pt[k][c] if c in pt[k] else values[c][k]) for c in cols})
        out = os.path.join(root, "results", "3d", case)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "pv.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        meta = dict(spec=spec, **meta)
        meta["transfer"] = ("packed on the cluster by hpc/compact.py: "
                            + ", ".join(f"{c} rounded to {coding[c][1]:g} {'mL' if c.startswith('V') else 'um'}"
                                        for c in cols if c in coding)
                            + "; t_mesh, t_solve to 0.1 s; t, P and P_rv rebuilt from the spec"
                            + (f"; columns {', '.join(dropped)} of the run's pv.csv not transferred" if dropped else ""))
        with open(os.path.join(out, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=1)
        written += 1
    assert pos == len(raw), (pos, len(raw))
    print(f"{written} runs written to {os.path.join(root, 'results', '3d')}")
    for p in problems:
        print("NOT WRITTEN", p)
    return written, problems


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack")
    a.add_argument("out")
    a.add_argument("tars", nargs="+")
    a.add_argument("--drop", default="", help="comma-separated columns of pv.csv to leave out")
    a.add_argument("--coarse", default=None, help="runs whose volumes are rounded to 1e-4 mL")
    b = sub.add_parser("unpack")
    b.add_argument("package")
    b.add_argument("--only", default="*")
    b.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args()
    if args.cmd == "pack":
        pack(args.out, args.tars, tuple(c for c in args.drop.split(",") if c), args.coarse)
    else:
        unpack(args.package, args.root, args.only)
