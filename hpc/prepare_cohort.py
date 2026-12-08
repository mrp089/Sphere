"""Prepare the published hearts of the cohort study for the 3D cases.

    python hpc/prepare_cohort.py RAW OUT [--jobs 16] [--only GLOB] [--timeout 3600] [--reuse DIR]

RAW holds the downloaded records:
  strocchi/NN.tar.gz       Strocchi et al. 2020 (Zenodo 3890034), 24 four-chamber hearts (mm)
  rodero_ct/NN.tar.gz      Rodero et al. 2021 (Zenodo 4590294), 20 four-chamber hearts (mm)
  rodero_ssm/NAME.tar.gz   Rodero et al. 2021 (Zenodo 4593739), hearts of their shape model (mm)
  ukb/GROUP.vtu            Ugurlu et al. 2025 (Zenodo 15649643), UK Biobank group means (um)
Every heart goes through hpc/prepare_patient.py with the settings of the
hearts of tier 3 (h = 3 mm, the boundary remeshed in patches; ventricles under
tags 1 and 2 of the cell array "tags" in Strocchi's meshes and of the default
array in Rodero's, under 1 and 0 of "elemTag" in the UK Biobank ones), one
process per heart, each with a time limit. Of the shape model, the mean heart
and the hearts at +-2 SD of each mode. Archives are unpacked into a temporary
folder (members that would land outside it are refused; Strocchi's 350 um
meshes are skipped: the 1 mm EnSight mesh is used, as in tier 3) and the mesh
is the coarsest of the right type in the archive. --reuse copies hearts
already prepared (tier 3) instead, and is how eva, which is not public, joins.
Writes OUT/<name>.npz, .json and .log for each heart, OUT/summary.json (every
heart: source, settings, sizes, measures, time, or the error) and
OUT/hearts.json (the prepared hearts, for hpc/make_specs.py, which reads
data/cohort3/hearts.json)."""
import argparse
import concurrent.futures as cf
import fnmatch
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# group: lv tags, rv tags, cell array of the tags (None: prepare_patient's default),
# scale to m, mesh files to look for in an archive (in order of preference),
# archive members to skip
SOURCES = {"strocchi": dict(lv=[1], rv=[2], tag_name="tags", scale=1e-3, patterns=("*.case",), skip=("*-350um*",)),
           "rodero_ct": dict(lv=[1], rv=[2], tag_name=None, scale=1e-3, patterns=("*.vtk",), skip=()),
           "rodero_ssm": dict(lv=[1], rv=[2], tag_name=None, scale=1e-3, patterns=("*.vtk", "*.vtu"), skip=()),
           "ukb": dict(lv=[1], rv=[0], tag_name="elemTag", scale=1e-6, patterns=None, skip=())}
SSM_KEEP = re.compile(r"^(average|mode\d+[+-]2SD)$")


def heart_name(group, stem):
    if group == "strocchi":
        return f"strocchi_{int(stem):02d}"
    if group == "rodero_ct":
        return f"rodero_{int(stem):02d}"
    if group == "rodero_ssm":
        return "rodero_ssm_" + re.sub(r"[^a-z0-9]+", "_", stem.replace("+", "p").replace("-", "m").lower()).strip("_")
    return "ukb_" + stem


def tasks(raw):
    out = []
    for group in ("strocchi", "rodero_ct", "rodero_ssm"):
        for p in sorted(glob.glob(os.path.join(raw, group, "*.tar.gz"))):
            stem = os.path.basename(p)[:-len(".tar.gz")]
            if (group != "rodero_ssm" and not stem.isdigit()) or (group == "rodero_ssm" and not SSM_KEEP.match(stem)):
                continue
            out.append(dict(name=heart_name(group, stem), group=group, archive=p))
    for p in sorted(glob.glob(os.path.join(raw, "ukb", "*.vtu"))):
        out.append(dict(name=heart_name("ukb", os.path.basename(p)[:-len(".vtu")]), group="ukb", mesh=p))
    return out


def unpack(archive, dest, skip=()):
    """Unpack into dest the regular files and folders that land inside it, but
    not the members that match skip."""
    root = os.path.realpath(dest)
    with tarfile.open(archive) as t:
        keep = []
        for m in t.getmembers():
            target = os.path.realpath(os.path.join(dest, m.name))
            if (m.isfile() or m.isdir()) and os.path.commonpath([root, target]) == root \
                    and not any(fnmatch.fnmatch(m.name, pat) for pat in skip):
                keep.append(m)
        if hasattr(tarfile, "data_filter"):
            t.extractall(dest, members=keep, filter="data")
        else:
            t.extractall(dest, members=keep)


def find_mesh(folder, patterns):
    """The coarsest mesh of the first pattern that matches (by its files' size)."""
    for pat in patterns:
        cands = sorted(glob.glob(os.path.join(folder, "**", pat), recursive=True))
        if cands:
            def size(p):
                stem = os.path.splitext(p)[0]
                return sum(os.path.getsize(q) for q in glob.glob(glob.escape(stem) + ".*")) if p.endswith(".case") \
                    else os.path.getsize(p)
            return min(cands, key=size), cands
    raise FileNotFoundError(f"none of {patterns} in the archive")


def prepare_one(task, out, h, timeout, tmproot):
    name, group = task["name"], task["group"]
    src = SOURCES[group]
    t0 = time.time()
    tmp = None
    log_path = os.path.join(out, name + ".log")
    try:
        if "archive" in task:
            tmp = tempfile.mkdtemp(prefix=name + "_", dir=tmproot)
            unpack(task["archive"], tmp, src["skip"])
            mesh, cands = find_mesh(tmp, src["patterns"])
            found = [os.path.relpath(c, tmp) for c in cands]
        else:
            mesh, found = task["mesh"], [os.path.basename(task["mesh"])]
        cmd = [sys.executable, os.path.join(HERE, "prepare_patient.py"), mesh, name, "--out", out, "--h", repr(h),
               "--lv-tags", *map(str, src["lv"]), "--rv-tags", *map(str, src["rv"]), "--scale", repr(src["scale"]),
               "--method", "patches"] + (["--tag-name", src["tag_name"]] if src["tag_name"] else [])
        if os.path.exists("/usr/bin/time"):   # peak memory of the preparation in the log
            cmd = ["/usr/bin/time", "-f", "# %e s, %M kB max"] + cmd
        with open(log_path, "w") as f:
            f.write("# " + " ".join(os.path.basename(c) if c == mesh else c for c in cmd) + "\n")
            f.write(f"# meshes in the archive: {found}\n")
            f.flush()
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
        info_path = os.path.join(out, name + ".json")
        if r.returncode != 0 or not os.path.exists(info_path):
            tail = open(log_path).read().strip().splitlines()[-3:]
            return dict(name=name, group=group, ok=False, t_total=time.time() - t0,
                        error=f"exit {r.returncode}: " + " | ".join(tail))
        info = json.load(open(info_path))
        mem = re.findall(r"^# ([0-9.]+) s, ([0-9]+) kB max$", open(log_path).read(), re.M)
        info.update(group=group, tag_name=src["tag_name"], mesh_in_archive=os.path.relpath(mesh, tmp) if tmp else None,
                    peak_memory_GB=float(mem[-1][1]) / 1e6 if mem else None)
        json.dump(info, open(info_path, "w"), indent=1)
        return dict(info, ok=True)
    except subprocess.TimeoutExpired:
        return dict(name=name, group=group, ok=False, t_total=time.time() - t0, error=f"over {timeout} s")
    except Exception as e:
        return dict(name=name, group=group, ok=False, t_total=time.time() - t0, error=f"{type(e).__name__}: {e}")
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--h", type=float, default=3e-3)
    ap.add_argument("--timeout", type=float, default=3600.0, help="per heart [s]")
    ap.add_argument("--only", default="*", help="glob on the hearts' names")
    ap.add_argument("--reuse", default=None, help="folder of prepared hearts (<name>.npz, .json) to copy")
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    todo, results = [], []
    for t in tasks(a.raw):
        if fnmatch.fnmatch(t["name"], a.only):
            todo.append(t)
    reuse = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(a.reuse, "*.npz"))) if a.reuse else []
    for name in reuse:
        if not fnmatch.fnmatch(name, a.only) or any(t["name"] == name for t in todo):
            continue
        for ext in (".npz", ".json", ".log"):
            if os.path.exists(os.path.join(a.reuse, name + ext)):
                shutil.copy(os.path.join(a.reuse, name + ext), os.path.join(a.out, name + ext))
        results.append(dict(json.load(open(os.path.join(a.reuse, name + ".json"))), ok=True, reused=True,
                            group="pfaller" if name == "eva" else "tier3"))
    print(f"{len(todo)} hearts to prepare, {len(results)} copied, {a.jobs} at a time", flush=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(prepare_one, t, a.out, a.h, a.timeout, a.tmp) for t in todo]
        for fu in cf.as_completed(futs):
            r = fu.result()
            results.append(r)
            print(f"{time.time() - t0:7.0f} s {r['name']}: "
                  f"{'%d cells' % r['n_cells'] if r['ok'] else r['error']} ({r['t_total']:.0f} s)", flush=True)
    results.sort(key=lambda r: r["name"])
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(results, f, indent=1)
    ok = [r["name"] for r in results if r["ok"]]
    with open(os.path.join(a.out, "hearts.json"), "w") as f:
        json.dump(dict(hearts=ok, groups={r["name"]: r["group"] for r in results if r["ok"]}), f, indent=1)
    bad = [r["name"] for r in results if not r["ok"]]
    print(f"{len(ok)} of {len(results)} hearts prepared in {(time.time() - t0) / 60:.1f} min; failed: {bad}")


if __name__ == "__main__":
    main()
