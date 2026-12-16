#!/usr/bin/env python3
"""
Set up SIPP Web: fetch third-party code, install the model files you
downloaded, write .env and check that everything is in place.

    1. Put your downloads into assets/ (see README.md).
    2. python3 scripts/setup.py
    3. docker compose up -d --build

Without a command, all steps run in order and the files are found in assets/
by their content, so their names do not matter. The steps can also be run on
their own (fetch-code, install, configure, check), and install accepts explicit
paths (--smpl, --skel, --hit-pretrained) for files kept elsewhere.

Only the Python standard library is used; `git` must be on PATH.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ENV_FILE = ROOT / ".env"
ENV_EXAMPLE = ROOT / ".env.example"
REFERENCE = ROOT / "reference"
SKEL_DIR = REFERENCE / "SKEL"
SMPL_FITTING_DIR = REFERENCE / "SMPL-Fitting"
HIT_DIR = REFERENCE / "HIT"
SMPL_FACES = REFERENCE / "data" / "resources" / "smpl_faces.npy"

# --------------------------------------------------------------------------
# Pinned third-party code
# --------------------------------------------------------------------------
REPOS = {
    "SKEL": {
        "url": "https://github.com/MarilynKeller/SKEL.git",
        "commit": "1ef2815c2dd52127073e411960b51bca9d317f09",
        "dest": SKEL_DIR,
        "patch": ROOT / "patches" / "skel-sipp-webapp.patch",
    },
    "SMPL-Fitting": {
        "url": "https://github.com/gambimar/SMPL-Fitting.git",
        "commit": "049c7e03a86da13f364647564c5337427757a042",
        "dest": SMPL_FITTING_DIR,
        "patch": None,
    },
}

# --------------------------------------------------------------------------
# Files that must be downloaded by each user (licence-restricted)
# --------------------------------------------------------------------------
SMPL_GENDERS = {
    # target name          official name inside SMPL_python_v.1.1.0.zip
    "SMPL_FEMALE.pkl": "basicmodel_f_lbs_10_207_0_v1.1.0.pkl",
    "SMPL_MALE.pkl": "basicmodel_m_lbs_10_207_0_v1.1.0.pkl",
    "SMPL_NEUTRAL.pkl": "basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl",
}
SKEL_MODEL_DIRNAME = "skel_models_v1.1"
HIT_GENDERS = ("hit_male", "hit_female")

# SHA-256 of the files the pipeline was validated with. A mismatch is reported
# as a warning (or an error with --strict): it usually means a different
# release of the model was downloaded.
KNOWN_SHA256 = {
    "SMPL_MALE.pkl": "ed4d55bb3041fefc6f73b70694d6c8edc1020c0d07340be5cc651cae2c6a6ae3",
    "SMPL_FEMALE.pkl": "6d4a1791b6b94880397e1a3a4539b703a228d2150c57de7b288389a8115f4ef0",
    "SMPL_NEUTRAL.pkl": "4924f235e63f7c5d5b690acedf736419c2edb846a2d69fc0956169615fa75688",
    "smpl_faces.npy": "7ee8e99db736acf178a6078ab5710ca942edc3738d34c72f41a35c40b370e045",
    "skel_male.pkl": "5da67c629475e2bf8cf564763e3454e61f1e15f7793f1c9d99359f3d728b6066",
    "skel_female.pkl": "dfe29f1736a7161b204a6d2ece2943f6b3135996f5ad77df3dcfa196f6821b40",
    "hit_male/config.yaml": "1cc259057a02c1177844484f0069f227e34f6e23cc02af68163d81fd3b7cc559",
    "hit_female/config.yaml": "fac75ba31cd2a64ddcc29d1a9e08b967bf84524a0891d1567916079a97542749",
    "hit_male/ckpts/model-epoch=1429-val_accuracy=0.739042.ckpt": "fcfc250a5836ea6dd6f2e0d379f2edb332254b904ac41d4700e5034d055bef7c",
    "hit_female/ckpts/model-epoch=1479-val_accuracy=0.708701.ckpt": "00d018dd54e2488cb89707b2b47d7126fda8e525083d536814eb7ca8228abcb5",
    "soma/canonical.npz": "93709cbf0b2d74b3233d3fdb8f84769093206d5e43399a8d8dab53c343beb6bb",
    "soma/shot_001.npz": "ad04df248a67739e5db7fd4a9ec01e854f7e67b36c1a0e1adb75cf2085764db9",
    "soma/layers/tpose/skin_layer_tpose_modified.obj": "26986f07b6a33597aefd59af35eba1de7c5302e9982ad4f9ab20f22ac0741cff",
    "soma/layers/tpose/musc_mesh-S1-TPose.obj": "a050514e5a7427539e5be5e27931abf9b6473b7826ed0f1627a5cf6c27a6324f",
    "soma/layers/tpose/skel_mesh-S1-TPose.obj": "b52d4e19bc0ebfa115c8fec4e2d741d1380d6a647b88e0122a1c53e51fba75f6",
}

# Hugging Face facebook/sam-3d-body-dinov3 (gated): the Picture modes.
SAM3D_REQUIRED = (
    "model.ckpt",
    "model_config.yaml",
    "assets/mhr_model.pt",
)
DEFAULT_SAM3D_DIR = "./assets/sam-3d-body-dinov3"
DEFAULT_SOMA_DIR = "./assets/soma_s1"

# SKIM dataset (gvv-assets.mpi-inf.mpg.de/soma, registration): subject S1 of the
# SOMA anatomy. Only this subject is used; it stays a folder and is mounted.
SOMA_SUBJECT = "S1"
SOMA_MODIFIED_SKIN = "layers/tpose/skin_layer_tpose_modified.obj"
SOMA_REQUIRED = (
    "canonical.npz",
    "shot_001.npz",
    SOMA_MODIFIED_SKIN,
    "layers/tpose/musc_mesh-S1-TPose.obj",
    "layers/tpose/skel_mesh-S1-TPose.obj",
)
# Files that identify the S1 folder of a SKIM download (the modified skin
# layer is not part of SKIM, so it is not used to recognise the download).
SOMA_MARKERS = tuple(rel for rel in SOMA_REQUIRED if rel != SOMA_MODIFIED_SKIN)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def info(msg: str) -> None:
    print(msg, flush=True)


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def run(cmd: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(
        cmd, cwd=cwd, check=False, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    if result.returncode != 0:
        die(f"command failed ({result.returncode}): {' '.join(cmd)}\n{result.stdout}")
    return result.stdout.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def is_lfs_pointer(path: Path) -> bool:
    """Hugging Face downloads made with git but without git-lfs contain only pointers."""
    try:
        if path.stat().st_size > 1024:
            return False
        return path.read_bytes().startswith(b"version https://git-lfs")
    except OSError:
        return False


def probe(path: Path) -> str:
    """'file', 'dir', 'missing' or 'denied' (an ancestor is not readable by this user)."""
    try:
        if path.is_symlink() and not path.exists():
            return "missing"
        return "dir" if path.is_dir() else ("file" if path.exists() else "missing")
    except PermissionError:
        return "denied"


def same_place(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def copy_file(src: Path, dst: Path) -> None:
    if same_place(src, dst):
        info(f"  {dst.relative_to(ROOT)} already in place")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    info(f"  installed {dst.relative_to(ROOT)}")


def copy_tree(src: Path, dst: Path) -> None:
    if same_place(src, dst):
        info(f"  {dst.relative_to(ROOT)}/ already in place")
        return
    src_r, dst_r = src.resolve(), dst.resolve()
    if dst_r in src_r.parents or src_r in dst_r.parents:
        die(f"source {src} and destination {dst} overlap; copy the files elsewhere first")
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False)
    info(f"  installed {dst.relative_to(ROOT)}/")


def unpacked(source: Path, stack: list) -> Path:
    """Return a directory for `source`: the folder itself, or a zip extracted to a temp dir."""
    if source.is_dir():
        return source
    if source.is_file() and zipfile.is_zipfile(source):
        tmp = tempfile.TemporaryDirectory(prefix="sipp-assets-")
        stack.append(tmp)
        info(f"  extracting {source.name} ...")
        with zipfile.ZipFile(source) as archive:
            archive.extractall(tmp.name)
        return Path(tmp.name)
    die(f"not a folder or .zip file: {source}")
    raise AssertionError  # unreachable


def find_one(base: Path, name: str, want_dir: bool = False) -> Path | None:
    if base.name == name and base.is_dir() == want_dir:
        return base
    hits = sorted(
        p for p in base.rglob(name)
        if (p.is_dir() if want_dir else p.is_file()) and "__MACOSX" not in p.parts
    )
    if len(hits) > 1:
        die(f"found several '{name}' under {base}: " + ", ".join(map(str, hits)))
    return hits[0] if hits else None


# --------------------------------------------------------------------------
# fetch-code
# --------------------------------------------------------------------------
def fetch_code(_: argparse.Namespace) -> None:
    if shutil.which("git") is None:
        die("git is not installed")
    for name, spec in REPOS.items():
        dest: Path = spec["dest"]
        info(f"[{name}] {spec['url']} @ {spec['commit'][:7]}")
        if dest.exists() and not (dest / ".git").exists():
            # Leftovers of an older checkout that tracked these folders (caches, empty dirs).
            junk = {"__pycache__", ".DS_Store"}
            real = [p for p in dest.rglob("*") if p.is_file() and not (junk & set(p.parts))]
            if real:
                die(f"{dest} exists but is not a git checkout ({len(real)} files, e.g. "
                    f"{real[0].relative_to(ROOT)}). Move it away and re-run.")
            shutil.rmtree(dest)
            info("  removed leftover empty folder")
        if dest.exists():
            head = run(["git", "rev-parse", "HEAD"], cwd=dest)
            if head != spec["commit"]:
                die(f"{dest} is at {head[:7]}, expected {spec['commit'][:7]}. Move it away and re-run.")
            info("  already present at the pinned commit")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            run(["git", "clone", "--quiet", spec["url"], str(dest)])
            run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", spec["commit"]], cwd=dest)
            info("  cloned")
        if (dest / ".gitmodules").is_file():
            # SMPL-Fitting: pyTorchChamferDistance (GPU chamfer distance) is a submodule.
            run(["git", "submodule", "update", "--init", "--recursive", "--quiet"], cwd=dest)
            info("  submodules initialised")
        patch = spec["patch"]
        if patch is not None:
            reverse_ok = subprocess.run(
                ["git", "apply", "--reverse", "--check", str(patch)],
                cwd=dest, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ).returncode == 0
            if reverse_ok:
                info(f"  {patch.name} already applied")
            else:
                run(["git", "apply", str(patch)], cwd=dest)
                info(f"  applied {patch.name}")


# --------------------------------------------------------------------------
# install
# --------------------------------------------------------------------------
def install_smpl(source: Path, stack: list) -> None:
    info("[SMPL] " + str(source))
    base = unpacked(source, stack)
    target_dir = SKEL_DIR / "models" / "smpl"
    for target, official in SMPL_GENDERS.items():
        src = find_one(base, target) or find_one(base, official)
        if src is None:
            die(f"neither {target} nor {official} found in {source}")
        copy_file(src, target_dir / target)


def install_skel(source: Path, stack: list) -> None:
    info("[SKEL models] " + str(source))
    base = unpacked(source, stack)
    src = find_one(base, SKEL_MODEL_DIRNAME, want_dir=True)
    if src is None:
        # Accept a folder that directly contains skel_male.pkl / skel_female.pkl.
        if (base / "skel_male.pkl").is_file() and (base / "skel_female.pkl").is_file():
            src = base
        else:
            die(f"no {SKEL_MODEL_DIRNAME}/ folder (with skel_male.pkl, skel_female.pkl) in {source}")
    copy_tree(src, SKEL_DIR / "models" / SKEL_MODEL_DIRNAME)


def install_hit(source: Path, stack: list) -> None:
    info("[HIT pretrained] " + str(source))
    base = unpacked(source, stack)
    target = HIT_DIR / "pretrained"
    for gender in HIT_GENDERS:
        src = find_one(base, gender, want_dir=True)
        if src is None:
            die(f"no {gender}/ folder in {source}")
        copy_tree(src, target / gender)
    # Optional: only used for re-training HIT, not for inference.
    for extra in ("pretrained_male_smpl.ckpt", "pretrained_female_smpl.ckpt"):
        src = find_one(base, extra)
        if src is not None:
            copy_file(src, target / extra)


class PickledObject:
    """Stands in for every class in a SMPL model file, so that reading the file
    needs no numpy, scipy or chumpy and runs no code from it."""
    def __init__(self, *args) -> None:
        self.args, self.state = args, None

    def __setstate__(self, state) -> None:
        self.state = state


class SmplUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        return PickledObject


def write_smpl_faces() -> None:
    """Write the triangle list of the SMPL mesh as a .npy file. It is the same
    in all SMPL models and may not be redistributed with this repository."""
    if SMPL_FACES.is_file() and sha256(SMPL_FACES) == KNOWN_SHA256["smpl_faces.npy"]:
        return
    model = next((p for p in (SKEL_DIR / "models" / "smpl" / name for name in SMPL_GENDERS) if p.is_file()), None)
    if model is None:
        return
    with model.open("rb") as handle:
        faces = SmplUnpickler(handle, encoding="latin1").load()["f"]
    _, shape, dtype, fortran_order, data = faces.state  # state of a pickled numpy array
    if tuple(shape) != (13776, 3) or dtype.args[0] != "u4" or fortran_order:
        die(f"unexpected triangle list in {model}; use SMPL for Python v1.1.0")
    header = "{'descr': '<u4', 'fortran_order': False, 'shape': (13776, 3), }"
    header = header.ljust(117) + "\n"  # the data starts at a multiple of 64 bytes
    SMPL_FACES.parent.mkdir(parents=True, exist_ok=True)
    SMPL_FACES.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header))
                           + header.encode("latin1") + data.encode("latin1"))
    info(f"  wrote {SMPL_FACES.relative_to(ROOT)} from {model.name}")


def link_smpl_fitting_models() -> None:
    """SMPL-Fitting and HIT read SMPL/SKEL from SMPL-Fitting/data/body_models."""
    if not SMPL_FITTING_DIR.is_dir():
        die("reference/SMPL-Fitting is missing. Run 'fetch-code' first.")
    body_models = SMPL_FITTING_DIR / "data" / "body_models"
    info("[SMPL-Fitting body_models]")
    for target in SMPL_GENDERS:
        src = SKEL_DIR / "models" / "smpl" / target
        if src.is_file():
            # A real copy, not a link: the folder is bind-mounted into Docker.
            copy_file(src, body_models / "smpl" / target)
    link = body_models / "skel"
    if link.is_symlink() or link.exists():
        if link.is_symlink() or link.is_file():
            link.unlink()
        else:
            die(f"{link} is a real folder; remove it and re-run.")
    # Relative link that stays inside reference/, so it resolves in the container too.
    link.symlink_to(Path("..", "..", "..", "SKEL", "models", SKEL_MODEL_DIRNAME))
    info(f"  linked {link.relative_to(ROOT)} -> {os.readlink(link)}")


def install(args: argparse.Namespace, found: dict[str, Path] | None = None) -> None:
    if not SKEL_DIR.is_dir():
        die("reference/SKEL is missing. Run 'fetch-code' first.")
    found = discover() if found is None else found
    smpl = Path(args.smpl).expanduser() if args.smpl else found.get("smpl")
    skel = Path(args.skel).expanduser() if args.skel else found.get("skel")
    hit = Path(args.hit_pretrained).expanduser() if args.hit_pretrained else found.get("hit")
    if not (smpl or skel or hit):
        info("[install] no SMPL, SKEL or HIT download found in assets/; nothing to install")
    stack: list = []
    try:
        if smpl:
            install_smpl(smpl, stack)
        if skel:
            install_skel(skel, stack)
        if hit:
            install_hit(hit, stack)
        link_smpl_fitting_models()
        write_smpl_faces()
    finally:
        for tmp in stack:
            tmp.cleanup()


# --------------------------------------------------------------------------
# discover: find the downloads in assets/ by their content
# --------------------------------------------------------------------------
def entry_names(entry: Path) -> set[str]:
    """Relative paths (with trailing '/' for folders) inside a folder or zip."""
    names: set[str] = set()
    if entry.is_dir():
        for p in entry.rglob("*"):
            rel = p.relative_to(entry).as_posix()
            names.add(rel + "/" if p.is_dir() else rel)
    elif entry.is_file() and zipfile.is_zipfile(entry):
        with zipfile.ZipFile(entry) as archive:
            for name in archive.namelist():
                names.add(name)
                parts = name.rstrip("/").split("/")
                for i in range(1, len(parts)):
                    names.add("/".join(parts[:i]) + "/")
    return {n for n in names if "__MACOSX" not in n}


def has(names: set[str], suffix: str) -> bool:
    return any(n == suffix or n.endswith("/" + suffix) for n in names)


def soma_folder(entry: Path) -> Path | None:
    """The SKIM subject-S1 folder: the entry itself, or S1/ inside an unpacked
    SKIM dataset (directly or one folder further down)."""
    if not entry.is_dir():
        return None
    candidates = [entry, entry / SOMA_SUBJECT] + sorted(entry.glob(f"*/{SOMA_SUBJECT}"))
    for folder in candidates:
        if folder.is_dir() and all((folder / rel).is_file() for rel in SOMA_MARKERS):
            return folder
    return None


def classify(entry: Path) -> str | None:
    # First, so that a large unpacked SKIM dataset is not listed file by file.
    if soma_folder(entry):
        return "soma"
    names = entry_names(entry)
    if has(names, SMPL_GENDERS["SMPL_FEMALE.pkl"]) or has(names, "SMPL_FEMALE.pkl"):
        return "smpl"
    if has(names, SKEL_MODEL_DIRNAME + "/") or has(names, "skel_male.pkl"):
        return "skel"
    if has(names, "hit_male/") and has(names, "hit_female/"):
        return "hit"
    if entry.is_dir() and all((entry / rel).is_file() for rel in SAM3D_REQUIRED):
        return "sam3d"
    return None


def soma_archive_members(entry: Path) -> dict[str, str] | None:
    """For a SKIM zip or tar: map the archive member names of subject S1 that
    the SOMA model uses to their path inside the S1 folder."""
    if not entry.is_file():
        return None
    if zipfile.is_zipfile(entry):
        with zipfile.ZipFile(entry) as archive:
            names = archive.namelist()
    elif tarfile.is_tarfile(entry):
        with tarfile.open(entry) as archive:
            names = [m.name for m in archive.getmembers() if m.isfile()]
    else:
        return None
    anchor = f"{SOMA_SUBJECT}/{SOMA_MARKERS[0]}"
    prefixes = [n[: -len(SOMA_MARKERS[0])] for n in names if n == anchor or n.endswith("/" + anchor)]
    if len(prefixes) != 1:
        return None
    prefix = prefixes[0]
    members: dict[str, str] = {}
    for name in names:
        if not name.startswith(prefix) or name.endswith("/"):
            continue
        rel = name[len(prefix):]
        if ".." in rel.split("/"):
            continue
        if rel in SOMA_REQUIRED or rel.startswith("layers/tpose/"):
            members[name] = rel
    if not all(rel in members.values() for rel in SOMA_MARKERS):
        return None
    return members


def unpack_soma_archive(found: dict[str, Path]) -> None:
    """A zipped or tarred SKIM download in assets/: copy the subject-S1 files
    SOMA uses into assets/soma_s1/. The rest of the dataset is not needed."""
    if "soma" in found:
        return
    for entry in sorted(ASSETS.iterdir()):
        members = soma_archive_members(entry)
        if not members:
            continue
        target = ROOT / DEFAULT_SOMA_DIR
        info(f"  unpacking SOMA subject {SOMA_SUBJECT} from {entry.name} -> {target.relative_to(ROOT)}")
        tmp = target.with_name(target.name + ".partial")
        shutil.rmtree(tmp, ignore_errors=True)
        if zipfile.is_zipfile(entry):
            with zipfile.ZipFile(entry) as archive:
                for name, rel in members.items():
                    (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(name) as src, open(tmp / rel, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        else:
            with tarfile.open(entry) as archive:
                for member in archive.getmembers():
                    rel = members.get(member.name)
                    src = archive.extractfile(member) if rel and member.isfile() else None
                    if src is None:
                        continue
                    (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
                    with src, open(tmp / rel, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        if not target.exists():
            tmp.rename(target)
        else:
            # Keep what is already there (e.g. the modified skin layer added by hand).
            for src in sorted(p for p in tmp.rglob("*") if p.is_file()):
                dst = target / src.relative_to(tmp)
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    src.rename(dst)
            shutil.rmtree(tmp)
        found["soma"] = target
        return


def gather_loose_sam3d_files() -> None:
    """Files of the SAM 3D Body download put directly into assets/: move them
    into assets/sam-3d-body-dinov3/, where the picture service expects them."""
    target = ROOT / DEFAULT_SAM3D_DIR
    # mhr_model.pt belongs in an assets/ subfolder; accept it without that folder too.
    flat_mhr = target / "mhr_model.pt"
    if flat_mhr.is_file() and not (target / "assets" / "mhr_model.pt").exists():
        (target / "assets").mkdir(exist_ok=True)
        flat_mhr.rename(target / "assets" / "mhr_model.pt")
        info(f"  moved {flat_mhr.relative_to(ROOT)} -> {(target / 'assets' / 'mhr_model.pt').relative_to(ROOT)}")
    loose = [ASSETS / name for name in ("model.ckpt", "model_config.yaml", "mhr_model.pt", "LICENSE")]
    loose += [ASSETS / "assets" / "mhr_model.pt"]
    if not any(p.is_file() for p in loose[:3] + loose[4:]):
        return
    for src in loose:
        if not src.is_file():
            continue
        dst = target / ("assets/mhr_model.pt" if src.name == "mhr_model.pt" else src.name)
        if dst.exists():
            die(f"{src.relative_to(ROOT)} and {dst.relative_to(ROOT)} both exist; remove one.")
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
        info(f"  moved {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}")
    # The rest of a Hugging Face download: its model card (which replaced this
    # folder's own README.md), .gitattributes and the hf download cache.
    card = ASSETS / "README.md"
    if card.is_file() and not card.read_text(encoding="utf-8", errors="replace").startswith("# assets/"):
        card.rename(target / "README.md")
        restored = subprocess.run(["git", "-C", str(ROOT), "checkout", "--", "assets/README.md"],
                                  capture_output=True).returncode == 0
        info("  moved the SAM 3D Body model card out of assets/README.md"
             + (" and restored the original" if restored else ""))
    for name in (".gitattributes", ".cache"):
        src = ASSETS / name
        if src.exists() and not (target / name).exists():
            src.rename(target / name)
    leftover = ASSETS / "assets"
    if leftover.is_dir() and not any(leftover.iterdir()):
        leftover.rmdir()


def discover() -> dict[str, Path]:
    """Map 'smpl', 'skel', 'hit', 'sam3d', 'soma' to what was found in assets/."""
    found: dict[str, Path] = {}
    if not ASSETS.is_dir():
        return found
    gather_loose_sam3d_files()
    for entry in sorted(ASSETS.iterdir()):
        if entry.name.startswith(".") or entry.name == "README.md":
            continue
        kind = classify(entry)
        if kind is None:
            continue
        if kind in found:
            die(f"assets/ contains two {kind} downloads: {found[kind].name} and {entry.name}. "
                "Remove one.")
        found[kind] = soma_folder(entry) if kind == "soma" else entry
    unpack_soma_archive(found)
    return found


# --------------------------------------------------------------------------
# configure: write .env (GPU or CPU)
# --------------------------------------------------------------------------
def read_env() -> dict[str, str]:
    values: dict[str, str] = {}
    if ENV_FILE.is_file():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def env_path(key: str, default: str) -> Path:
    value = os.environ.get(key) or read_env().get(key) or default
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def set_env(updates: dict[str, str]) -> None:
    """Set keys in .env, keeping every other line (comments included)."""
    if not ENV_FILE.exists():
        shutil.copyfile(ENV_EXAMPLE, ENV_FILE)
        info("  created .env from .env.example")
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines()
    pending = dict(updates)
    for i, line in enumerate(lines):
        key = line.split("=", 1)[0].strip()
        if "=" in line and not line.lstrip().startswith("#") and key in pending:
            lines[i] = f"{key}={pending.pop(key)}"
    lines += [f"{key}={value}" for key, value in pending.items()]
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for key, value in updates.items():
        info(f"  {key}={value}")


def gpu_available() -> bool:
    """An NVIDIA GPU that Docker containers can use."""
    if shutil.which("nvidia-smi") is None or shutil.which("docker") is None:
        return False
    smi = subprocess.run(["nvidia-smi", "-L"], text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
    if smi.returncode != 0 or "GPU" not in smi.stdout:
        return False
    docker = subprocess.run(["docker", "info", "--format", "{{json .Runtimes}}"], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return "nvidia" in docker.stdout


def as_env_value(path: Path) -> str:
    try:
        return "./" + path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def configure(args: argparse.Namespace, found: dict[str, Path] | None = None) -> None:
    found = discover() if found is None else found
    info("[.env]")
    updates: dict[str, str] = {}

    if "soma" in found:
        updates["SOMA_S1_HOST_DIR"] = as_env_value(found["soma"])
    if "sam3d" in found:
        updates["SAM3D_CHECKPOINT_HOST_DIR"] = as_env_value(found["sam3d"])

    if args.gpu == "auto":
        use_gpu = gpu_available()
    else:
        use_gpu = args.gpu == "yes"
    updates["COMPOSE_FILE"] = (
        "docker-compose.yml:docker-compose.gpu.yml" if use_gpu else "docker-compose.yml"
    )

    # The page offers only the Picture modes, so the picture service always runs.
    # Without a GPU or checkpoint it starts anyway and the page says what is missing.
    updates["COMPOSE_PROFILES"] = "server,picture"

    set_env(updates)
    info("  GPU: " + ("yes, jobs run on the NVIDIA GPU" if use_gpu
                       else "NO: the Picture modes need an NVIDIA GPU (SAM 3D Body runs only on CUDA)"))


# --------------------------------------------------------------------------
# check
# --------------------------------------------------------------------------
def soma_dir() -> Path:
    return env_path("SOMA_S1_HOST_DIR", DEFAULT_SOMA_DIR)


def sam3d_dir() -> Path:
    return env_path("SAM3D_CHECKPOINT_HOST_DIR", DEFAULT_SAM3D_DIR)


class Report:
    def __init__(self, strict: bool, hashes: bool) -> None:
        self.strict, self.hashes = strict, hashes
        self.errors = self.warnings = 0

    def line(self, status: str, label: str, detail: str = "") -> None:
        print(f"  [{status:<4}] {label}" + (f"  ({detail})" if detail else ""))

    def error(self, label: str, detail: str) -> None:
        self.errors += 1
        self.line("FAIL", label, detail)

    def warn(self, label: str, detail: str) -> None:
        if self.strict:
            self.error(label, detail)
        else:
            self.warnings += 1
            self.line("WARN", label, detail)

    def file(self, path: Path, label: str, key: str | None = None) -> None:
        state = probe(path)
        if state == "denied" or (state == "file" and not os.access(path, os.R_OK)):
            self.warn(label, "not readable by this user, so not verified; Docker may still read it")
            return
        if state != "file":
            self.error(label, f"missing: {path}")
            return
        if is_lfs_pointer(path):
            self.error(label, "placeholder of an incomplete download (Git LFS pointer), not the real file: download it again")
            return
        if key and self.hashes:
            if sha256(path) != KNOWN_SHA256[key]:
                self.warn(label, "differs from the validated file (other release?)")
                return
        self.line("ok", label)


def check(args: argparse.Namespace) -> int:
    rep = Report(strict=args.strict, hashes=not args.no_hash)

    print("Third-party code")
    for name, spec in REPOS.items():
        dest: Path = spec["dest"]
        if not dest.is_dir():
            rep.error(f"reference/{name}", "missing, run 'fetch-code'")
            continue
        if (dest / ".git").exists() and shutil.which("git"):
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=dest, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout.strip()
            if head != spec["commit"]:
                rep.warn(f"reference/{name}", f"at {head[:7] or '?'}, validated with {spec['commit'][:7]}")
                continue
            if spec["patch"] is not None:
                applied = subprocess.run(
                    ["git", "apply", "--reverse", "--check", str(spec["patch"])],
                    cwd=dest, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                ).returncode == 0
                if not applied:
                    rep.error(f"reference/{name}", f"{spec['patch'].name} not applied, run 'fetch-code'")
                    continue
            rep.line("ok", f"reference/{name}", f"@ {spec['commit'][:7]}")
        else:
            rep.line("ok", f"reference/{name}", "present (not a git checkout, version not verified)")

    chamfer = SMPL_FITTING_DIR / "pyTorchChamferDistance" / "chamfer_distance"
    if chamfer.is_dir():
        rep.line("ok", "SMPL-Fitting/pyTorchChamferDistance")
    else:
        rep.error("SMPL-Fitting/pyTorchChamferDistance", "submodule missing, run 'fetch-code' (needed on GPU)")

    print("SMPL (smpl.is.tue.mpg.de, SMPL_python_v.1.1.0.zip)")
    for target in SMPL_GENDERS:
        rep.file(SKEL_DIR / "models" / "smpl" / target, f"SKEL/models/smpl/{target}", target)
        rep.file(SMPL_FITTING_DIR / "data" / "body_models" / "smpl" / target,
                 f"SMPL-Fitting/data/body_models/smpl/{target}", target)
    rep.file(SMPL_FACES, "data/resources/smpl_faces.npy (written by 'install')", "smpl_faces.npy")

    print("SKEL models (skel.is.tue.mpg.de, skel_models_v1.1.zip)")
    for name in ("skel_male.pkl", "skel_female.pkl"):
        rep.file(SKEL_DIR / "models" / SKEL_MODEL_DIRNAME / name, f"SKEL/models/{SKEL_MODEL_DIRNAME}/{name}", name)
    link = SMPL_FITTING_DIR / "data" / "body_models" / "skel"
    if (link / "skel_male.pkl").is_file():
        rep.line("ok", "SMPL-Fitting/data/body_models/skel")
    else:
        rep.error("SMPL-Fitting/data/body_models/skel", "missing or broken link, run 'install'")

    print("HIT pretrained models (hit.is.tue.mpg.de)")
    for gender in HIT_GENDERS:
        folder = HIT_DIR / "pretrained" / gender
        cfg_key = f"{gender}/config.yaml"
        rep.file(folder / "config.yaml", f"HIT/pretrained/{cfg_key}", cfg_key)
        ckpts = sorted((folder / "ckpts").glob("*.ckpt")) if (folder / "ckpts").is_dir() else []
        if not ckpts:
            rep.error(f"HIT/pretrained/{gender}/ckpts/*.ckpt", "missing")
        for ckpt in ckpts:
            key = f"{gender}/ckpts/{ckpt.name}"
            rep.file(ckpt, f"HIT/pretrained/{key}", key if key in KNOWN_SHA256 else None)
            if key not in KNOWN_SHA256:
                rep.warn(f"HIT/pretrained/{key}", "not the validated checkpoint file name")

    print("Repository resources")
    rep.file(HIT_DIR / "hit" / "assets" / "v2p.pkl", "HIT/hit/assets/v2p.pkl")
    rep.file(REFERENCE / "data" / "resources" / "unscaled_generic.osim", "data/resources/unscaled_generic.osim")

    soma = soma_dir()
    print(f"SOMA S1 anatomy from SKIM (SOMA_S1_HOST_DIR = {soma}); optional, only for the SOMA tissue model")
    soma_state = probe(soma)
    if soma_state == "denied":
        rep.warn(str(soma), "not readable by this user, so not verified; Docker may still read it")
    elif not any(probe(soma / rel) in ("file", "denied") for rel in SOMA_REQUIRED):
        # Also an empty folder: Docker creates it when the download is not there.
        rep.warn(str(soma), "not installed: only SOMA jobs will fail; the worker, HIT and no-tissue jobs do not need it")
    else:
        for rel in SOMA_REQUIRED:
            if rel == SOMA_MODIFIED_SKIN and probe(soma / rel) == "missing":
                rep.warn(rel, "not part of the SKIM download: SOMA jobs will fail without it, "
                              "see docs/EXTERNAL_ASSETS.md#soma-s1")
            elif probe(soma / rel) == "missing" or is_lfs_pointer(soma / rel):
                rep.warn(rel, "missing or incomplete: only SOMA jobs will fail")
            else:
                rep.file(soma / rel, rel, f"soma/{rel}")

    sam3d = sam3d_dir()
    print(f"SAM 3D Body checkpoint (SAM3D_CHECKPOINT_HOST_DIR = {sam3d}); required")
    if probe(sam3d) != "dir":
        rep.error(str(sam3d), "missing: no job can run without it, see docs/SETUP.md")
    else:
        for rel in SAM3D_REQUIRED:
            if not (sam3d / rel).is_file():
                rep.error(rel, "missing: the SAM 3D Body download is incomplete")
            else:
                rep.file(sam3d / rel, rel)

    print("NVIDIA GPU; required (SAM 3D Body runs only on CUDA)")
    if "docker-compose.gpu.yml" in read_env().get("COMPOSE_FILE", ""):
        rep.line("ok", "GPU enabled in .env (COMPOSE_FILE)")
    else:
        rep.error("COMPOSE_FILE in .env", "GPU not enabled: run 'configure' on a host with an NVIDIA GPU, or '--gpu yes'")

    print()
    if rep.errors:
        print(f"{rep.errors} problem(s), {rep.warnings} warning(s). The worker will not start or jobs will fail.")
        return 1
    print(f"All required assets present ({rep.warnings} warning(s)).")
    if ENV_FILE.is_file():
        env = read_env()
        print(f"Docker: COMPOSE_FILE={env.get('COMPOSE_FILE', '?')}  "
              f"COMPOSE_PROFILES={env.get('COMPOSE_PROFILES', '?')}")
        print("Next: docker compose up -d --build   (then open http://localhost:8080)")
    else:
        print("No .env yet: run 'python3 scripts/setup.py configure'.")
    return 0


# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")

    def add_install_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--smpl", help="SMPL_python_v.1.1.0.zip, or a folder with the SMPL .pkl files "
                                      "(default: found in assets/)")
        p.add_argument("--skel", help="skel_models_v1.1.zip, or the skel_models_v1.1 folder "
                                      "(default: found in assets/)")
        p.add_argument("--hit-pretrained", help="folder (or .zip) containing hit_male/ and hit_female/ "
                                                "(default: found in assets/)")

    def add_configure_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--gpu", choices=("auto", "yes", "no"), default="auto",
                       help="use the NVIDIA GPU (default: auto-detect)")

    def add_check_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--strict", action="store_true", help="treat warnings (e.g. checksum differences) as errors")
        p.add_argument("--no-hash", action="store_true", help="skip SHA-256 comparison (faster)")

    sub.add_parser("fetch-code", help="clone SKEL and SMPL-Fitting at the pinned commits")
    add_install_args(sub.add_parser("install", help="copy downloaded model files into place"))
    add_configure_args(sub.add_parser("configure", help="write .env: GPU or CPU"))
    add_check_args(sub.add_parser("check", help="verify that everything is in place"))

    # No command: everything. The same options are accepted at the top level.
    add_install_args(parser)
    add_configure_args(parser)
    add_check_args(parser)

    args = parser.parse_args()
    if args.command == "fetch-code":
        fetch_code(args)
    elif args.command == "install":
        install(args)
    elif args.command == "configure":
        configure(args)
    elif args.command == "check":
        sys.exit(check(args))
    else:
        found = discover()
        info("Found in assets/: " + (", ".join(f"{k} = {v.name}" for k, v in found.items()) or "nothing"))
        fetch_code(args)
        install(args, found)
        configure(args, found)
        print()
        sys.exit(check(args))


if __name__ == "__main__":
    main()
