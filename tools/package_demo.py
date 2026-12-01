"""Bundle the built Dispatch Room frontend and its CPU inference service."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("__init__", "dispatch", "env", "evaluate", "layout", "motion", "planners", "policy",
           "replay", "service", "supervision")
CHECKPOINT = "results/arrival-curriculum-v1/constant-23/policy.npz"


def package(output):
    dist = ROOT / "web/dist"
    if not (dist / "index.html").is_file():
        raise SystemExit("Build the web application first with npm --prefix web run build")
    files = {name: ROOT / name for name in ("LICENSE", "requirements.txt", CHECKPOINT)}
    for name in MODULES:
        path = f"warehouse/{name}.py"
        files[path] = ROOT / path
    for path in sorted(dist.rglob("*")):
        if path.is_file():
            files[path.relative_to(ROOT).as_posix()] = path
    for dependency in ("react", "react-dom", "scheduler"):
        files[f"licenses/{dependency}.txt"] = ROOT / "web/node_modules" / dependency / "LICENSE"
    files["licenses/vite.md"] = ROOT / "web/node_modules/vite/LICENSE.md"
    files["README.md"] = ROOT / "docs/demo-download.md"
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    package(parser.parse_args().output)
