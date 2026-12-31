"""Compare 8,364,032 Sharpen decisions on the CPU. Use only trusted revisions."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("crates/lodlets/src")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def compile_rust(*args):
    subprocess.run(["rustc", "--edition=2024", "-O", *args], check=True)


def build(folder, name, revision):
    commit = None
    if revision is not None:
        try:
            ref = git(
                "rev-parse", "--verify", "--quiet", "--end-of-options", revision + "^{commit}"
            )
        except subprocess.CalledProcessError:
            sys.exit(f"Cannot resolve {name} revision {revision!r} to a local commit.")
        commit = ref.decode().strip()
    print(f"{name}  {commit or 'working tree'}", flush=True)
    src = folder / name
    src.mkdir()
    for file in ("budget.rs", "quality.rs"):
        path = SOURCE / file
        if commit:
            data = git("cat-file", "blob", f"{commit}:{path.as_posix()}")
        else:
            data = (ROOT / path).read_bytes()
        (src / file).write_bytes(data)
    (src / "lib.rs").write_text(
        "pub mod quality; pub use quality::ViewQuality; pub mod budget;\n"
    )
    compile_rust(
        "--crate-type=rlib", "--crate-name", name, src / "lib.rs", "--out-dir", folder
    )
    return (src / "budget.rs").read_bytes()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Reproduce the refactor with python3 tools/quality/%(prog)s 09f79e8 e466eb7",
    )
    parser.add_argument("baseline", help="Git revision to compare against, such as HEAD")
    parser.add_argument(
        "candidate", nargs="?", help="Git revision to test (defaults to the working tree)"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="lodlets-sharpen-") as tmp:
        folder = Path(tmp)
        baseline = build(folder, "baseline", args.baseline)
        candidate = build(folder, "candidate", args.candidate)
        if baseline == candidate:
            print("Both inputs contain identical budget.rs files.", file=sys.stderr)
        exe = folder / "compare_sharpen"
        compile_rust(
            Path(__file__).resolve().with_suffix(".rs"),
            "--extern", f"baseline={folder / 'libbaseline.rlib'}",
            "--extern", f"candidate={folder / 'libcandidate.rlib'}",
            "-o", exe,
        )
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except OSError as error:
        sys.exit(str(error))
