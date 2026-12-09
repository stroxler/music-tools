#!/usr/bin/env python3
"""Stage a committed demo snapshot in a local GitHub Pages worktree."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

REPO = Path(__file__).resolve().parents[1]
PAGES_BRANCH = "gh-pages"
TRUNK = "refs/remotes/origin/main"
DEMOS = {"generating-walking-bass": "generating_walking_bass"}
GITHUB = "https://github.com/stroxler/music-tools/blob"


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(("git", "-C", repo, *args), text=True).strip()


def check_worktree(pages: Path, slug: str) -> None:
    if Path(git(pages, "rev-parse", "--show-toplevel")).resolve() != pages:
        raise ValueError("Pass the root of the Pages worktree, not a subdirectory.")
    common = ("rev-parse", "--path-format=absolute", "--git-common-dir")
    if Path(git(pages, *common)).resolve() != Path(git(REPO, *common)).resolve():
        raise ValueError("The Pages worktree must belong to this repository.")
    if git(pages, "branch", "--show-current") != PAGES_BRANCH:
        raise ValueError(f"The destination must be checked out on {PAGES_BRANCH}.")
    if git(pages, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("The Pages worktree is dirty. Commit or remove its changes first.")
    if git(pages, "ls-files", "--others", "--ignored", "--exclude-standard", "--", slug):
        raise ValueError(f"Remove or move the ignored files in {slug}/ before replacing it.")
    for name, is_expected_type in ((slug, Path.is_dir), ("index.html", Path.is_file), (".nojekyll", Path.is_file)):
        path = pages / name
        if path.is_symlink() or (path.exists() and not is_expected_type(path)):
            raise ValueError(f"Unexpected destination: {path}")


def source_commit(revision: str) -> str:
    commit = git(REPO, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}")
    ancestry = subprocess.run(("git", "-C", REPO, "merge-base", "--is-ancestor", commit, TRUNK), check=False)
    if ancestry.returncode != 0:
        raise ValueError("The source must be a commit on origin/main. Fetch main before releasing.")
    return commit


def prepare_snapshot(tmp: Path, slug: str, commit: str) -> Path:
    project = DEMOS[slug]
    archive = subprocess.check_output((
        "git", "-C", REPO, "archive", "--format=tar", commit, "--",
        f"{project}/site", f"{project}/viewer",
    ))
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        tar.extractall(tmp, filter="data")
    snapshot = tmp / project
    required = ("site/index.html", "viewer/index.html", "viewer/demo-data.js")
    if not all((snapshot / file).is_file() for file in required):
        raise ValueError("This commit does not contain a complete checked-in demo snapshot.")

    # Keep project code links pointing at the exact source of this release.
    for file in ("site/index.html", "viewer/demo-data.js"):
        path = snapshot / file
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace(f"{GITHUB}/main/{project}/", f"{GITHUB}/{commit}/{project}/"), encoding="utf-8")
    (snapshot / "release.json").write_text(json.dumps({"source_commit": commit}, indent=2) + "\n", encoding="utf-8")
    (snapshot / "index.html").write_text(
        '<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n<title>Walking Bass Lab</title>\n'
        '<meta http-equiv="refresh" content="0; url=site/index.html">\n'
        '<p><a href="site/index.html">Open Walking Bass Lab</a></p>\n</html>\n',
        encoding="utf-8",
    )
    return snapshot


def release(slug: str, revision: str, pages: Path) -> str:
    check_worktree(pages, slug)
    commit = source_commit(revision)
    target = pages / slug
    hub = pages / "index.html"
    # A first release may target a revision older than the hub. Bootstrap the
    # hub from committed trunk, never from the worktree or the old release ref.
    hub_contents = None if hub.exists() else subprocess.check_output((
        "git", "-C", REPO, "show", f"{TRUNK}:pages/index.html",
    ))
    # Build the whole snapshot before touching the release directory. Moving the
    # old directory out removes obsolete files without touching any sibling demos.
    with tempfile.TemporaryDirectory(prefix=".release-", dir=pages) as folder:
        tmp = Path(folder)
        snapshot = prepare_snapshot(tmp, slug, commit)
        previous = tmp / "previous"
        if target.exists():
            target.rename(previous)
        try:
            snapshot.rename(target)
        except OSError:
            if previous.exists():
                previous.rename(target)
            raise
    stage = [slug]
    if hub_contents is not None:
        hub.write_bytes(hub_contents)
        stage.append("index.html")
    if not (pages / ".nojekyll").exists():
        (pages / ".nojekyll").touch()
        stage.append(".nojekyll")
    git(pages, "add", "-A", "--", *stage)
    return commit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", choices=DEMOS)
    parser.add_argument("revision", help="origin/main, a tag, or a commit already on origin/main")
    parser.add_argument("pages_worktree", type=Path, help="root of a local gh-pages worktree")
    args = parser.parse_args()
    pages = args.pages_worktree.resolve()
    try:
        commit = release(args.demo, args.revision, pages)
    except (ValueError, OSError, subprocess.CalledProcessError, tarfile.TarError) as error:
        parser.exit(1, f"release-site: {error}\n")
    print(f"Staged {args.demo} from {commit} in {pages}. Nothing was committed or pushed.")


if __name__ == "__main__":
    main()
