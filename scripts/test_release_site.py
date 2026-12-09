"""End-to-end tests for the release command; use temporary repositories only."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path("generating_walking_bass")
BASE_LINK = "https://github.com/stroxler/music-tools/blob/main/generating_walking_bass/walking_bass/train.py"


def git(cwd, *args):
    return subprocess.check_output(["git", "-C", cwd, *args], text=True, stderr=subprocess.PIPE).strip()


class ReleaseSiteTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.trunk = Path(temp.name) / "trunk"
        self.pages = Path(temp.name) / "pages"
        self.trunk.mkdir()
        git(self.trunk, "init", "--initial-branch=main")
        git(self.trunk, "config", "user.name", "Release Test")
        git(self.trunk, "config", "user.email", "test@example.invalid")
        git(self.trunk, "config", "commit.gpgsign", "false")
        self.put(self.trunk, "scripts/release-site.py", (ROOT / "scripts/release-site.py").read_text())
        self.put(self.trunk, PROJECT / "site/index.html", f'<a href="{BASE_LINK}">v1</a>')
        self.put(self.trunk, PROJECT / "site/old.css", "old asset")
        self.put(self.trunk, PROJECT / "viewer/index.html", "player")
        self.put(self.trunk, PROJECT / "viewer/demo-data.js", BASE_LINK)
        self.put(self.trunk, PROJECT / "corpus.json", "do not publish")
        self.v1 = self.commit_trunk("first version")
        git(self.trunk, "tag", "v1", self.v1)
        self.put(self.trunk, "pages/index.html", (ROOT / "pages/index.html").read_text())
        self.commit_trunk("Add the Pages hub after v1")
        git(self.trunk, "worktree", "add", "--orphan", "-b", "gh-pages", self.pages)

    @staticmethod
    def put(root, path, text):
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")

    def commit_trunk(self, message):
        git(self.trunk, "add", "-A")
        git(self.trunk, "commit", "-m", message)
        commit = git(self.trunk, "rev-parse", "HEAD")
        git(self.trunk, "update-ref", "refs/remotes/origin/main", commit)
        return commit

    def release(self, version="origin/main", pages=None):
        return subprocess.run(
            [sys.executable, self.trunk / "scripts/release-site.py", "generating-walking-bass", version, pages or self.pages],
            cwd=self.trunk, capture_output=True, text=True, check=False,
        )

    def assert_released(self, version, commit, page_text):
        result = self.release(version)
        self.assertEqual(result.returncode, 0, result.stderr)
        demo = self.pages / "generating-walking-bass"
        self.assertIn("site/index.html", (demo / "index.html").read_text())
        self.assertEqual(json.loads((demo / "release.json").read_text()), {"source_commit": commit})
        self.assertIn(page_text, (demo / "site/index.html").read_text())
        self.assertIn(f"/blob/{commit}/", (demo / "site/index.html").read_text())
        self.assertIn(f"/blob/{commit}/", (demo / "viewer/demo-data.js").read_text())
        return demo

    def test_first_release_uses_committed_snapshot_and_bootstraps_hub(self):
        self.put(self.trunk, PROJECT / "site/index.html", "dirty build")
        self.put(self.trunk, PROJECT / "viewer/local.txt", "untracked asset")
        self.put(self.trunk, "pages/index.html", "dirty hub")
        demo = self.assert_released("v1", self.v1, "v1")
        self.assertFalse((demo / "viewer/local.txt").exists())
        self.assertFalse((demo / "corpus.json").exists())
        self.assertFalse((demo / "site/corpus.json").exists())
        self.assertIn('href="generating-walking-bass/"', (self.pages / "index.html").read_text())
        self.assertTrue((self.pages / ".nojekyll").exists())
        self.assertIn("A  generating-walking-bass/site/index.html", git(self.pages, "status", "--short"))
        self.assertNotEqual(subprocess.run(["git", "-C", self.pages, "rev-parse", "--verify", "HEAD"], capture_output=True).returncode, 0)

    def test_update_and_rollback_leave_sibling_tools_and_hub_alone(self):
        self.assert_released("v1", self.v1, "v1")
        self.put(self.pages, "index.html", "custom hub")
        self.put(self.pages, "tuner/index.html", "another tool")
        git(self.pages, "add", "-A")
        git(self.pages, "commit", "-m", "Publish v1 with another tool")
        self.put(self.trunk, PROJECT / "site/index.html", f'<a href="{BASE_LINK}">v2</a>')
        (self.trunk / PROJECT / "site/old.css").unlink()
        v2 = self.commit_trunk("second version")
        demo = self.assert_released("origin/main", v2, "v2")
        self.assertFalse((demo / "site/old.css").exists())
        git(self.pages, "commit", "-m", "Publish v2")
        self.assert_released("v1", self.v1, "v1")
        self.assertTrue((demo / "site/old.css").is_file())
        self.assertEqual((self.pages / "tuner/index.html").read_text(), "another tool")
        self.assertEqual((self.pages / "index.html").read_text(), "custom hub")

    def test_refuses_wrong_worktree_dirty_pages_and_unmerged_source(self):
        result = self.release(pages=self.trunk)
        self.assertIn("checked out on gh-pages", result.stderr)
        self.put(self.pages, "index.html", "uncommitted notes")
        result = self.release()
        self.assertIn("worktree is dirty", result.stderr)
        self.assertEqual((self.pages / "index.html").read_text(), "uncommitted notes")
        (self.pages / "index.html").unlink()
        git(self.trunk, "commit", "--allow-empty", "-m", "Local only")
        result = self.release("HEAD")
        self.assertIn("commit on origin/main", result.stderr)
        self.assertFalse((self.pages / "generating-walking-bass").exists())

    def test_incomplete_snapshot_never_replaces_existing_release(self):
        demo = self.assert_released("v1", self.v1, "v1")
        git(self.pages, "commit", "-m", "Publish v1")
        (self.trunk / PROJECT / "viewer/demo-data.js").unlink()
        self.commit_trunk("Remove a required file")
        result = self.release()
        self.assertIn("does not contain a complete", result.stderr)
        self.assertIn("v1", (demo / "site/index.html").read_text())
        self.assertEqual(git(self.pages, "status", "--porcelain"), "")


if __name__ == "__main__":
    unittest.main()
