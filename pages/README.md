# Publishing Music Tools

`main` is the source of truth. The `gh-pages` branch is only a published snapshot: merging to `main` **does not deploy**. The landing page at `https://stroxler.github.io/music-tools/` is a hub; Walking Bass Lab lives under `/music-tools/generating-walking-bass/`. Other tools can have their own sibling directories and interfaces.

## One-time setup

From the main checkout, fetch the latest `main` and create a separate Pages worktree (Git 2.42 or later):

```sh
git fetch origin
git worktree add --orphan -b gh-pages ../music-tools-pages
```

If the remote already has a `gh-pages` branch and you don't have a local one, use `git worktree add -b gh-pages ../music-tools-pages origin/gh-pages` instead. Reuse the worktree for later releases.

After the first push of `gh-pages`, set **Settings → Pages → Deploy from a branch → `gh-pages` → `/ (root)`** once. No workflow watches or publishes `main`.

## Release a version

Finish the changes in `main`, including any refreshed static HTML or demo data. Fetch `main`, then run from the main checkout with Python 3.12 or later (no packages required):

```sh
git fetch origin
python3 scripts/release-site.py generating-walking-bass origin/main ../music-tools-pages
git -C ../music-tools-pages diff --cached --stat
```

Use a tag or commit on `origin/main` instead of `origin/main` to release or roll back to that exact version. The script archives the **committed** `site/` and `viewer/` directories together, preserving their relative paths. It records the source SHA in `generating-walking-bass/release.json` and pins the demo's code links to that SHA. It never builds or reads the working copy of the demo. Checkpoints, training datasets, and uncommitted files aren't copied.

The script replaces only `generating-walking-bass/` and stages the result. The first run also installs the hub and `.nojekyll` if absent; it never overwrites a hub or touches any sibling tool. Review the staged files and open `../music-tools-pages/generating-walking-bass/site/index.html` in a browser. Publish explicitly when ready:

```sh
git -C ../music-tools-pages commit -m 'Release Walking Bass Lab'
git -C ../music-tools-pages push origin HEAD:refs/heads/gh-pages
```
