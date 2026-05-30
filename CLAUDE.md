# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

This is a **content repository**, not an application. It holds the "AI Engineering from Scratch" curriculum: 20 phases of self-contained lessons. Most "code" here is lesson material meant to be read and run individually, not a deployable system. There is no build step for the lessons themselves; the build tooling exists only to validate structure and generate the website + a catalog.

Three things consume the lesson tree, so structural conventions are load-bearing:
1. **`scripts/`** — Python validators (stdlib-only) that enforce per-lesson invariants in CI.
2. **`site/build.js`** — parses `README.md`, `ROADMAP.md`, and `glossary/terms.md` into `site/data.js` for the website.
3. **`.claude/skills/`** — the `/find-your-level` and `/check-understanding` skills read `docs/en.md` and `quiz.json` files directly.

## Repository layout

```
phases/<NN>-<phase-slug>/<MM>-<lesson-slug>/
├── code/        runnable implementations (Python, TypeScript, Rust, Julia) — at least one file required
├── notebook/    optional Jupyter notebook
├── docs/
│   └── en.md    lesson narrative (required; other langs: zh.md, ja.md, es.md, ...)
├── outputs/     reusable artifacts: {skill,prompt,agent}-*.md with YAML frontmatter
└── quiz.json    optional; consumed by /check-understanding
```

Both directory levels must match `NN-slug` (two digits, lowercase kebab slug). `outputs/` at the repo root is a top-level index of the per-lesson outputs.

## Commands

All validators are Python 3.10+ stdlib-only (3.12 in CI). Run from the repo root.

```bash
# Structural invariant checks across all lessons (the main CI gate)
python3 scripts/audit_lessons.py                 # all phases
python3 scripts/audit_lessons.py --phase 14      # one phase
python3 scripts/audit_lessons.py --strict        # exit 1 on issues
python3 scripts/audit_lessons.py --json

# Smoke-check lesson Python (byte-compile only by default — does NOT execute)
python3 scripts/lesson_run.py                    # syntax check, full curriculum
python3 scripts/lesson_run.py --phase 14
python3 scripts/lesson_run.py --execute          # actually run (10s timeout/file; skips heavy deps)

# Rebuild the filesystem-truth catalog (gitignored output at repo root)
python3 scripts/build_catalog.py                 # writes catalog.json
python3 scripts/build_catalog.py --stdout        # don't touch repo

# Keep README's hardcoded totals in sync with catalog.json
python3 scripts/check_readme_counts.py           # exit 1 on drift (needs catalog.json first)
python3 scripts/check_readme_counts.py --fix      # rewrite README to match

# Validate external links in markdown (caches results 7 days at .link-cache.json)
python3 scripts/link_check.py --strict
python3 scripts/link_check.py --path README.md

# Rebuild the website data after editing README/ROADMAP/glossary
node site/build.js

# Scaffold a new lesson (prefills docs/en.md from LESSON_TEMPLATE.md)
scripts/scaffold-lesson.sh <phase-dir> <lesson-slug> ["Title"]

# Install lesson outputs (skills/prompts/agents) into a target dir
python3 scripts/install_skills.py <target_dir> --type all --layout skills
```

Running a single lesson is just running its file directly, e.g. `python phases/01-math-foundations/01-linear-algebra-intuition/code/vectors.py`.

## Lesson invariants (enforced by `audit_lessons.py`)

When adding or editing lessons, these rules fail CI:
- `L001` lesson dir must match `NN-slug`.
- `L002`/`L003`/`L004` `docs/en.md` must exist, be valid UTF-8, exceed a minimum byte length, and have a top-level H1.
- `L005` `code/` (if present) must be non-empty.
- `L006`–`L009` if `quiz.json` exists it must be a non-empty array (or `{questions: [...]}`); each question uses the canonical schema (not legacy keys), with an `options` list of allowed length and an integer `correct` index in range.
- `L010` internal markdown links in `docs/en.md` must resolve on disk.

For `lesson_run.py --execute`: a lesson's entry file is skipped unless its first lines include a `# requires: pkg1, pkg2` comment listing non-stdlib imports — that's how heavy lessons (torch, anthropic, etc.) opt out of execution.

## README / ROADMAP are parser-sensitive

`site/build.js` parses these by exact pattern — do not reformat freely:
- Phase headers: `### Phase N: Name \`X lessons\`` or the `<details><summary><b>Phase N — Name</b> ... <code>X lessons</code> ... <em>Description</em></summary>` form.
- Lesson tables with column shape `| # | Lesson | Type | Lang |` (capstones use `| # | Project | Combines | Lang |`). The `Lang` column accepts plain text or legacy emoji flags (🐍 🟦 🦀 🟣 ⚛️) — both are parser-equivalent.
- ROADMAP status glyphs `✅` `🚧` `⬚` must stay as the exact characters.

After editing README/ROADMAP/glossary, run `node site/build.js`; `git diff site/data.js` should show only a timestamp change if the edit was structure-safe. The hardcoded total counts in README (lessons/skills/prompts badges) are auto-synced on merge to `main` by CI via `check_readme_counts.py --fix`, so don't hand-edit them to win a drift check.

## Conventions for lesson content

From CONTRIBUTING.md, the non-obvious ones:
- **No comments in code.** Code should be self-explanatory; explanation lives in `docs/en.md`.
- **Build from scratch first, framework second.** Every lesson implements the concept from first principles before showing the library version (the "Build It" / "Use It" split).
- **Best language for the job** — don't force Python where TS/Rust/Julia fits better.
- `outputs/` artifacts carry YAML frontmatter; prompts use `name/description/phase/lesson`, skills add `version/tags`.
- One contribution per pull request.

`requirements.txt` lists the union of dependencies across all lessons (torch, transformers, anthropic, etc.) — it is intentionally heavy and not pinned tightly; the validators never need it.
