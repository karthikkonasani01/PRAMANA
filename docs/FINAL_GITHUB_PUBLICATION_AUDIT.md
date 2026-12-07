# GitHub publication audit

Repository: https://github.com/karthikkonasani01/PRAMANA. Audit date: 2026-12-08. Owner and maintainer: Konasani Karthik.
Changes were made on the branch `publication-audit`. A full backup (git bundle of every branch and tag) was taken before any change.

## 1. Git authorship and identity

| Check | Finding |
|---|---|
| Commits (all 6 branches) | 39 unique commits; author and committer on every one: Konasani Karthik <karthikkonasani2005@gmail.com> |
| GitHub account association | GitHub links all 39 commits to the account **karthikkonasani01** (author and committer login) |
| Author vs committer vs push | Author and committer are identical on every commit. The pushes were made from an automated environment through the GitHub authorisation of the owner's account; the commit identity does not record who pushed. |
| Signatures | 38 unsigned. **1 signed with a key not registered on GitHub** (`304bbe2`, tip of `main`, shown as "Unverified"). Cause: the environment's global Git configuration had commit signing enabled. |
| Repository Git configuration | Set for this repository: `user.name` Konasani Karthik, `user.email` karthikkonasani2005@gmail.com, `commit.gpgsign false`, `tag.gpgsign false` |
| Commit messages | Describe the work done; no session URLs, AI co-author trailers or tool boilerplate remain (removed in an earlier history rewrite) |
| Branches | `main` (final), `final-research-validation`, `release-v2.3`, `v2.3-verification`, `v2.2-dev`, `master` (v2.1). All are historical lines of the same project. |
| Tags | 13 on GitHub. `final-research-validation` was not pushed as a tag because a branch has the same name; that branch points to the same commit. |

**Recommended (needs approval, rewrites one commit):** re-create `304bbe2` without the foreign signature so that GitHub no longer shows "Unverified". It is the tip of `main`, so only that commit changes.

## 2. AI branding and tool metadata

| Search | Result |
|---|---|
| Claude, Anthropic, ChatGPT, OpenAI, Gemini, Copilot, Codex, Antigravity, session URLs: all text files, hidden files, notebook, HTML/JS, configs | Two lines in `docs/history/PROJECT_AUDIT_REPORT.md` that disclose the AI coding assistants used in development. **Kept** as a truthful disclosure and reworded in neutral language ("in this chat" removed). The paper's AI-use declaration is also kept. |
| AI configuration files (`CLAUDE.md`, `.claude/`, `AGENTS.md`, `.cursor`, prompt files) | None tracked |
| Credentials (tokens, keys, passwords, private keys) | None found |
| Absolute local paths | One Windows path in `REPRODUCIBILITY_GUIDE.md`: replaced with a relative instruction |
| Logs | `data/verification/.../attempts.log` and `reports/tables/v22_final/final_test_console.log` are records of one-time test runs and are **kept as evidence** |

## 3. Files removed, archived or modified (this branch)

| File | Change | Reason |
|---|---|---|
| `README.md` | Rewritten for the final v2.3 system: components, three separately labelled evaluations, quick start, restricted data, reproduction table, layout, intended use | The previous README was titled v2.1 and called v2.2 "current" |
| `docs/history/README_v1_to_v2.2.md` | Previous README archived unchanged | Keeps the generated v1–v2.1 result blocks; pipeline scripts skip the README when the markers are absent |
| `REPRODUCIBILITY_GUIDE.md` | Version-neutral title, local path removed, note on restricted data | Accuracy |
| `docs/README.md` | Links to every report; link to this audit and to the archived README | Navigation |
| `docs/history/PROJECT_AUDIT_REPORT.md` | Two disclosure sentences reworded, content unchanged | Professional wording |
| `tests/test_final_validation.py` | The frozen-checksum test skips the two restricted files with a warning when they are absent, and still checks them when present | A fresh clone failed one test only because licence-restricted data is not redistributed |
| `docs/FINAL_GITHUB_PUBLICATION_AUDIT.md`, `CHANGELOG.md` | Added this report and a changelog entry | — |

No model, dataset, frozen configuration, engine or result table was changed. Earlier tidy-up (2026-12-08) had already moved 39 hand-written reports from the repository root into `docs/`.

## 4. Link and download verification

| Check | Result |
|---|---|
| `git clone` of the public repository | Succeeds (168 MB working tree) |
| ZIP download (simulated with `git archive`) | Complete; on this branch 193 tests pass and 2 skip (restricted data; Git history not present in a ZIP). On current `main` one test fails for the restricted-data reason above |
| Manuscript | `paper/PRAMANA_manuscript_final.pdf` with LaTeX source, bibliography and figures in `paper/` |
| Models | All 11 models load under the pinned environment (`scripts/check_environment.py`) |
| Relative links in README, docs index, reproducibility guide | All resolve |
| Path references in reports | Short names such as `diag_ablation.csv` refer to files in `reports/tables/…`; references to superseded files in historical reports are left as written |
| External data links | Kaggle dataset page, OpenCLIM ECOCROP mirror and data.gov.in catalogue checked and reachable. Most other external links could not be fetched from the audit environment (network allowlist), so they are **unverified here**, not broken. |
| Restricted data | Documented in README and `data/raw/SOURCES.md` with links and checksums. The OpenCLIM mirror states the UK Open Government Licence v3; if the team confirms that this covers the ECOCROP table, it could be redistributed. The Kaggle page shows no licence. |

## 5. Reproducibility and regression protection (clean clone, Python 3.11.9, `requirements-lock.txt`)

| Step | Result |
|---|---|
| Install from `requirements-lock.txt` | Succeeds |
| `scripts/check_environment.py` | All packages and models OK |
| `pytest -q` | **194 passed, 1 skipped** (the skip needs the Kaggle data); 195 pass with the restricted data present |
| Frozen checksums (`FREEZE_release_v23.json`) | Models, configurations, source and permitted data match |
| Web app and API | Starts; `/api/verify` returns a v2.3 decision for a preset case |
| 2018–2022 benchmark (`scripts/35`, run at tag `v2.3-freeze-2`) | All outputs **byte-identical** to the committed tables, apart from the runtime column of `metrics.csv` |
| Coverage policy (`scripts/45`) | Outputs byte-identical |
| 2023–2025 evaluation (`scripts/43`) | Not reproducible without the restricted Kaggle file (documented) |
| `run_all.py --smoke` | Stops at stage 00 because the restricted files are absent (documented; stage 00 is a frozen script and was not changed) |

Note: `scripts/35` refuses to run on `main` because the v2.3 release commit changed `pramana/engine/v23.py` and `pramana/pipeline.py` after `FREEZE_v23.json`. The release commit records these as terminology and submitted-value fixes with no decision changes, and the files match the later `FREEZE_release_v23.json`. The README therefore tells reviewers to run the benchmark at its tag.

## 6. Remaining issues and recommendations

1. **Unverified signature on `304bbe2`.** Rewrite that one commit (approval needed).
2. **Paper declarations.** Author contributions, funding, conflicts of interest, repository link and AI-use wording are still placeholders in `paper/main.tex`. They are for the team to complete.
3. **No licence file.** Without a `LICENSE`, others may read the code but not reuse it. Choose a licence (for example MIT for code) and confirm that it is compatible with the data sources.
4. **Restricted data.** Consider confirming the ECOCROP licence (see above) so that more of the pipeline runs from a fresh clone.
5. **Historical reports** in `docs/history/` and `results_archive/` describe earlier versions and contain outdated numbers by design. They are labelled as history.
6. **Older branches** (`master`, `v2.2-dev`, `v2.3-verification`, `release-v2.3`, `final-research-validation`) could be deleted from GitHub, since tags preserve their key states. They are kept until the team decides.

## 7. Publication readiness

The repository is suitable for examination by professors and reviewers once this branch is merged.
- The final system, its evidence and the manuscript are easy to find.
- Results reproduce exactly from frozen models.
- Data restrictions are explained.
- Tests pass from a fresh clone.

The remaining items are the team's decisions: the paper declarations, a licence and the signature fix.
