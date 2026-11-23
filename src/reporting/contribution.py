"""Contribution report generated from the git history.

Per the brief, each milestone report needs a table with every member's
commits, active days, code lines added/removed (.py .sh .yaml .yml .toml .cfg
.ini), notebooks and other files listed separately, and main files, plus a
chart of weekly commits per member. The teaching team regenerates both from
the repository, so everything here is derived from `git log` only.

Authors are grouped by git's own identity mapping, so add a `.mailmap` file at
the repo root if a member commits under several names/emails (Colab, Kaggle,
github.com no-reply addresses) and you want them merged into one row.
"""
from __future__ import annotations

import csv
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

CODE_EXTENSIONS = {".py", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
NOTEBOOK_EXTENSIONS = {".ipynb"}

_MARK = "@@@"


@dataclass
class MemberStats:
    name: str
    emails: set[str] = field(default_factory=set)
    commits: int = 0
    days: set[date] = field(default_factory=set)
    code_added: int = 0
    code_removed: int = 0
    notebook_changed: int = 0  # lines added + removed in .ipynb
    other_changed: int = 0  # lines added + removed in everything else
    file_churn: Counter = field(default_factory=Counter)
    weekly: Counter = field(default_factory=Counter)  # monday date -> commits


def _git_log(repo: Path, rev_range: str | None, include_merges: bool) -> str:
    cmd = ["git", "-C", str(repo), "log", "--numstat", "--date=iso-strict",
           f"--pretty=format:{_MARK}%H|%aN|%aE|%aI"]
    if not include_merges:
        cmd.append("--no-merges")
    if rev_range:
        cmd.append(rev_range)
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def _monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def _final_path(path: str) -> str:
    """Resolve git's rename notation ('a/{b => c}/d' or 'old => new') to the new path."""
    if "=>" not in path:
        return path
    if "{" in path:
        pre, rest = path.split("{", 1)
        inner, post = rest.split("}", 1)
        new = inner.split("=>")[1].strip()
        return (pre + new + post).replace("//", "/")
    return path.split("=>")[1].strip()


def parse_log(text: str) -> dict[str, MemberStats]:
    members: dict[str, MemberStats] = {}
    current: MemberStats | None = None
    for line in text.splitlines():
        if line.startswith(_MARK):
            _sha, name, email, when = line[len(_MARK):].split("|", 3)
            current = members.setdefault(name, MemberStats(name=name))
            current.emails.add(email)
            current.commits += 1
            day = datetime.fromisoformat(when).date()
            current.days.add(day)
            current.weekly[_monday(day)] += 1
        elif line.strip() and current is not None:
            added, removed, path = line.split("\t", 2)
            if added == "-":  # binary file
                continue
            a, r = int(added), int(removed)
            path = _final_path(path)
            suffix = Path(path).suffix.lower()
            if suffix in CODE_EXTENSIONS:
                current.code_added += a
                current.code_removed += r
            elif suffix in NOTEBOOK_EXTENSIONS:
                current.notebook_changed += a + r
            else:
                current.other_changed += a + r
            current.file_churn[path] += a + r
    return members


def collect(repo: Path | str = ".", rev_range: str | None = None,
            include_merges: bool = False) -> dict[str, MemberStats]:
    return parse_log(_git_log(Path(repo), rev_range, include_merges))


def write_table(members: dict[str, MemberStats], out_csv: Path, top_files: int = 3) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["member", "emails", "commits", "active_days", "code_lines_added",
                    "code_lines_removed", "notebook_lines_changed",
                    "other_lines_changed", "main_files"])
        for m in sorted(members.values(), key=lambda s: -s.commits):
            w.writerow([
                m.name, ";".join(sorted(m.emails)), m.commits, len(m.days),
                m.code_added, m.code_removed, m.notebook_changed, m.other_changed,
                "; ".join(p for p, _ in m.file_churn.most_common(top_files)),
            ])


def write_weekly_chart(members: dict[str, MemberStats], out_png: Path) -> bool:
    """Grouped bar chart of weekly commits per member. False if matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    if not members:
        return False

    all_weeks = sorted({w for m in members.values() for w in m.weekly})
    first, last = all_weeks[0], all_weeks[-1]
    weeks = [first + timedelta(weeks=i) for i in range(((last - first).days // 7) + 1)]
    names = sorted(members)
    width = 0.8 / len(names)

    fig, ax = plt.subplots(figsize=(max(6, len(weeks) * 0.9), 4))
    for i, name in enumerate(names):
        xs = [j + i * width for j in range(len(weeks))]
        ax.bar(xs, [members[name].weekly.get(w, 0) for w in weeks], width, label=name)
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(weeks))])
    ax.set_xticklabels([w.strftime("%d %b") for w in weeks], rotation=45, ha="right")
    ax.set_xlabel("week starting (Monday)")
    ax.set_ylabel("commits")
    ax.set_title("Weekly commits per member")
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True
