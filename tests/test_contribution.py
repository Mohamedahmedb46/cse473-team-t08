import os
import subprocess

from src.reporting.contribution import _final_path, collect, write_table, write_weekly_chart


def _commit(repo, author, email, date, files):
    for rel, text in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": author, "GIT_AUTHOR_EMAIL": email,
        "GIT_COMMITTER_NAME": author, "GIT_COMMITTER_EMAIL": email,
        "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date,
    }
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, env=env)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "c"], check=True, env=env)


def _repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    _commit(tmp_path, "Alice", "a@x.org", "2026-11-02T10:00:00+00:00",
            {"src/a.py": "1\n2\n3\n", "notes.md": "hello\n"})
    _commit(tmp_path, "Alice", "a@x.org", "2026-11-03T10:00:00+00:00",
            {"src/a.py": "1\n2\n3\n4\n", "nb/e.ipynb": "{}\n"})
    _commit(tmp_path, "Bob", "b@x.org", "2026-11-10T10:00:00+00:00",
            {"configs/c.yaml": "a: 1\nb: 2\n"})
    return tmp_path


def test_counts_commits_days_and_lines(tmp_path):
    members = collect(_repo(tmp_path))
    alice, bob = members["Alice"], members["Bob"]
    assert alice.commits == 2 and len(alice.days) == 2
    assert alice.code_added == 4 and alice.code_removed == 0  # a.py: +3, then +1
    assert alice.other_changed == 1  # notes.md
    assert alice.notebook_changed == 1  # e.ipynb listed separately
    assert bob.commits == 1 and bob.code_added == 2  # yaml counts as code
    assert alice.file_churn.most_common(1)[0][0] == "src/a.py"


def test_weekly_counts_group_by_monday(tmp_path):
    members = collect(_repo(tmp_path))
    weeks = sorted(members["Alice"].weekly)
    assert len(weeks) == 1 and weeks[0].isoformat() == "2026-11-02"
    assert members["Alice"].weekly[weeks[0]] == 2


def test_table_and_chart_are_written(tmp_path):
    members = collect(_repo(tmp_path / "repo"))
    out = tmp_path / "out"
    write_table(members, out / "t.csv")
    text = (out / "t.csv").read_text()
    assert "Alice" in text and "Bob" in text and "code_lines_added" in text
    assert write_weekly_chart(members, out / "w.png") in (True, False)


def test_rename_notation_resolves_to_new_path():
    assert _final_path("src/{old => new}/x.py") == "src/new/x.py"
    assert _final_path("old.py => new.py") == "new.py"
    assert _final_path("plain.py") == "plain.py"
