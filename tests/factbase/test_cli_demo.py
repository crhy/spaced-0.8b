"""End-to-end CLI run: the 2-doc contradiction demo from the gate."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLI = str(ROOT / "scripts" / "factbase")


def run(tmp, *args):
    env = dict(os.environ, FACTBASE_DIR=str(tmp))
    return subprocess.run([sys.executable, CLI, *args], env=env,
                          capture_output=True, text=True)


def test_cli_two_doc_contradiction_demo(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "01_a.txt").write_text("Marie Curie was born in Warsaw.\n")
    (inbox / "02_b.txt").write_text("Marie Curie was born in Paris.\n")
    r = run(tmp_path, "ingest")
    assert r.returncode == 0, r.stderr
    assert "02_b.txt" in r.stdout
    assert "replaced" in r.stdout and "Warsaw" in r.stdout and "Paris" in r.stdout
    # doc-2 value only
    lst = run(tmp_path, "list")
    assert lst.stdout.count("Paris") == 1 and "Warsaw" not in lst.stdout
    # processed files moved to done/<date>/
    assert list(inbox.iterdir()) == []
    assert len(list((tmp_path / "done").glob("*/*.txt"))) == 2
    # ask prints stored value + source
    ask = run(tmp_path, "ask", "Where was Marie Curie born?")
    assert "Paris" in ask.stdout and "02_b.txt" in ask.stdout
    # export
    out = tmp_path / "facts.jsonl"
    exp = run(tmp_path, "export", str(out))
    assert exp.returncode == 0 and out.read_text().strip().count("\n") == 0
    # forget
    fid = next(l.split()[0] for l in run(tmp_path, "list").stdout.splitlines()
               if "Paris" in l)
    fg = run(tmp_path, "forget", fid)
    assert "deleted 1" in fg.stdout
    assert "no facts" in run(tmp_path, "list").stdout
