#!/usr/bin/env python3
"""Hermetic contract guard for eval/run.py (f314, spaced-0.8b lane).

run.py is the module that produces every number in eval/RESULTS.md, yet no
test_run.py existed: test_scoring.py pins the scorers and f312's
test_compare_halves.py pins the split compare_halves.py re-implements, but the
runner's own end-to-end reporting - the --dry-run self-scoring of the gold
answers (needs NO Ollama/network), the --half A/B subsetting (125/123 over 248
ids, cross-checked against compare_halves.py's own map, never re-derived
here), the --limit N cap (it must SLICE, in order), the
right_pct = round(100*sum(passed)/n,1) roll-up it writes (recomputed from the
written JSON's own per-row passed flags, never the printed number), the dry-run
failure report (exactly the rows whose passed is false, nothing else), and the
--out default of eval/results - was untested. If --limit stops slicing, the
half filter widens, or the roll-up rounds wrong, RESULTS.md keeps printing
wrong numbers. Tamper self-tests on scratch copies of run.py (rounding
round->floor, --limit slice removed, --half widened) prove the guard is not
vacuous; the committed golds all pass, so the rounding pin runs on a scratch
synthetic testset where right_pct is not an integer.
Hermetic: --dry-run paths only, no model, Ollama, network; scratch dirs via
tempfile, cleaned up; committed eval/ files are never written.
Run: python3 eval/test_run.py
"""
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RUN = os.path.join(HERE, "run.py")
PY = "/usr/bin/python3"

N_ITEMS, N_GROUPS, N_A, N_B = 248, 8, 125, 123


def committed_items():
    with open(os.path.join(HERE, "testset.jsonl"), encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def import_compare_halves(items):
    """The OTHER A/B implementation (f312's guard pins it); import with a
    scratch results fixture on argv so no real results file is read."""
    d = tempfile.TemporaryDirectory(prefix="f314-ch-")
    fixture = os.path.join(d.name, "fixture-results.json")
    with open(fixture, "w", encoding="utf-8") as fh:
        json.dump({"results": [{"id": it["id"], "passed": 1, "latency_s": 0.0}
                               for it in items]}, fh)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    old_argv = sys.argv
    sys.argv = [sys.argv[0], fixture]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            import compare_halves as ch
    finally:
        sys.argv = old_argv
        d.cleanup()
    return ch


def run_dry(extra_args, script=None, model="offline-probe"):
    """Invoke run.py offline (--dry-run scores golds; --model is never asked)."""
    proc = subprocess.run([PY, script or RUN, "--model", model, "--dry-run"]
                          + extra_args, cwd=REPO, capture_output=True,
                          text=True, timeout=600)
    assert proc.returncode == 0, ("run.py --dry-run %s rc=%d\n%s"
                                  % (extra_args, proc.returncode, proc.stderr))
    return proc


def read_result(out_dir):
    names = [f for f in os.listdir(out_dir) if f.endswith(".json")]
    assert len(names) == 1, "expected one result json in %s, got %s" % (out_dir, names)
    with open(os.path.join(out_dir, names[0]), encoding="utf-8") as fh:
        return json.load(fh)


def result_ids(payload):
    return [r["id"] for r in payload["results"]]


def rollup_violations(payload):
    """right_pct = round(100*sum(passed)/n,1), recomputed from the written
    JSON's own rows (overall AND per group), never the printed number."""
    fails = []
    res = payload["results"]
    if payload["summary"]["items"] != len(res):
        fails.append("summary items %s != %d result rows"
                     % (payload["summary"]["items"], len(res)))
    want = round(100 * sum(bool(r["passed"]) for r in res) / len(res), 1)
    got = payload["summary"]["overall"]["right_pct"]
    if got != want:
        fails.append("overall right_pct %s != recomputed %s" % (got, want))
    by_group = {}
    for r in res:
        by_group.setdefault(r["group"], []).append(r)
    for g, rows in by_group.items():
        w = round(100 * sum(bool(r["passed"]) for r in rows) / len(rows), 1)
        gp = payload["summary"]["groups"][g]["right_pct"]
        if gp != w:
            fails.append("group %s right_pct %s != recomputed %s" % (g, gp, w))
    return fails


def half_violations(ids_a, ids_b, items, ch):
    """A/B sets == compare_halves.py's own map, exact counts, partition."""
    fails = []
    a, b = set(ids_a), set(ids_b)
    all_ids = {it["id"] for it in items}
    exp_a = {it["id"] for it in items if ch.half[it["id"]] == "A"}
    exp_b = {it["id"] for it in items if ch.half[it["id"]] == "B"}
    if len(a) != N_A or len(b) != N_B:
        fails.append("half counts A=%d B=%d != %d/%d" % (len(a), len(b), N_A, N_B))
    if a != exp_a:
        fails.append("run.py --half A ids != compare_halves.py half A set")
    if b != exp_b:
        fails.append("run.py --half B ids != compare_halves.py half B set")
    if a & b:
        fails.append("halves overlap: %s" % sorted(a & b)[:5])
    if a | b != all_ids:
        fails.append("halves do not partition the %d committed ids" % len(all_ids))
    if len(all_ids) != N_ITEMS:
        fails.append("testset shape %d ids != %d" % (len(all_ids), N_ITEMS))
    return fails


def limit_violations(ids, expected_ids):
    """--limit N keeps the first N rows IN ORDER (it slices)."""
    fails = []
    if ids != list(expected_ids):
        fails.append("limited ids %s... != first %d in order %s..."
                     % (ids[:12], len(expected_ids), list(expected_ids)[:12]))
    return fails


def report_ids(stdout_text):
    """Ids printed by the dry-run failure report (plain prints -> stdout;
    progress lines go to stderr; entries start at column 2)."""
    return [m[0] for m in re.findall(r"(?m)^  (\S+) (\[.*?\]) ", stdout_text)]


def synthetic_items(n_pass, n_fail):
    """Scratch testset whose right_pct is NOT an integer (so round->floor is
    detected) and whose failures are known. Never touches committed files."""
    def mk(i, checks):
        return {"id": "syn-%03d" % i, "group": "syn", "prompt": "q %d" % i,
                "snippets": [], "gold": "the quick brown fox", "not_say": [],
                "checks": checks}
    items = [mk(i, {"require_all": ["quick brown fox"]}) for i in range(n_pass)]
    items += [mk(n_pass + i, {"require_all": ["zebra never"]})
              for i in range(n_fail)]
    return items


def scratch_eval_dir(testset_items=None):
    """Scratch dir with its own run.py/build_testset.py (and optionally a
    synthetic testset.jsonl); HERE lands inside the scratch dir."""
    d = tempfile.TemporaryDirectory(prefix="f314-eval-")
    shutil.copyfile(RUN, os.path.join(d.name, "run.py"))
    shutil.copyfile(os.path.join(HERE, "build_testset.py"),
                    os.path.join(d.name, "build_testset.py"))
    if testset_items is None:
        shutil.copyfile(os.path.join(HERE, "testset.jsonl"),
                        os.path.join(d.name, "testset.jsonl"))
    else:
        with open(os.path.join(d.name, "testset.jsonl"), "w",
                  encoding="utf-8") as fh:
            for it in testset_items:
                fh.write(json.dumps(it) + "\n")
    return d


def tampered_scratch(old, new, testset_items=None):
    d = scratch_eval_dir(testset_items)
    with open(RUN, encoding="utf-8") as fh:
        src = fh.read()
    tam = src.replace(old, new)
    assert tam != src, "tamper %r did not patch run.py" % old[:50]
    path = os.path.join(d.name, "run.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(tam)
    return d, path


class TestDryRunFullSet(unittest.TestCase):
    """(a) --dry-run on the committed testset scores all 248 ids and its
    written right_pct is exactly the roll-up of its own rows."""

    @classmethod
    def setUpClass(cls):
        cls.items = committed_items()
        cls.out = tempfile.TemporaryDirectory(prefix="f314-full-")
        cls.proc = run_dry(["--out", cls.out.name])
        cls.payload = read_result(cls.out.name)

    @classmethod
    def tearDownClass(cls):
        cls.out.cleanup()

    def test_all_248_ids_scored_offline(self):
        self.assertEqual(len(self.items), N_ITEMS)
        self.assertEqual({it["group"] for it in self.items},
                         set(self.payload["summary"]["groups"]))
        self.assertEqual(len(self.payload["summary"]["groups"]), N_GROUPS)
        self.assertEqual(sorted(result_ids(self.payload)),
                         sorted(it["id"] for it in self.items))
        self.assertEqual(len(result_ids(self.payload)), N_ITEMS)

    def test_right_pct_recomputed_from_written_rows(self):
        self.assertEqual(rollup_violations(self.payload), [])


class TestHalfPartition(unittest.TestCase):
    """(b) --half A/B == 125/123 ids cross-checked against compare_halves.py's
    implementation; no overlap, union = all 248."""

    @classmethod
    def setUpClass(cls):
        cls.items = committed_items()
        cls.ch = import_compare_halves(cls.items)
        cls.sets = {}
        cls.outs = []
        for h in ("A", "B"):
            out = tempfile.TemporaryDirectory(prefix="f314-half-")
            cls.outs.append(out)
            run_dry(["--half", h, "--out", out.name])
            payload = read_result(out.name)
            cls.sets[h] = result_ids(payload)
            assert rollup_violations(payload) == []

    @classmethod
    def tearDownClass(cls):
        for out in cls.outs:
            out.cleanup()

    def test_halves_are_125_123_partition_per_compare_halves(self):
        self.assertEqual(half_violations(self.sets["A"], self.sets["B"],
                                         self.items, self.ch), [])


class TestLimitCap(unittest.TestCase):
    """(c) --limit N keeps the first N rows in order, after the half filter."""

    @classmethod
    def setUpClass(cls):
        cls.items = committed_items()
        cls.ch = import_compare_halves(cls.items)
        cls.out1 = tempfile.TemporaryDirectory(prefix="f314-lim-")
        run_dry(["--half", "A", "--limit", "10", "--out", cls.out1.name])
        cls.limited = result_ids(read_result(cls.out1.name))
        cls.out2 = tempfile.TemporaryDirectory(prefix="f314-lim2-")
        run_dry(["--limit", "3", "--out", cls.out2.name])
        cls.first3 = result_ids(read_result(cls.out2.name))

    @classmethod
    def tearDownClass(cls):
        cls.out1.cleanup()
        cls.out2.cleanup()

    def test_half_a_limit_10(self):
        expected = [it["id"] for it in self.items
                    if self.ch.half[it["id"]] == "A"][:10]
        self.assertEqual(len(self.limited), 10)
        self.assertEqual(limit_violations(self.limited, expected), [])

    def test_no_half_limit_3_is_first_three_in_file_order(self):
        self.assertEqual(
            limit_violations(self.first3,
                             [it["id"] for it in self.items[:3]]), [])


class TestFailureReport(unittest.TestCase):
    """(d) the dry-run failure report lists exactly the failed rows: nothing
    else printed on the committed set (all golds pass), and exactly the two
    planted failures on a scratch synthetic testset."""

    def test_committed_run_prints_no_failures_when_all_pass(self):
        out = tempfile.TemporaryDirectory(prefix="f314-rep-")
        self.addCleanup(out.cleanup)
        proc = run_dry(["--out", out.name])
        payload = read_result(out.name)
        failed = {r["id"] for r in payload["results"] if not r["passed"]}
        self.assertEqual(set(report_ids(proc.stdout)), failed)
        if not failed:
            self.assertNotIn("dry-run failures", proc.stdout)

    def test_scratch_report_lists_exactly_the_failed_rows(self):
        d = scratch_eval_dir()
        self.addCleanup(d.cleanup)
        items = [
            {"id": "syn-ok0", "group": "syn", "prompt": "q", "snippets": [],
             "gold": "the quick brown fox", "not_say": [],
             "checks": {"require_all": ["quick brown fox"]}},
            {"id": "syn-bad1", "group": "syn", "prompt": "q", "snippets": [],
             "gold": "the quick brown fox", "not_say": [],
             "checks": {"require_all": ["zebra never"]}},
            {"id": "syn-bad2", "group": "syn", "prompt": "q", "snippets": [],
             "gold": "the quick brown fox", "not_say": [],
             "checks": {"max_words": 0}},
        ]
        with open(os.path.join(d.name, "testset.jsonl"), "w",
                  encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps(it) + "\n")
        out = tempfile.TemporaryDirectory(prefix="f314-rep2-")
        self.addCleanup(out.cleanup)
        proc = run_dry(["--out", out.name],
                       script=os.path.join(d.name, "run.py"))
        payload = read_result(out.name)
        self.assertEqual(rollup_violations(payload), [])
        failed = {r["id"] for r in payload["results"] if not r["passed"]}
        self.assertEqual(failed, {"syn-bad1", "syn-bad2"})
        self.assertEqual(sorted(report_ids(proc.stdout)),
                         ["syn-bad1", "syn-bad2"])
        self.assertNotIn("syn-ok0", proc.stdout.split("dry-run failures")[-1])
        self.assertIn("syn-bad1 ['require_all']", proc.stdout)
        self.assertIn("syn-bad2 ['too_many_words']", proc.stdout)


class TestOutPaths(unittest.TestCase):
    """--out is honoured when given; default is eval/results next to run.py
    (tested on a scratch copy so committed eval/results is never written)."""

    @classmethod
    def setUpClass(cls):
        cls.before = sorted(os.listdir(os.path.join(HERE, "results")))

    def test_default_out_is_eval_results_next_to_run_py(self):
        d = scratch_eval_dir()
        self.addCleanup(d.cleanup)
        run_dry(["--model", "offline-default"],
                script=os.path.join(d.name, "run.py"))
        default_dir = os.path.join(d.name, "results")
        self.assertTrue(os.path.isdir(default_dir))
        names = [f for f in os.listdir(default_dir) if f.endswith(".json")]
        self.assertEqual(len(names), 1)
        self.assertTrue(names[0].startswith("offline-default-"))

    def test_committed_eval_results_untouched(self):
        self.assertEqual(sorted(os.listdir(os.path.join(HERE, "results"))),
                         self.before)


class TestNotVacuous(unittest.TestCase):
    """Scratch tampering of run.py must break the guard (never committed)."""

    def test_floor_rollup_breaks_right_pct_pin(self):
        # committed golds all score 100.0, so only a scratch synthetic set
        # (7 rows, 5 pass -> 71.4) can spot round->floor.
        items = synthetic_items(5, 2)
        d, script = tampered_scratch(
            '"right_pct": round(100 * sum(r["passed"] for r in results) / len(results), 1),',
            '"right_pct": int(100 * sum(r["passed"] for r in results) / len(results)),',
            testset_items=items)
        self.addCleanup(d.cleanup)
        out = tempfile.TemporaryDirectory(prefix="f314-tam-r-")
        self.addCleanup(out.cleanup)
        run_dry(["--out", out.name], script=script, model="offline-tamper")
        payload = read_result(out.name)
        self.assertEqual(
            sum(1 for v in rollup_violations(payload)
                if "overall right_pct" in v), 1)

    def test_removed_limit_slice_breaks_limit_pin(self):
        d, script = tampered_scratch("items = items[:args.limit]",
                                     "items = items")
        self.addCleanup(d.cleanup)
        out = tempfile.TemporaryDirectory(prefix="f314-tam-l-")
        self.addCleanup(out.cleanup)
        run_dry(["--half", "A", "--limit", "10", "--out", out.name],
                script=script, model="offline-tamper")
        ids = result_ids(read_result(out.name))
        items = committed_items()
        ch = import_compare_halves(items)
        expected = [it["id"] for it in items
                    if ch.half[it["id"]] == "A"][:10]
        self.assertTrue(limit_violations(ids, expected))

    def test_widened_half_filter_breaks_half_pin(self):
        d, script = tampered_scratch(
            'items = [it for it in items if it["_half"] == args.half]',
            "items = list(items)")
        self.addCleanup(d.cleanup)
        outs = []
        sets = {}
        for h in ("A", "B"):
            out = tempfile.TemporaryDirectory(prefix="f314-tam-h-")
            outs.append(out)
            run_dry(["--half", h, "--out", out.name],
                    script=script, model="offline-tamper")
            sets[h] = result_ids(read_result(out.name))
        for out in outs:
            out.cleanup()
        items = committed_items()
        ch = import_compare_halves(items)
        self.assertTrue(half_violations(sets["A"], sets["B"], items, ch))


if __name__ == "__main__":
    unittest.main()
