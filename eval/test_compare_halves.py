#!/usr/bin/env python3
"""Hermetic contract guard for eval/compare_halves.py (f312, spaced-0.8b lane).

compare_halves.py builds the A/B split with its own 6-line loop and silently
duplicates eval/run.py's --half selection (run.py:357-361, same
`"A" if c % 2 == 0 else "B"` over per-group occurrence counters). Its numbers
fill the halves table of eval/RESULTS.md (A 125, B 123, full 248). If either
side changes the rule - count by file order, flip the parity, count by id - the
tuning half and the held-out half stop being the same split while the table
keeps printing as if they matched. This test pins the split (per-group
alternating, first occurrence in A), the whole-set counts (A=125 / B=123 over
248 items in 8 groups), the exact once-each id coverage, and the stats() math
(right = 100*sum(passed)/n, median over NON-ZERO latency_s), then cross-checks
the OTHER implementation offline (`run.py --dry-run --half A/B` id sets == the
compare_halves A/B sets, union = all 248 ids, no overlap). Tamper self-tests on
scratch copies prove the guard is not vacuous.
Hermetic: no model, Ollama, network; scratch dirs via tempfile, cleaned up.
Run: python3 eval/test_compare_halves.py
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SOURCE = os.path.join(HERE, "compare_halves.py")

N_ITEMS, N_GROUPS, N_A, N_B = 248, 8, 125, 123

# stats() fixture rows: one failing row, latencies 0/0.2/0.4/0 ->
# right = 100*3/4 = 75.0, median over non-zero latencies = 0.3
STATS_ROWS = [
    {"passed": 1, "latency_s": 0.0},
    {"passed": 1, "latency_s": 0.2},
    {"passed": 1, "latency_s": 0.4},
    {"passed": 0, "latency_s": 0.0},
]
STATS_ZERO_ROWS = [{"passed": 1, "latency_s": 0.0}] * 4


def committed_items():
    with open(os.path.join(HERE, "testset.jsonl"), encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def write_fixture_results(path, items):
    """One row per committed id so compare_halves loads it without the real data."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"results": [{"id": it["id"], "passed": 1, "latency_s": 0.0}
                               for it in items]}, fh)


def import_compare_halves(fixture_path):
    """Import the real module with sys.argv pointed at the scratch fixture."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    old_argv = sys.argv
    sys.argv = [sys.argv[0], fixture_path]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            import compare_halves as ch
    finally:
        sys.argv = old_argv
    return ch


def exec_scratch_copy(source, scratch_dir, fixture_path):
    """Exec a (tampered) scratch copy; returns (namespace, error).

    A tamper can break the module's own tail (e.g. counting by id leaves half B
    empty and stats() divides by zero); the half map built before that is still
    what the guard must reject.
    """
    old_argv = sys.argv
    sys.argv = [sys.argv[0], fixture_path]
    g = {"__name__": "compare_halves_scratch",
         "__file__": os.path.join(scratch_dir, "compare_halves.py")}
    err = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, "compare_halves_scratch.py", "exec"), g)
    except Exception as exc:
        err = exc
    finally:
        sys.argv = old_argv
    return g, err


def split_violations(half, items):
    """(a) per-group alternating A,B,A,B in file order + (c) each id exactly once."""
    fails = []
    by_group = {}
    for it in items:
        by_group.setdefault(it["group"], []).append(it["id"])
    for g, ids in sorted(by_group.items()):
        labels = [half.get(i) for i in ids]
        want = ["A" if k % 2 == 0 else "B" for k in range(len(ids))]
        if labels != want:
            fails.append("group %s: %s not alternating A,B,A,B in file order"
                         % (g, labels[:4]))
        if abs(labels.count("A") - labels.count("B")) > 1:
            fails.append("group %s: A/B counts differ by more than 1" % g)
    ids = [it["id"] for it in items]
    if len(half) != len(set(ids)):
        fails.append("half map covers %d keys, not the %d unique committed ids"
                     % (len(half), len(set(ids))))
    for i in ids:
        if half.get(i) not in ("A", "B"):
            fails.append("id %s missing from both halves" % i)
    return fails


def count_violations(half, items):
    """(b) whole-set counts exactly A=125 / B=123 over 248 items in 8 groups."""
    fails = []
    a = sum(1 for v in half.values() if v == "A")
    b = sum(1 for v in half.values() if v == "B")
    if a != N_A:
        fails.append("half A count %d != %d" % (a, N_A))
    if b != N_B:
        fails.append("half B count %d != %d" % (b, N_B))
    groups = {it["group"] for it in items}
    if len(items) != N_ITEMS or len(groups) != N_GROUPS:
        fails.append("testset shape %d items / %d groups != %d / %d"
                     % (len(items), len(groups), N_ITEMS, N_GROUPS))
    return fails


def stats_violations(stats_fn):
    """(d) right = 100*sum(passed)/n; median over NON-ZERO latency_s only."""
    fails = []
    right, med = stats_fn([dict(r) for r in STATS_ROWS], "fixture")
    if right != 75.0:
        fails.append("fixture right %%: %s != 75.0" % right)
    if med is None or abs(med - 0.3) > 1e-9:
        fails.append("fixture median over non-zero latencies: %s != 0.3" % med)
    try:
        _, med0 = stats_fn([dict(r) for r in STATS_ZERO_ROWS], "fixture0")
        if med0 is not None:
            fails.append("all-zero latencies should report no median, got %s" % med0)
    except Exception as exc:  # no median crash on all-zero latencies
        fails.append("all-zero latencies crashed stats(): %r" % exc)
    return fails


class TestCompareHalvesContract(unittest.TestCase):
    """Pins compare_halves.py's split and stats against the documented contract."""

    @classmethod
    def setUpClass(cls):
        cls.items = committed_items()
        cls.scratch = tempfile.TemporaryDirectory(prefix="f312-ch-")
        fixture = os.path.join(cls.scratch.name, "fixture-results.json")
        write_fixture_results(fixture, cls.items)
        cls.ch = import_compare_halves(fixture)

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def test_split_is_per_group_alternating(self):
        self.assertEqual(split_violations(self.ch.half, self.items), [])

    def test_counts_are_125_123_over_248_in_8_groups(self):
        self.assertEqual(count_violations(self.ch.half, self.items), [])

    def test_first_occurrences_match_measured_split(self):
        got = {i: self.ch.half[i] for i in
               ("cmd-001", "cmd-002", "cmd-003", "cmd-004")}
        self.assertEqual(got, {"cmd-001": "A", "cmd-002": "B",
                               "cmd-003": "A", "cmd-004": "B"})

    def test_stats_math_on_fixture_rows(self):
        self.assertEqual(stats_violations(self.ch.stats), [])


class TestCrossCheckRunPyHalf(unittest.TestCase):
    """The other implementation: run.py --dry-run --half A/B picks the same ids.

    The contract the RESULTS.md halves table depends on - measured against
    run.py itself, not re-derived inside this test.
    """

    @classmethod
    def setUpClass(cls):
        cls.items = committed_items()
        cls.scratch = tempfile.TemporaryDirectory(prefix="f312-x-")
        fixture = os.path.join(cls.scratch.name, "fixture-results.json")
        write_fixture_results(fixture, cls.items)
        cls.ch = import_compare_halves(fixture)
        cls.sets = {}
        for h in ("A", "B"):
            out = os.path.join(cls.scratch.name, "run-out-" + h)
            rc = subprocess.run(
                [sys.executable, os.path.join(HERE, "run.py"),
                 "--model", "offline-probe", "--dry-run",
                 "--half", h, "--out", out],
                cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=600).returncode
            assert rc == 0, "run.py --dry-run --half %s rc=%d" % (h, rc)
            named = [f for f in os.listdir(out)
                     if "half%s" % h in f and f.endswith(".json")]
            assert len(named) == 1, "expected one half%s result json, got %s" % (h, named)
            with open(os.path.join(out, named[0]), encoding="utf-8") as fh:
                cls.sets[h] = {r["id"] for r in json.load(fh)["results"]}

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def test_run_py_half_sets_equal_compare_halves_sets(self):
        a = {it["id"] for it in self.items if self.ch.half[it["id"]] == "A"}
        b = {it["id"] for it in self.items if self.ch.half[it["id"]] == "B"}
        self.assertEqual(self.sets["A"], a)
        self.assertEqual(self.sets["B"], b)

    def test_run_py_halves_partition_the_committed_ids(self):
        all_ids = {it["id"] for it in self.items}
        self.assertEqual(self.sets["A"] | self.sets["B"], all_ids)
        self.assertEqual(self.sets["A"] & self.sets["B"], set())
        self.assertEqual((len(self.sets["A"]), len(self.sets["B"])), (N_A, N_B))


def scratch_copy_dir():
    """Scratch dir with copies of the module, testset and fixture; tamper freely."""
    d = tempfile.TemporaryDirectory(prefix="f312-tam-")
    with open(SOURCE, encoding="utf-8") as fh:
        src = fh.read()
    with open(os.path.join(d.name, "compare_halves.py"), "w", encoding="utf-8") as fh:
        fh.write(src)
    import shutil
    shutil.copyfile(os.path.join(HERE, "testset.jsonl"),
                    os.path.join(d.name, "testset.jsonl"))
    items = committed_items()
    fixture = os.path.join(d.name, "fixture-results.json")
    write_fixture_results(fixture, items)
    return d, src, fixture, items


class TestNotVacuous(unittest.TestCase):
    """Scratch tampering of the module must break the guard (never committed)."""

    def test_flipped_parity_breaks_split_and_counts(self):
        d, src, fixture, items = scratch_copy_dir()
        self.addCleanup(d.cleanup)
        tam = src.replace('"A" if c % 2 == 0 else "B"',
                          '"B" if c % 2 == 0 else "A"')
        self.assertNotEqual(tam, src)
        g, _ = exec_scratch_copy(tam, d.name, fixture)
        half = g.get("half", {})
        self.assertTrue(split_violations(half, items))
        self.assertTrue(count_violations(half, items))

    def test_counting_by_id_breaks_split_and_counts(self):
        d, src, fixture, items = scratch_copy_dir()
        self.addCleanup(d.cleanup)
        tam = src.replace('counts.get(it["group"], 0)',
                          'counts.get(it["id"], 0)')
        self.assertNotEqual(tam, src)
        g, _ = exec_scratch_copy(tam, d.name, fixture)
        half = g.get("half", {})
        self.assertTrue(split_violations(half, items))
        self.assertTrue(count_violations(half, items))

    def test_no_zero_latency_filter_breaks_stats(self):
        d, src, fixture, items = scratch_copy_dir()
        self.addCleanup(d.cleanup)
        tam = src.replace('r["latency_s"] > 0', 'r["latency_s"] >= 0')
        self.assertNotEqual(tam, src)
        g, _ = exec_scratch_copy(tam, d.name, fixture)
        self.assertTrue(stats_violations(g["stats"]))


if __name__ == "__main__":
    unittest.main()
