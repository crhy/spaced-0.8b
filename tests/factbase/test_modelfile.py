"""Task s03: the s03 Modelfile builder (scripts/s03_modelfile.py)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def _sm():
    spec = importlib.util.spec_from_file_location(
        "sm", ROOT / "scripts" / "s03_modelfile.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_modelfile():
    from factbase.generate import DB_RULE
    sm = _sm()
    release = ('FROM /old.gguf\n'
               '# a comment\n'
               'SYSTEM "Hello.\\nBye."\n'
               'PARAMETER temperature 0.2\n')
    out = sm.build(release, "/new.gguf")
    lines = out.splitlines()
    assert lines[0] == "FROM /new.gguf"
    assert "# a comment" in out and "PARAMETER temperature 0.2" in out
    sysline = next(l for l in lines if l.startswith('SYSTEM "'))
    assert sysline[len('SYSTEM "'):-1] == "Hello.\\nBye.\\n" + DB_RULE
    assert "PARAMETER num_gpu 0" in lines