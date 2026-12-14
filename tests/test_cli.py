import json
from pathlib import Path

from hullflow.cli import main


def test_cli_wigley_then_run(tmp_path):
    stl = tmp_path / "wigley.stl"
    assert main(["wigley", "--length", "20", "--beam", "2", "--draft", "1.3333",
                 "--nx", "11", "--nz", "5", "--out", str(stl)]) == 0
    assert stl.exists()

    out = tmp_path / "res"
    rc = main(["run", str(stl), "--froude", "0.3", "--nx-fs", "24", "--ny-fs", "10",
               "--out", str(out)])
    assert rc == 0
    assert (out / "resistance.csv").exists()
    assert (out / "summary.json").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["length"] == 20.0
    assert len(summary["results"]) == 1
    vtk = list(out.glob("*.vtk"))
    assert len(vtk) == 1


def test_cli_info(tmp_path):
    stl = tmp_path / "w.stl"
    main(["wigley", "--length", "10", "--beam", "1", "--draft", "0.6667",
          "--nx", "7", "--nz", "3", "--out", str(stl)])
    assert main(["info", str(stl)]) == 0
