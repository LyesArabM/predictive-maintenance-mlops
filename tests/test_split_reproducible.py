from pathlib import Path

import pandas as pd
import yaml

from predictive_maintenance_mlops import split


def _setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    n = 600
    df = pd.DataFrame(
        {
            "UDI": range(n),
            "Type": ["L", "M", "H"] * (n // 3),
            "Machine failure": [1 if i % 10 == 0 else 0 for i in range(n)],
            "Torque [Nm]": [30 + (i % 40) for i in range(n)],
        }
    )
    df.to_csv("raw.csv", index=False)


def _run(tag, seed):
    params = {
        "split": {
            "raw_path": "raw.csv",
            "test_size": 0.2,
            "seed": seed,
            "train_path": f"{tag}/train.csv",
            "test_path": f"{tag}/test.csv",
        }
    }
    Path("params.yaml").write_text(yaml.safe_dump(params))
    split.main()
    return Path(f"{tag}/train.csv").read_bytes(), Path(f"{tag}/test.csv").read_bytes()


def test_split_twice_gives_identical_files(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    assert _run("a", 42) == _run("b", 42)


def test_different_seed_gives_different_split(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    assert _run("a", 42) != _run("c", 7)
