import json
from pathlib import Path

import pytest

from scripts.check_sample_fixtures import check_dataset


def test_utf8_fixture_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A converter may print unescaped Unicode even when the JSONL input is ASCII.
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    rows = [{"message": "café 東京 🌍"}]
    (tmp_path / "sample_atif.json").write_text(
        json.dumps(rows, ensure_ascii=False), encoding="utf-8"
    )
    (tmp_path / "atif_to_std.py").write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps(json.loads(line), ensure_ascii=False))\n",
        encoding="utf-8",
    )
    fixture = tmp_path / "sample_std.json"
    fixture.write_text("[]\n", encoding="utf-8")

    ok, message = check_dataset(tmp_path, update=False)
    assert not ok and message.startswith("drift ")
    assert fixture.read_text(encoding="utf-8") == "[]\n"

    assert check_dataset(tmp_path, update=True)[0]
    assert json.loads(fixture.read_text(encoding="utf-8")) == rows
    assert check_dataset(tmp_path, update=False) == (True, f"ok {tmp_path.name}")
