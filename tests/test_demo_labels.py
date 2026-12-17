"""Labels exported by the standalone browser demo (web/labels.js) load as training patches."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rockdetector.training import demo_label_patches

ROOT = Path(__file__).resolve().parents[1]
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def _export(items: list[dict], window: int = 11) -> dict:
    return {"format": "rockdetector-labels/1", "window": window, "images": [{"name": "a", "items": items}]}


def _item(label: str, value: int = 7, source: str = "detector") -> dict:
    return {"row": 5, "col": 5, "label": label, "source": source, "patch": [value] * 121}


def test_rock_and_not_rock_become_targets_and_unsure_is_dropped():
    data = _export([_item("rock", 1), _item("not_rock", 2), _item("unsure", 3), _item("rock", 4, "added")])
    x, y = demo_label_patches(data)
    assert x.shape == (3, 121)
    assert x.dtype == np.float32
    assert y.tolist() == [1, 0, 1]
    assert x[:, 0].tolist() == [1, 2, 4]


def test_items_without_a_full_patch_are_skipped():
    bad = _item("rock")
    bad["patch"] = [1, 2, 3]
    x, y = demo_label_patches(_export([bad, _item("not_rock")]))
    assert y.tolist() == [0]


@pytest.mark.parametrize(
    "data",
    [{}, {"format": "other/1", "images": []}, {"format": "rockdetector-labels/1", "window": 9, "images": []}],
)
def test_wrong_format_or_window_is_rejected(data):
    with pytest.raises(ValueError):
        demo_label_patches(data)


def test_patch_values_must_be_finite_numbers():
    bad = _item("rock")
    bad["patch"] = ["x"] * 121
    with pytest.raises(ValueError):
        demo_label_patches(_export([bad]))


@needs_node
def test_js_patch_extraction_and_export_round_trip(tmp_path):
    script = tmp_path / "t.mjs"
    script.write_text(
        f"""
import {{ extractPatch, buildExport, parseImport, cycleLabel }} from '{ROOT / "web" / "labels.js"}';
const w = 20, h = 15, grey = new Uint8Array(w * h);
for (let i = 0; i < grey.length; i++) grey[i] = i % 251;
const p = extractPatch(grey, w, h, 7.4, 9.6, 11);
const edge = extractPatch(grey, w, h, 1, 1, 11);
const store = {{ 'r1': {{ row: 7.4, col: 9.6, label: 'rock', source: 'detector', patch: Array.from(p) }} }};
const out = buildExport([{{ name: 'img', scale_m: 0.25, items: store }}], 11, '1.1.0');
const back = parseImport(JSON.stringify(out));
let threw = false; try {{ parseImport('{{"format":"nope"}}'); }} catch (e) {{ threw = true; }}
console.log(JSON.stringify({{ first: p[0], centre: p[60], len: p.length, edge, n: back.images[0].items.length,
  threw, cyc: [cycleLabel(undefined), cycleLabel('rock'), cycleLabel('not_rock'), cycleLabel('unsure')] }}));
"""
    )
    res = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    # window centred on the rounded position (row 7, col 10): top-left pixel is (2, 5)
    assert res["len"] == 121
    assert res["first"] == (2 * 20 + 5) % 251
    assert res["centre"] == (7 * 20 + 10) % 251
    assert res["edge"] is None
    assert res["n"] == 1
    assert res["threw"] is True
    assert res["cyc"] == ["rock", "not_rock", "unsure", None]


@needs_node
def test_js_export_loads_in_python(tmp_path):
    script = tmp_path / "t.mjs"
    script.write_text(
        f"""
import {{ buildExport }} from '{ROOT / "web" / "labels.js"}';
const items = {{
  a: {{ row: 5, col: 5, label: 'rock', source: 'detector', prob: 0.9, patch: Array(121).fill(10) }},
  b: {{ row: 9, col: 9, label: 'not_rock', source: 'detector', prob: 0.6, patch: Array(121).fill(20) }},
}};
console.log(JSON.stringify(buildExport([{{ name: 'img', scale_m: 0.25, items }}], 11, '1.1.0')));
"""
    )
    data = json.loads(
        subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout
    )
    x, y = demo_label_patches(data)
    assert sorted(y.tolist()) == [0, 1]
    assert data["model_version"] == "1.1.0"


@needs_node
def test_js_label_summary_counts_precision_and_missed(tmp_path):
    script = tmp_path / "t.mjs"
    script.write_text(
        f"""
import {{ labelSummary }} from '{ROOT / "web" / "labels.js"}';
console.log(JSON.stringify([labelSummary({{}}), labelSummary({{
  a: {{ label: 'rock', source: 'detector' }}, b: {{ label: 'rock', source: 'detector' }},
  c: {{ label: 'not_rock', source: 'detector' }}, d: {{ label: 'unsure', source: 'detector' }},
  e: {{ label: 'rock', source: 'added' }},
}})]));
"""
    )
    empty, full = json.loads(
        subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout
    )
    assert empty["precision"] is None
    assert (full["rock"], full["notRock"], full["added"]) == (2, 1, 1)
    assert full["precision"] == pytest.approx(2 / 3)
