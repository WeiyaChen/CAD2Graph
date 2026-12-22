"""Regression checks using synthetic drawings only."""
import json
import sys
from xml.etree import ElementTree

import pytest
import shapely as sh

from src import main
from src.enricher.geometry_enricher import GeometryEnricher
from src.topology.bot_builder import BotGraphGenerator
from src.utils import kg_browser
from src.whole_floor import recover_floor
from src.whole_floor.attributes import enrich_floor
from src.whole_floor.replay import load_upstream


def _graph():
    return {"@context": BotGraphGenerator([], []).context, "@graph": []}


def test_legacy_default_and_explicit_switch(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["src.main"])
    assert not main.parse_args().whole_floor
    monkeypatch.setattr(sys, "argv", ["src.main", "--whole-floor"])
    assert main.parse_args().whole_floor
    monkeypatch.setattr(sys, "argv", ["src.main", "--whole-floor-inputs", "unused"])
    with pytest.raises(SystemExit):
        main.parse_args()


def test_distinct_widths_and_typed_wkt():
    # 1 mm segment on one edge yields a near-zero gap but preserves a 2 m wide passage.
    wkt = "POLYGON ((0 0, 3000 0, 3001 0, 9000 0, 9000 2000, 0 2000, 0 0))"
    graph = _graph()
    graph["@graph"].append({"@id":"inst:pred_0","@type":["bot:Space","bldg:Corridor"],
                            "geo:asWKT":wkt,"bot:adjacentZone":[]})
    out = enrich_floor(graph, [], {"parts":[],"doors":[],"notes":[]})
    space = out["@graph"][0]
    assert graph["@graph"][0]["geo:asWKT"] == wkt
    assert space["geo:asWKT"] == {"@type":"geo:wktLiteral","@value":wkt}
    assert space["@type"] == ["bot:Space","bldg:Corridor"]
    expected = GeometryEnricher({})._get_corridor_clear_width(sh.from_wkt(wkt))
    assert space["props:clearWidth"] == expected == 0
    assert space["props:typicalWidth"] == 2
    assert space["bot:adjacentZone"] == []


@pytest.mark.parametrize("label", ["beo:Door","beo:Window","beo:FunctionalElement"])
def test_linear_symbols_keep_identity_and_geometry(label):
    graph = _graph()
    uid = "inst:segment&12"
    graph["@graph"].append({"@id":uid, "@type":["bot:Element",label],
                            "geo:asWKT":{"@value":"LINESTRING (100 100, 200 100)"}})
    nodes,_ = kg_browser.extract_graph(graph)
    assert nodes[0]["id"] == uid
    svg = ElementTree.fromstring(kg_browser.suite_svg_plan(kg_browser.extract_membership(graph)))
    stroke, = svg.findall("polyline")
    assert stroke.attrib["data-element"] == uid
    a,b = stroke.attrib["points"].split()
    assert float(b.split(",")[0])-float(a.split(",")[0]) == 100


def test_replay_rejects_drawing_mismatch(tmp_path):
    path = tmp_path/"plan.svg"
    path.write_text("changed", encoding="utf8")
    (tmp_path/"plan.json").write_text(json.dumps({"svg_sha256":"wrong"}),encoding="utf8")
    with pytest.raises(ValueError,match="does not correspond"):
        load_upstream(tmp_path,path)


def test_empty_drawing_independent_of_benchmark(tmp_path,monkeypatch):
    p = tmp_path/"empty.svg"
    p.write_text('<svg xmlns="http://www.w3.org/2000/svg" scale="1" viewBox="0 0 140 140"></svg>')
    monkeypatch.chdir(tmp_path)
    assert recover_floor(p,[],_graph(),_graph())["@graph"] == []
