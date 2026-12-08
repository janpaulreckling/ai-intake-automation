import json
from pathlib import Path

from src.generate_data import SPECS, generate
from src.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def run(tmp_path):
    return run_pipeline(DATA / "raw_docs", DATA / "reference_po.csv", DATA / "invoice_history.csv",
                        tmp_path, mock=True)


def test_every_document_routes_as_designed(tmp_path):
    s = run(tmp_path)
    got = {r["file"]: (r["decision"], r["issue_codes"]) for r in s["results"]}
    assert len(got) == len(SPECS)
    for spec in SPECS:
        assert got[spec.filename] == (spec.expected, spec.expected_codes), spec.filename


def test_outputs_and_audit_trail(tmp_path):
    s = run(tmp_path)
    assert s["auto_approved"] == 3 and s["needs_review"] == 7
    assert len(list((tmp_path / "approved").glob("*.json"))) == 3
    assert len(list((tmp_path / "exceptions").glob("*.json"))) == 7
    assert len(list((tmp_path / "exceptions").glob("*.md"))) == 7
    payload = json.loads((tmp_path / "approved" / "inv_1001_acme_md.json").read_text())
    assert payload["status"] == "AUTO_APPROVED" and payload["invoice"]["total"] == "70.20"
    ticket = json.loads((tmp_path / "exceptions" / "inv_3003_globex_txt.json").read_text())
    assert ticket["root_cause_codes"] == ["PRICE_VARIANCE"] and ticket["route_to"] == ["Procurement"]
    log = [json.loads(l) for l in (tmp_path / "audit_log.jsonl").read_text().splitlines()]
    assert len(log) == len(SPECS) and all(e["sha256"] and e["decision"] for e in log)


def test_unreadable_doc_becomes_extraction_ticket(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "junk.txt").write_text("scanned smudge")
    s = run_pipeline(raw, DATA / "reference_po.csv", DATA / "invoice_history.csv", tmp_path / "out")
    assert s["results"][0]["issue_codes"] == ["EXTRACTION_FAILED"]


def test_rerun_is_idempotent(tmp_path):
    run(tmp_path)
    first = sorted(p.name for p in (tmp_path / "exceptions").iterdir())
    run(tmp_path)
    assert first == sorted(p.name for p in (tmp_path / "exceptions").iterdir())


def test_generator_is_deterministic_and_committed_data_current(tmp_path):
    generate(tmp_path)
    for f in sorted((tmp_path / "raw_docs").iterdir()):
        assert f.read_text() == (DATA / "raw_docs" / f.name).read_text(), f.name
    assert (tmp_path / "reference_po.csv").read_text() == (DATA / "reference_po.csv").read_text()


def _spec(inv_id, filename, qty=100):
    from src.generate_data import Spec
    return Spec(filename, inv_id, "Acme Industrial Supply", "PO-5001", "2026-11-10",
                [("BLT-100", "Hex bolt M8", qty, "0.45")], "8.0", "AUTO_APPROVED")


def _batch(tmp_path, specs):
    from src.generate_data import RENDERERS
    raw = tmp_path / "raw"
    raw.mkdir()
    for s in specs:
        (raw / s.filename).write_text(RENDERERS[Path(s.filename).suffix](s))
    return run_pipeline(raw, DATA / "reference_po.csv", DATA / "invoice_history.csv", tmp_path / "out")


def test_cumulative_overbilling_across_invoices(tmp_path):
    s = _batch(tmp_path, [_spec("INV-A1", "a1.md"), _spec("INV-A2", "a2.md")])
    got = {r["invoice_id"]: (r["decision"], r["issue_codes"]) for r in s["results"]}
    assert got["INV-A1"] == ("AUTO_APPROVED", [])
    assert got["INV-A2"] == ("NEEDS_REVIEW", ["QTY_EXCEEDS_RECEIPT"])


def test_partial_billings_within_receipt_both_pass(tmp_path):
    s = _batch(tmp_path, [_spec("INV-B1", "b1.md", 60), _spec("INV-B2", "b2.md", 40)])
    assert [r["decision"] for r in s["results"]] == ["AUTO_APPROVED"] * 2


def test_history_qty_counts_toward_receipt(tmp_path):
    hist = tmp_path / "hist.csv"
    hist.write_text("vendor,invoice_id,paid_date,po_number,sku,qty\n"
                    "Acme Industrial Supply,INV-OLD,2026-10-01,PO-5001,BLT-100,70\n")
    raw = tmp_path / "raw"
    raw.mkdir()
    from src.generate_data import RENDERERS
    s = _spec("INV-C1", "c1.md", 40)
    (raw / s.filename).write_text(RENDERERS[".md"](s))
    r = run_pipeline(raw, DATA / "reference_po.csv", hist, tmp_path / "out")
    assert r["results"][0]["issue_codes"] == ["QTY_EXCEEDS_RECEIPT"]


def test_same_stem_different_extension_do_not_collide(tmp_path):
    _batch(tmp_path, [_spec("INV-D1", "inv_1.md", 10), _spec("INV-D2", "inv_1.txt", 10)])
    assert len(list((tmp_path / "out" / "approved").glob("*.json"))) == 2


def test_audit_log_appends_across_runs(tmp_path):
    run(tmp_path)
    run(tmp_path)
    lines = (tmp_path / "audit_log.jsonl").read_text().splitlines()
    assert len(lines) == 2 * len(SPECS) and len({json.loads(l)["run_id"] for l in lines}) == 2


def test_zero_po_price_in_ledger_csv_routes_to_review(tmp_path):
    po = tmp_path / "po.csv"
    po.write_text("po_number,vendor,sku,description,ordered_qty,unit_price,received_qty,currency\n"
                  "PO-5001,Acme Industrial Supply,BLT-100,bolt,100,0,100,USD\n")
    raw = tmp_path / "raw"
    raw.mkdir()
    from src.generate_data import RENDERERS
    s = _spec("INV-Z1", "z1.md")
    (raw / s.filename).write_text(RENDERERS[".md"](s))
    r = run_pipeline(raw, po, DATA / "invoice_history.csv", tmp_path / "out")
    assert r["results"][0]["decision"] == "NEEDS_REVIEW"
    assert r["results"][0]["issue_codes"] == ["PO_PRICE_INVALID"]
