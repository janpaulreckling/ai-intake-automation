# AI Intake & 3-Way Match Automation

Turns unstructured vendor invoices into validated, ERP-ready records, and routes every
exception to the right team with an exact root-cause code. Runs fully offline with `--mock`.

## Problem

AP and Partner Ops teams re-key invoices by hand, look up the PO and goods receipt, and check
the math. That is slow, error-prone, and lets duplicates, price creep and over-billing slip
through. This pipeline automates the repetitive match and leaves humans only the real exceptions.

## Workflow

```mermaid
flowchart LR
    A[Unstructured Doc<br/>md / txt / json OCR] --> B[LLM Structured Extraction<br/>Pydantic schema, mock fallback]
    B -->|invalid / unreadable| X
    B --> C[Deterministic 3-Way Match<br/>PO vs Invoice vs Goods Receipt]
    C -->|0 issues| D[AUTO_APPROVED<br/>ERP JSON payload]
    C -->|1+ issues| X[Exception Queue<br/>ticket .md/.json + root-cause codes]
    D --> L[(audit_log.jsonl)]
    X --> L
```

**Design rule:** the LLM only transcribes fields. Arithmetic, tolerances, duplicate detection
and the final approval are deterministic Python (`Decimal` math), never the model.

## Business rules (`src/validator.py`)

| Code | Rule |
|---|---|
| `DUPLICATE_INVOICE` | Same vendor + invoice ID already in payment history or earlier in the batch |
| `MISSING_PO` / `PO_NOT_FOUND` | No PO reference, or PO not in the ledger |
| `PRICE_VARIANCE` | Unit price differs from PO by more than **2%** |
| `QTY_EXCEEDS_RECEIPT` | **Cumulative** billed qty per (PO, SKU) above goods received: history rows plus earlier approved invoices in the batch |
| `PO_PRICE_INVALID` | PO unit price is zero/negative, so variance cannot be computed |
| `TAX_MATH_ERROR`, `LINE_TOTAL_ERROR`, `SUBTOTAL_ERROR`, `TOTAL_ERROR` | Invoice math does not foot |
| `VENDOR_MISMATCH`, `CURRENCY_MISMATCH`, `SKU_NOT_ON_PO` | Header / line does not match the PO |
| `EXTRACTION_FAILED` | Document could not be parsed into the schema |

Thresholds live in the `Thresholds` dataclass. All issues are collected, not just the first.

**Vendor number formats** (`data/vendor_locales.csv`): each vendor is listed as `en` (`1,200.50`) or
`de` (`1.200,50`). Amounts are parsed by that format, and a value that is invalid for it goes to review.
For a vendor that is not listed, only unambiguous amounts are accepted. A single separator followed by
exactly three digits (`1.200`, `1,200`) goes to review, because it could mean either 1200 or 1.2.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.generate_data      # (re)create sample docs + PO/receipt ledger
.venv/bin/python -m src.main --mock        # full pipeline, no API key
.venv/bin/python -m pytest                 # 84 tests, offline
.venv/bin/python -m src.build_demo         # render docs/index.html (static demo) from output/summary.json
```

The demo page in `docs/` is the GitHub Pages site. It is regenerated from the latest run, so run
`src.main --mock` and then `src.build_demo` again after changing rules or data.

Live extraction: copy `.env.example` to `.env` (git-ignored, loaded by the CLI) or `export`
`ANTHROPIC_API_KEY`, then run without `--mock`. API/network failures are isolated per document
(routed as `EXTRACTION_FAILED`); `temperature=0` is retried without if a model rejects it.

**Data privacy:** in live mode the full invoice text is sent to the Anthropic API. Use `--mock`
or redact sensitive documents first. The sample data is synthetic.

Outputs in `output/` (git-ignored): `approved/*.json` (ERP payloads), `exceptions/*.md|json`
(tickets), `audit_log.jsonl` (source SHA-256, decision, codes per document), `summary.json`.

## State and known limits

- `data/invoice_history.csv` is a **read-only input** (optional `po_number,sku,qty` columns feed the
  cumulative qty check). The pipeline never writes to it, so re-running a batch is deterministic.
  A production deployment would write approvals back to the ERP.
- Only AUTO_APPROVED invoices consume receipt qty within a batch. Invoices routed to review do not, so an exception a human later approves is not counted in later cumulative checks in the same run; documents are processed in
  filename order, so which of two competing invoices is approved depends on that order.
- `audit_log.jsonl` is append-only across runs (each event carries a `run_id`). `approved/` and
  `exceptions/` are rebuilt each run; files are named `<stem>_<ext>` so `inv_1.md` and `inv_1.txt` never collide.

## Sample run (10 documents, 7 deliberate edge cases)

| Result | Count |
|---|---|
| Auto-approved (incl. one 1.33% price delta inside tolerance) | 3 |
| Needs review: price variance, qty mismatch, missing PO, PO not found, tax error, 2x duplicate (one also re-bills received qty) | 7 |

## Time saved / error reduction

Straight-through rate on the sample set is 30% by design (edge cases are over-represented).
Time-saved figures are **planning assumptions, not measurements**: 6 min manual handling per
invoice vs. 4 min triage per pre-diagnosed exception, which gives about 32 minutes saved on this
10-document batch. On a realistic mix with ~80% clean invoices the same assumptions give
roughly 5.2 of 6 minutes saved per invoice (6 - 0.2 x 4). Replace the constants in `src/pipeline.py` with
your own time study. Error reduction: every rule is applied on every invoice, so the checks
a tired reviewer skips (duplicates, 2% price drift, tax footing) are never skipped.

## Layout

```
data/raw_docs/        mock OCR invoices      src/extractor.py   LLM + --mock extraction
data/reference_po.csv PO + goods receipts    src/validator.py   3-way match rules engine
data/invoice_history.csv paid invoices       src/router.py      ERP payloads + tickets
src/generate_data.py  sample generator       src/pipeline.py    orchestration + audit log
tests/                pytest suite           src/main.py        CLI
```

## License

MIT, see `LICENSE`.
