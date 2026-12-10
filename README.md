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

**Number format:** amounts must use English format: `.` is the decimal point and `,` may only group
thousands in blocks of three (`1,200.50`). Other forms such as `1.200,50` or `2,50` go to review, and so does any amount with exactly three decimals (`1.200`, `0.125`): it could be thousands, so it is not guessed
instead of being guessed.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.generate_data      # (re)create sample docs + PO/receipt ledger
.venv/bin/python -m src.main --mock        # full pipeline, no API key
.venv/bin/python -m pytest                 # 110 tests, offline
.venv/bin/python -m src.build_demo         # render docs/index.html (static demo) from output/summary.json
```

The demo page in `docs/` is the GitHub Pages site. It is regenerated from the latest run, so run
`src.main --mock` and then `src.build_demo` again after changing rules or data.

Live extraction: copy `.env.example` to `.env` (git-ignored, loaded by the CLI) or `export`
`ANTHROPIC_API_KEY`, then run without `--mock`. Set `PIPELINE_LLM_PROVIDER=gemini` plus `GEMINI_API_KEY`
and `GEMINI_MODEL` to use Gemini instead (needs `pip install google-genai` on Python >= 3.11; it is not in
`requirements.txt` because CI runs on 3.9). A failed Gemini call is `EXTRACTION_FAILED`, never mock output.
API/network failures are isolated per document
(routed as `EXTRACTION_FAILED`); `temperature=0` is retried without if a model rejects it.

**Data privacy:** in live mode the full invoice text is sent to the chosen provider's API (Anthropic or Gemini). Use `--mock`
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

## Larger sample: 120 public Northwind invoices

`data/northwind_sample/` holds 120 invoices converted from the public
[AyoubChLin/CompanyDocuments](https://huggingface.co/datasets/AyoubChLin/CompanyDocuments)
dataset (Apache-2.0; synthetic, derived from the Northwind sample database). The converter is
`scripts/northwind_to_pipeline.py`. It needs `pyarrow`, which is not a project dependency.

The source has no purchase orders and no goods receipts. The converter therefore writes them from
the invoice lines, so a clean invoice matches exactly. It then injects three labelled defects by
position: a 5% PO price gap (`PRICE_VARIANCE`), one unit less received (`QTY_EXCEEDS_RECEIPT`),
and a missing PO reference (`MISSING_PO`). `expected.csv` lists the label for every file.
`tests/test_northwind_sample.py` checks that the pipeline flags exactly those labels.

On the full 830-invoice set the pipeline matched every label: 678 clean invoices auto-approved, and
69 price, 55 quantity and 28 PO defects flagged, with no false positives. This shows the matching
logic on clean text. It does not show OCR robustness: the source is plain text, not scanned PDFs.

## Live validation (Gemini)

Run live against Gemini (`gemini-4-hydrogen`) on the 10 sample invoices: 10/10 extracted with no
`EXTRACTION_FAILED`, and 3 auto-approved / 7 routed to review. All 10 decisions and issue codes match the
deterministic `--mock` reference run (for example `PRICE_VARIANCE`, `MISSING_PO`, `TAX_MATH_ERROR`).
A step-by-step walkthrough with two real sample invoices is in [`docs/case-study/`](docs/case-study/index.html).

The 110 tests pass offline on Python 3.12 (109 pass and one SDK check is skipped on 3.9, where google-genai is not installed). The live run is a single run, not a benchmark.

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
data/northwind_sample/ 120 public invoices scripts/northwind_to_pipeline.py  converter (dev only)
src/generate_data.py  sample generator       src/pipeline.py    orchestration + audit log
tests/                pytest suite           src/main.py        CLI
```

## License

MIT, see `LICENSE`.
