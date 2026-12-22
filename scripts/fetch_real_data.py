"""Download, clean, and aggregate the UCI Online Retail II dataset to order-level Parquet.

Dataset source:
- Primary: https://archive.ics.uci.edu/ml/machine-learning-databases/00502/online_retail_II.xlsx
- Mirror:  https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip

Documented margin proxy:
- UCI Online Retail II reports line-item Quantity and Price (UnitPrice) but does not disclose
  SKU-level COGS. By default, cleaned orders are assigned `margin_rate = 0.35` (35% gross margin),
  configurable via `--margin-rate`.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.ingest import save_transactions, validate_transactions

DEFAULT_DATASET_URLS: tuple[str, ...] = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00502/online_retail_II.xlsx",
    "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip",
)
DEFAULT_RAW_PATH: Path = _PROJECT_ROOT / "data" / "raw" / "online_retail_II.xlsx"
DEFAULT_PROCESSED_PATH: Path = _PROJECT_ROOT / "data" / "processed" / "online_retail_ii.parquet"
DEFAULT_MARGIN_RATE: float = 0.35

_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "customer_id": ("Customer ID", "CustomerID", "customer_id"),
    "order_id": ("Invoice", "InvoiceNo", "order_id"),
    "order_ts": ("InvoiceDate", "order_ts"),
    "quantity": ("Quantity", "quantity"),
    "unit_price": ("Price", "UnitPrice", "unit_price"),
}


def _resolve_columns(df: pd.DataFrame) -> dict[str, str]:
    rename_map: dict[str, str] = {}
    missing: list[str] = []
    for canonical, aliases in _COLUMN_ALIASES.items():
        matched = next((col for col in aliases if col in df.columns), None)
        if matched is None:
            missing.append(f"{canonical} (expected one of {aliases})")
        else:
            rename_map[matched] = canonical
    if missing:
        raise ValueError(f"Online Retail II input missing required columns: {missing}")
    return rename_map


def _normalize_customer_id(series: pd.Series) -> pd.Series:
    """Format customer IDs cleanly (turning Excel float IDs like 13085.0 into '13085')."""
    if pd.api.types.is_numeric_dtype(series):
        is_whole = (series % 1.0) == 0.0
        formatted = series.astype(str)
        formatted = formatted.where(~is_whole, series.round().astype("Int64").astype(str))
        return formatted.str.strip()

    cleaned = series.astype(str).str.strip()
    return cleaned.str.replace(r"^(\d+)\.0+$", r"\1", regex=True)


def download_online_retail_ii(
    raw_path: Path = DEFAULT_RAW_PATH,
    *,
    urls: Sequence[str] = DEFAULT_DATASET_URLS,
    force: bool = False,
    timeout: int = 120,
) -> Path:
    """Download `online_retail_II.xlsx` into `data/raw/` using primary UCI URL with zip fallback."""
    target = Path(raw_path)
    if target.is_file() and not force:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []

    for url in urls:
        tmp_download = target.with_suffix(".download.part")
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "repeat-purchase-decisions/0.1 (UCI Dataset Fetcher)"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_download.open("wb") as fh:
                shutil.copyfileobj(resp, fh)

            if zipfile.is_zipfile(tmp_download) and url.lower().endswith(".zip"):
                with zipfile.ZipFile(tmp_download, "r") as zf:
                    xlsx_members = [
                        name for name in zf.namelist() if name.lower().endswith(".xlsx")
                    ]
                    if not xlsx_members:
                        raise ValueError(f"Zip archive from {url} contained no .xlsx file")
                    with zf.open(xlsx_members[0]) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                tmp_download.unlink(missing_ok=True)
            else:
                tmp_download.replace(target)

            return target
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, zipfile.BadZipFile) as exc:
            tmp_download.unlink(missing_ok=True)
            errors.append(f"{url}: {exc}")

    joined = "\n  - ".join(errors)
    raise RuntimeError(f"Failed to download UCI Online Retail II from all sources:\n  - {joined}")


def load_raw_excel_sheets(raw_path: Path) -> pd.DataFrame:
    """Read and concatenate all workbook sheets from `online_retail_II.xlsx`."""
    excel_path = Path(raw_path)
    if not excel_path.is_file():
        raise FileNotFoundError(f"Raw Excel workbook not found: {excel_path}")

    sheets = pd.read_excel(excel_path, sheet_name=None, engine="openpyxl")
    frames = [df for df in sheets.values() if not df.empty]
    if not frames:
        raise ValueError(f"No non-empty sheets found in {excel_path}")
    return pd.concat(frames, ignore_index=True)


def clean_and_aggregate_online_retail(
    raw_df: pd.DataFrame,
    *,
    default_margin_rate: float = DEFAULT_MARGIN_RATE,
) -> pd.DataFrame:
    """Clean UCI Online Retail II line items and aggregate to canonical order-level transactions.

    Cleaning steps:
    1. Deduplicate exact duplicate line items (removes Dec 1-9, 2010 sheet overlap in UCI 502).
    2. Drop rows missing CustomerID, Invoice, or InvoiceDate.
    3. Exclude cancellation invoices whose Invoice ID starts with 'C' (case-insensitive).
    4. Compute `revenue = Quantity * UnitPrice` and keep strictly positive Quantity, UnitPrice, and revenue.
    5. Aggregate to order level `(customer_id, order_id)` with earliest `order_ts`, summed `revenue`,
       and documented uniform `margin_rate`.
    """
    if not (0.0 <= default_margin_rate <= 1.0):
        raise ValueError("default_margin_rate must lie within [0.0, 1.0]")

    rename_map = _resolve_columns(raw_df)

    # Preserve optional item-level columns during cross-sheet deduplication so distinct items
    # on the same invoice with identical price/quantity are never collapsed.
    extra_cols = [c for c in ("StockCode", "Description", "Country") if c in raw_df.columns]
    renamed = raw_df.rename(columns=rename_map)
    selected_cols = ["customer_id", "order_id", "order_ts", "quantity", "unit_price", *extra_cols]
    df = renamed.loc[:, selected_cols].copy()

    df = df.dropna(subset=["customer_id", "order_id", "order_ts"])
    if df.empty:
        raise ValueError("No valid transaction rows remain after dropping missing IDs/timestamps")

    df["customer_id"] = _normalize_customer_id(df["customer_id"])
    df["order_id"] = _normalize_customer_id(df["order_id"])
    df = df.loc[(df["customer_id"] != "") & (df["order_id"] != "")]

    # Remove cancellation invoices (starting with 'C' or 'c')
    df = df.loc[~df["order_id"].str.upper().str.startswith("C")]

    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
    df = df.dropna(subset=["quantity", "unit_price"])

    df["revenue"] = df["quantity"] * df["unit_price"]
    df = df.loc[(df["quantity"] > 0) & (df["unit_price"] > 0) & (df["revenue"] > 0)].copy()

    if pd.api.types.is_datetime64_any_dtype(df["order_ts"]):
        df["order_ts"] = pd.to_datetime(df["order_ts"], utc=True, errors="coerce")
    else:
        df["order_ts"] = pd.to_datetime(df["order_ts"], utc=True, format="mixed", errors="coerce")
    df = df.dropna(subset=["order_ts"])

    for col in extra_cols:
        df[col] = df[col].fillna("").astype(str).str.strip()

    # Deduplicate after dtype normalization so identical rows across Excel sheets match reliably
    df = df.drop_duplicates(subset=selected_cols)

    if df.empty:
        raise ValueError("No positive non-cancelled transaction rows remain after cleaning")

    orders = (
        df.groupby(["customer_id", "order_id"], as_index=False, sort=True)
        .agg(
            order_ts=("order_ts", "min"),
            revenue=("revenue", "sum"),
        )
    )
    orders["revenue"] = orders["revenue"].round(2)
    orders = orders.loc[orders["revenue"] > 0.0].copy()

    # Guard against rare dirty exports where one Invoice ID spans multiple customers
    dup_order_mask = orders["order_id"].duplicated(keep=False)
    if dup_order_mask.any():
        orders.loc[dup_order_mask, "order_id"] = (
            orders.loc[dup_order_mask, "order_id"]
            + "_"
            + orders.loc[dup_order_mask, "customer_id"]
        )

    orders["margin_rate"] = float(default_margin_rate)
    return validate_transactions(orders)


def fetch_and_prepare_online_retail(
    *,
    raw_path: Path = DEFAULT_RAW_PATH,
    output_path: Path = DEFAULT_PROCESSED_PATH,
    default_margin_rate: float = DEFAULT_MARGIN_RATE,
    force_download: bool = False,
    skip_download: bool = False,
) -> tuple[pd.DataFrame, Path]:
    """End-to-end download (unless skipped/cached), clean, aggregate, and save to Parquet."""
    if not skip_download:
        download_online_retail_ii(raw_path=raw_path, force=force_download)

    raw_df = load_raw_excel_sheets(raw_path)
    orders = clean_and_aggregate_online_retail(
        raw_df,
        default_margin_rate=default_margin_rate,
    )
    saved_path = save_transactions(orders, output_path)
    return orders, saved_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and clean UCI Online Retail II into order-level Parquet."
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help=f"Destination for raw Excel workbook (default: {DEFAULT_RAW_PATH}).",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_PROCESSED_PATH,
        help=f"Destination for cleaned Parquet file (default: {DEFAULT_PROCESSED_PATH}).",
    )
    parser.add_argument(
        "--margin-rate",
        type=float,
        default=DEFAULT_MARGIN_RATE,
        help=f"Documented uniform gross margin proxy (default: {DEFAULT_MARGIN_RATE}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download the raw Excel workbook even if already cached locally.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Parse an existing local Excel workbook at --raw-path without network access.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    print("=== Fetch & Clean UCI Online Retail II (Dataset 502) ===")
    print(f"Raw workbook:  {args.raw_path}")
    print(f"Output path:   {args.output_path}")
    print(f"Margin proxy:  {args.margin_rate:.2f}")

    orders, saved_path = fetch_and_prepare_online_retail(
        raw_path=args.raw_path,
        output_path=args.output_path,
        default_margin_rate=args.margin_rate,
        force_download=args.force,
        skip_download=args.skip_download,
    )

    print(f"Saved orders:  {len(orders):,} orders across {orders['customer_id'].nunique():,} customers")
    print(f"Date span:     {orders['order_ts'].min().date()} .. {orders['order_ts'].max().date()}")
    print(f"Total revenue: ${orders['revenue'].sum():,.2f}")
    print(f"Parquet file:  {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
