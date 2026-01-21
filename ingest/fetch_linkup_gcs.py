"""
Fetch LinkUp Job Records from GCS Parquet Files
================================================
Reads LinkUp job records directly from GCS parquet files in the
`raw-data-2025/linkup_job_records/` bucket. This bypasses the BigQuery step
for faster iteration and local development.

Prerequisites:
1. GCS credentials configured (GOOGLE_APPLICATION_CREDENTIALS or gcloud auth)
2. Access to the raw-data-2025 bucket with linkup_job_records/ prefix

Usage:
    python ingest/fetch_linkup_gcs.py
"""
import io
import os
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from google.cloud import storage

# Load environment
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(ENV_PATH)


def require_env(name: str) -> str:
    """Get required environment variable or raise error."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing {name}. Set it in {ENV_PATH} or your shell environment.")
    return value


# QSR company name patterns to filter for (same as fetch_job_records.py)
QSR_COMPANY_PATTERNS = [
    "starbucks",
    "mcdonald",
    "chipotle",
    "domino",
    "dunkin",
    "taco bell",
    "wendy",
    "burger king",
    "subway",
    "chick-fil-a",
    "yum brands",
    "yum!",
    "inspire brands",
    "restaurant brands international",
]

# Brand normalization mapping (same as fetch_job_records.py)
COMPANY_TO_BRAND = {
    "starbucks": "STARBUCKS",
    "mcdonald": "MCDONALD'S",
    "chipotle": "CHIPOTLE",
    "domino": "DOMINO'S",
    "dunkin": "DUNKIN",
    "taco bell": "TACO BELL",
    "wendy": "WENDY'S",
    "burger king": "BURGER KING",
    "subway": "SUBWAY",
    "chick-fil-a": "CHICK-FIL-A",
    "yum brands": "TACO BELL",  # Yum owns Taco Bell, KFC, Pizza Hut
    "yum!": "TACO BELL",
    "inspire brands": "DUNKIN",  # Inspire owns Dunkin, Arby's, etc.
    "restaurant brands international": "BURGER KING",  # RBI owns BK, Tim Hortons
}


def map_to_brand(company: str) -> Optional[str]:
    """Map company name to normalized QSR brand."""
    if pd.isna(company):
        return None
    company_lower = company.lower()
    for pattern, brand in COMPANY_TO_BRAND.items():
        if pattern in company_lower:
            return brand
    return None


def fetch_linkup_from_gcs(
    bucket_name: str = None,
    prefix: str = "linkup_job_records/",
    output_path: str = None,
) -> pd.DataFrame:
    """
    Fetch LinkUp job records from GCS parquet files.

    Reads parquet files from GCS bucket, filters to QSR brands,
    and saves filtered data to local CSV.

    Args:
        bucket_name: GCS bucket name (default from GCS_BUCKET_NAME env var)
        prefix: Blob prefix for LinkUp files (default: linkup_job_records/)
        output_path: Output CSV path (default: data/job_postings_raw.csv)

    Returns:
        DataFrame with columns: brand, company_name, job_title, city, state,
                               posting_date, removal_date, job_id
    """
    # Get bucket name from env if not provided
    if bucket_name is None:
        bucket_name = require_env("GCS_BUCKET_NAME")

    # Set default output path
    if output_path is None:
        output_path = Path(__file__).resolve().parents[1] / "data" / "job_postings_raw.csv"
    else:
        output_path = Path(output_path)

    print(f"\n{'='*60}")
    print("LINKUP JOB RECORDS FROM GCS")
    print(f"{'='*60}")
    print(f"Bucket: {bucket_name}")
    print(f"Prefix: {prefix}")
    print(f"Output: {output_path}")

    # Connect to GCS
    try:
        client = storage.Client()
        bucket = client.bucket(bucket_name)
    except Exception as e:
        print(f"\nError connecting to GCS: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure GOOGLE_APPLICATION_CREDENTIALS is set, or")
        print("2. Run: gcloud auth application-default login")
        return pd.DataFrame()

    # List parquet files
    print(f"\nListing blobs with prefix '{prefix}'...")
    blobs = list(bucket.list_blobs(prefix=prefix))

    # Filter to snappy.parquet files
    parquet_blobs = [b for b in blobs if b.name.endswith('.snappy.parquet') or b.name.endswith('.parquet')]

    if not parquet_blobs:
        print(f"No parquet files found with prefix '{prefix}'")
        print(f"Found {len(blobs)} total blobs:")
        for b in blobs[:10]:
            print(f"  - {b.name}")
        return pd.DataFrame()

    print(f"Found {len(parquet_blobs)} parquet files")

    # Read and concatenate all parquet files
    all_dfs = []
    for i, blob in enumerate(parquet_blobs):
        print(f"Reading {i+1}/{len(parquet_blobs)}: {blob.name}...", end=" ")
        try:
            # Download blob to bytes and read as parquet
            content = blob.download_as_bytes()
            df = pd.read_parquet(io.BytesIO(content))
            all_dfs.append(df)
            print(f"({len(df):,} rows)")
        except Exception as e:
            print(f"Error: {e}")
            continue

    if not all_dfs:
        print("No data extracted from parquet files.")
        return pd.DataFrame()

    # Concatenate all DataFrames
    raw_df = pd.concat(all_dfs, ignore_index=True)
    print(f"\nTotal raw rows: {len(raw_df):,}")

    # Print available columns for debugging
    print(f"Available columns: {raw_df.columns.tolist()}")

    # Schema mapping per data dictionary:
    # COMPANY_NAME → company_name
    # TITLE → job_title
    # CREATED → posting_date
    # DELETE_DATE → removal_date
    # STATE → state
    # CITY → city
    # JOB_HASH → job_id
    column_mapping = {
        'COMPANY_NAME': 'company_name',
        'TITLE': 'job_title',
        'CREATED': 'posting_date',
        'DELETE_DATE': 'removal_date',
        'STATE': 'state',
        'CITY': 'city',
        'JOB_HASH': 'job_id',
    }

    # Normalize column names to uppercase for matching
    raw_df.columns = raw_df.columns.str.upper()

    # Rename columns that exist
    rename_map = {}
    for old_name, new_name in column_mapping.items():
        if old_name in raw_df.columns:
            rename_map[old_name] = new_name

    raw_df = raw_df.rename(columns=rename_map)

    # Verify we have the company_name column for filtering
    if 'company_name' not in raw_df.columns:
        print("\nError: Could not find company name column.")
        print(f"Available columns: {raw_df.columns.tolist()}")
        return pd.DataFrame()

    # Filter to QSR brands
    print("\nFiltering to QSR brands...")
    raw_df['brand'] = raw_df['company_name'].apply(map_to_brand)

    # Drop rows without a matched brand
    qsr_df = raw_df.dropna(subset=['brand'])
    print(f"QSR-filtered rows: {len(qsr_df):,}")

    if qsr_df.empty:
        print("\nNo QSR brands found in data.")
        print(f"Sample company names: {raw_df['company_name'].dropna().head(20).tolist()}")
        return pd.DataFrame()

    # Convert dates
    if 'posting_date' in qsr_df.columns:
        qsr_df['posting_date'] = pd.to_datetime(qsr_df['posting_date'], errors='coerce')
    if 'removal_date' in qsr_df.columns:
        qsr_df['removal_date'] = pd.to_datetime(qsr_df['removal_date'], errors='coerce')

    # Select and order output columns
    output_cols = ['brand', 'company_name', 'job_title', 'city', 'state', 'posting_date', 'removal_date']
    if 'job_id' in qsr_df.columns:
        output_cols.append('job_id')

    # Keep only columns that exist
    output_cols = [c for c in output_cols if c in qsr_df.columns]
    result_df = qsr_df[output_cols].copy()

    # Print summary stats
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Total QSR job postings: {len(result_df):,}")
    print(f"\nBrand distribution:")
    brand_counts = result_df['brand'].value_counts()
    for brand, count in brand_counts.items():
        print(f"  {brand}: {count:,}")

    if 'posting_date' in result_df.columns:
        date_min = result_df['posting_date'].min()
        date_max = result_df['posting_date'].max()
        print(f"\nDate range: {date_min} to {date_max}")

    # Save to CSV
    output_path.parent.mkdir(exist_ok=True)
    result_df.to_csv(output_path, index=False)
    print(f"\nSaved to: {output_path}")

    return result_df


if __name__ == "__main__":
    fetch_linkup_from_gcs()
