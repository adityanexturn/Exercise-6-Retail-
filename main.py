# Required install:
#   pip install -U "mostlyai[local]"
# Requires Python 3.10+
# NOTE: This will install PyTorch — allow ~1-2 GB download on first run.

# ============================================================
# EX 6: Multi-Table E-Commerce Synthetic Data Generation
# Using MOSTLY AI Local Mode (no server, no Docker, no API)
# Single file: main.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from scipy.stats import ks_2samp, chi2_contingency
import json
import time
import traceback
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

try:
    from mostlyai.sdk import MostlyAI
    print("[INFO] mostlyai[local] found.")
except ImportError:
    raise RuntimeError(
        "mostlyai[local] is not installed.\n"
        "Run: pip install -U \"mostlyai[local]\"\n"
        "Requires Python 3.10+"
    )

BASE_DIR   = Path(r"C:\Gen-Ai\EX_6(Data-Generation)")
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
PLOTS_DIR  = BASE_DIR / "plots"
OUTPUT_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

DATASET_NAMES = [
    "olist_customers_dataset",
    "olist_orders_dataset",
    "olist_order_items_dataset",
]

# ============================================================
# STEP 1 — DATA LOADING & INSPECTION
# ============================================================

def load_data() -> dict:
    """
    Load the three primary Olist tables from the data directory.

    Tries each file as .csv first (utf-8, then latin-1),
    falls back to .xlsx on failure.

    Returns:
        dict with keys 'customers', 'orders', 'order_items'
        mapping to their respective DataFrames.
    """
    print(f"\n[{time.strftime('%H:%M:%S')}] ── STEP 1: Loading data ──")

    key_map = {
        "olist_customers_dataset":   "customers",
        "olist_orders_dataset":      "orders",
        "olist_order_items_dataset": "order_items",
    }

    tables = {}
    for name in DATASET_NAMES:
        df = None
        # Try CSV with utf-8
        for enc in ("utf-8", "latin-1"):
            try:
                df = pd.read_csv(DATA_DIR / f"{name}.csv", encoding=enc)
                print(f"  [OK] Loaded {name}.csv (encoding={enc})")
                break
            except Exception:
                pass
        # Fallback to xlsx
        if df is None:
            try:
                df = pd.read_excel(DATA_DIR / f"{name}.xlsx")
                print(f"  [OK] Loaded {name}.xlsx")
            except Exception as e:
                raise RuntimeError(f"Could not load {name}: {e}")

        key = key_map[name]
        tables[key] = df

        print(f"\n  ── {key.upper()} ──")
        print(f"  Shape   : {df.shape}")
        print(f"  Dtypes  :\n{df.dtypes.to_string()}")
        print(f"  Nulls   :\n{df.isnull().sum().to_string()}")
        print(f"  First 3 rows:\n{df.head(3).to_string()}\n")

    print(f"[{time.strftime('%H:%M:%S')}] Data loading complete.")
    return tables


# ============================================================
# STEP 2 — DATA PREPROCESSING & CLEANING
# ============================================================

def preprocess_data(tables: dict) -> dict:
    """
    Clean and preprocess customers, orders, and order_items tables.

    Args:
        tables: dict returned by load_data()

    Returns:
        dict of cleaned DataFrames with derived columns added.
    """
    print(f"\n[{time.strftime('%H:%M:%S')}] ── STEP 2: Preprocessing ──")

    # ── Customers ──────────────────────────────────────────
    df_c = tables["customers"].copy()
    keep_c = ["customer_id", "customer_unique_id",
              "customer_zip_code_prefix", "customer_city", "customer_state"]
    df_c = df_c[[c for c in keep_c if c in df_c.columns]]
    df_c.drop_duplicates(subset=["customer_id"], inplace=True)
    df_c.dropna(subset=["customer_id"], inplace=True)
    print(f"\n  [customers] After cleaning: {df_c.shape}")
    print(df_c.describe(include="all").to_string())

    # ── Orders ─────────────────────────────────────────────
    df_o = tables["orders"].copy()
    keep_o = ["order_id", "customer_id", "order_status",
              "order_purchase_timestamp",
              "order_delivered_customer_date",
              "order_estimated_delivery_date"]
    df_o = df_o[[c for c in keep_o if c in df_o.columns]]
    df_o.dropna(subset=["order_id", "customer_id"], inplace=True)

    ts_cols = ["order_purchase_timestamp",
               "order_delivered_customer_date",
               "order_estimated_delivery_date"]
    for col in ts_cols:
        if col in df_o.columns:
            df_o[col] = pd.to_datetime(df_o[col], errors="coerce")

    # FK enforcement
    valid_cids = set(df_c["customer_id"])
    before = len(df_o)
    df_o = df_o[df_o["customer_id"].isin(valid_cids)].copy()
    print(f"\n  [orders] Dropped {before - len(df_o)} rows with invalid customer_id.")

    # Derived column
    if "order_delivered_customer_date" in df_o.columns and \
       "order_purchase_timestamp" in df_o.columns:
        df_o["delivery_delay_days"] = (
            df_o["order_delivered_customer_date"] -
            df_o["order_purchase_timestamp"]
        ).dt.days

    print(f"\n  [orders] After cleaning: {df_o.shape}")
    print(df_o.describe(include="all").to_string())

    # ── Order Items ────────────────────────────────────────
    df_i = tables["order_items"].copy()
    keep_i = ["order_id", "order_item_id", "product_id",
              "seller_id", "price", "freight_value"]
    df_i = df_i[[c for c in keep_i if c in df_i.columns]]
    df_i.dropna(subset=["order_id", "order_item_id"], inplace=True)

    valid_oids = set(df_o["order_id"])
    before = len(df_i)
    df_i = df_i[df_i["order_id"].isin(valid_oids)].copy()
    print(f"\n  [order_items] Dropped {before - len(df_i)} rows with invalid order_id.")

    df_i["price"]         = pd.to_numeric(df_i["price"],         errors="coerce").fillna(0)
    df_i["freight_value"] = pd.to_numeric(df_i["freight_value"], errors="coerce").fillna(0)
    df_i["item_total"]    = df_i["price"] + df_i["freight_value"]

    order_totals = df_i.groupby("order_id")["item_total"].sum().reset_index()
    order_totals.rename(columns={"item_total": "order_total"}, inplace=True)
    df_i = df_i.merge(order_totals, on="order_id", how="left")

    print(f"\n  [order_items] After cleaning: {df_i.shape}")
    print(df_i.describe(include="all").to_string())

    print(f"\n[{time.strftime('%H:%M:%S')}] Preprocessing complete.")
    return {"customers": df_c, "orders": df_o, "order_items": df_i}


# ============================================================
# STEP 3 — SCHEMA DEFINITION
# ============================================================

def define_schema(tables: dict) -> dict:
    """
    Build and print the multi-table schema dictionary.

    Args:
        tables: dict of cleaned DataFrames.

    Returns:
        schema dict describing primary keys, foreign keys, and column types.
    """
    print(f"\n[{time.strftime('%H:%M:%S')}] ── STEP 3: Schema Definition ──")

    schema = {
        "tables": {
            "customers": {
                "primary_key": "customer_id",
                "columns": {
                    "customer_id":              "id",
                    "customer_unique_id":        "id",
                    "customer_zip_code_prefix":  "numerical",
                    "customer_city":             "categorical",
                    "customer_state":            "categorical",
                }
            },
            "orders": {
                "primary_key": "order_id",
                "foreign_keys": [
                    {"column": "customer_id", "references": "customers.customer_id"}
                ],
                "columns": {
                    "order_id":                       "id",
                    "customer_id":                    "id",
                    "order_status":                   "categorical",
                    "order_purchase_timestamp":       "datetime",
                    "order_delivered_customer_date":  "datetime",
                    "order_estimated_delivery_date":  "datetime",
                    "delivery_delay_days":            "numerical",
                }
            },
            "order_items": {
                "primary_key": ["order_id", "order_item_id"],
                "foreign_keys": [
                    {"column": "order_id", "references": "orders.order_id"}
                ],
                "columns": {
                    "order_id":      "id",
                    "order_item_id": "numerical",
                    "product_id":    "id",
                    "seller_id":     "id",
                    "price":         "numerical",
                    "freight_value": "numerical",
                    "item_total":    "numerical",
                    "order_total":   "numerical",
                }
            }
        }
    }

    print(json.dumps(schema, indent=2))
    print(f"[{time.strftime('%H:%M:%S')}] Schema defined.")
    return schema


# ============================================================
# STEP 4 — SYNTHETIC DATA GENERATION VIA MOSTLY AI LOCAL MODE
# ============================================================

def generate_synthetic_data(tables: dict, target_orders: int = 50000) -> dict:
    """
    Train a MOSTLY AI local generator on the cleaned tables and
    generate synthetic data with referential integrity preserved.

    Args:
        tables:        dict of cleaned DataFrames (customers, orders, order_items).
        target_orders: number of synthetic orders to generate (default 50 000).

    Returns:
        dict with keys 'customers', 'orders', 'order_items' as synthetic DataFrames.

    Raises:
        RuntimeError: if mostlyai[local] is not installed or generation fails.
    """
    print(f"\n[{time.strftime('%H:%M:%S')}] ── STEP 4: Synthetic Data Generation ──")

    try:
        from mostlyai.sdk import MostlyAI
    except ImportError:
        raise RuntimeError(
            "mostlyai[local] is not installed.\n"
            "Run: pip install -U \"mostlyai[local]\"\n"
            "Requires Python 3.10+"
        )

    try:
        # ── 4a: Prepare DataFrames ─────────────────────────
        df_customers  = tables["customers"].copy()
        df_orders     = tables["orders"].copy()
        df_order_items = tables["order_items"].copy()

        # Convert datetime columns → ISO string (MOSTLY AI requirement)
        dt_cols_orders = [
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ]
        for col in dt_cols_orders:
            if col in df_orders.columns:
                df_orders[col] = (
                    df_orders[col]
                    .apply(lambda x: x.strftime('%Y-%m-%dT%H:%M:%S') if pd.notna(x) else '')
                )

        print(f"  [4a] DataFrames prepared.")
        print(f"       customers:   {df_customers.shape}")
        print(f"       orders:      {df_orders.shape}")
        print(f"       order_items: {df_order_items.shape}")

        # ── 4b: Initialize and train ───────────────────────
        print(f"\n[{time.strftime('%H:%M:%S')}]  [4b] Initialising MOSTLY AI (local=True) ...")
        mostly = MostlyAI(local=True)

        config = mostly.train(
            config={
                "name": "Olist_MultiTable",
                "tables": [
                    {
                        "name": "customers",
                        "data": df_customers,
                        "primary_key": "customer_id",
                    },
                    {
                        "name": "orders",
                        "data": df_orders,
                        "primary_key": "order_id",
                        "foreign_keys": [
                            {
                                "column": "customer_id",
                                "referenced_table": "customers",  # SDK v5.x field name
                                "is_context": True,               # required: one-to-many context
                            }
                        ],
                    },
                    {
                        "name": "order_items",
                        "data": df_order_items,
                        "foreign_keys": [
                            {
                                "column": "order_id",
                                "referenced_table": "orders",     # SDK v5.x field name
                                "is_context": True,               # required: one-to-many context
                            }
                        ],
                    },
                ],
            },
            start=True,
            wait=True,
        )
        print(f"[{time.strftime('%H:%M:%S')}]  [INFO] Generator training complete.")

        # ── 4c: Generate ───────────────────────────────────
        print(f"\n[{time.strftime('%H:%M:%S')}]  [4c] Generating {target_orders:,} synthetic orders ...")
        synthetic_data = mostly.generate(
            generator=config,
            size={"orders": target_orders},
        )

        # Support both plain dict and SyntheticDataset return types
        def _extract(sd, name):
            """Extract a DataFrame from either a dict or a SyntheticDataset."""
            if isinstance(sd, dict):
                return sd[name]
            # SyntheticDataset object — try .data() then .tables[].data
            try:
                return sd.data(name)
            except Exception:
                try:
                    return sd.tables[name].data
                except Exception:
                    return sd[name]  # last resort

        df_synth_customers   = _extract(synthetic_data, "customers")
        df_synth_orders      = _extract(synthetic_data, "orders")
        df_synth_order_items = _extract(synthetic_data, "order_items")

        # ── 4d: Validate outputs ───────────────────────────
        for tbl_name, df in [
            ("customers",   df_synth_customers),
            ("orders",      df_synth_orders),
            ("order_items", df_synth_order_items),
        ]:
            if len(df) == 0:
                raise ValueError(
                    f"Synthetic table '{tbl_name}' has 0 rows. "
                    "Generation failed — check MOSTLY AI logs."
                )
            print(f"  [4d] Synthetic {tbl_name}: {len(df):,} rows")

        # ── 4e: Return ─────────────────────────────────────
        return {
            "customers":   df_synth_customers,
            "orders":      df_synth_orders,
            "order_items": df_synth_order_items,
        }

    except (ImportError, ValueError):
        raise
    except Exception as exc:
        traceback.print_exc()
        raise RuntimeError(
            f"MOSTLY AI generation failed: {exc}\n"
            "DO NOT fall back to any other library."
        ) from exc


# ============================================================
# STEP 5 — POST-PROCESSING & CONSTRAINT ENFORCEMENT
# ============================================================

def enforce_constraints(synthetic_tables: dict) -> dict:
    """
    Enforce referential integrity, date ordering, and price constraints
    on the synthetic tables.

    Args:
        synthetic_tables: dict of synthetic DataFrames from generate_synthetic_data().

    Returns:
        Corrected dict of DataFrames.
    """
    print(f"\n[{time.strftime('%H:%M:%S')}] ── STEP 5: Constraint Enforcement ──")

    df_c = synthetic_tables["customers"].copy()
    df_o = synthetic_tables["orders"].copy()
    df_i = synthetic_tables["order_items"].copy()

    # ── Referential Integrity ──────────────────────────────
    valid_cids = set(df_c["customer_id"])
    before = len(df_o)
    df_o = df_o[df_o["customer_id"].isin(valid_cids)].copy()
    print(f"  [RI] orders:      dropped {before - len(df_o)} rows with invalid customer_id")

    valid_oids = set(df_o["order_id"])
    before = len(df_i)
    df_i = df_i[df_i["order_id"].isin(valid_oids)].copy()
    print(f"  [RI] order_items: dropped {before - len(df_i)} rows with invalid order_id")

    # ── Date Constraints ───────────────────────────────────
    for col in ["order_purchase_timestamp",
                "order_delivered_customer_date",
                "order_estimated_delivery_date"]:
        if col in df_o.columns:
            df_o[col] = pd.to_datetime(df_o[col], errors="coerce")

    if "order_delivered_customer_date" in df_o.columns and \
       "order_purchase_timestamp" in df_o.columns:
        mask = (
            df_o["order_delivered_customer_date"].notna() &
            (df_o["order_delivered_customer_date"] < df_o["order_purchase_timestamp"])
        )
        df_o.loc[mask, "order_delivered_customer_date"] += pd.Timedelta(days=7)
        print(f"  [Date] Fixed {mask.sum()} rows where delivery < purchase.")

    # ── Price Constraints ──────────────────────────────────
    df_i["price"]         = pd.to_numeric(df_i["price"],         errors="coerce").clip(lower=0).fillna(0)
    df_i["freight_value"] = pd.to_numeric(df_i["freight_value"], errors="coerce").clip(lower=0).fillna(0)
    df_i["item_total"]    = df_i["price"] + df_i["freight_value"]

    order_totals = df_i.groupby("order_id")["item_total"].sum().reset_index()
    order_totals.rename(columns={"item_total": "order_total"}, inplace=True)
    if "order_total" in df_i.columns:
        df_i.drop(columns=["order_total"], inplace=True)
    df_i = df_i.merge(order_totals, on="order_id", how="left")

    # ── Recompute delivery_delay_days from corrected dates ─
    if "order_delivered_customer_date" in df_o.columns and \
       "order_purchase_timestamp" in df_o.columns:
        df_o["delivery_delay_days"] = (
            df_o["order_delivered_customer_date"] -
            df_o["order_purchase_timestamp"]
        ).dt.days

    print(f"\n  Total synthetic customers : {len(df_c):,}")
    print(f"  Total synthetic orders    : {len(df_o):,}")
    print(f"  Total synthetic items     : {len(df_i):,}")

    print(f"[{time.strftime('%H:%M:%S')}] Constraint enforcement complete.")
    return {"customers": df_c, "orders": df_o, "order_items": df_i}

# ============================================================
# STEP 6 — EVALUATION
# ============================================================

def evaluate(real_tables: dict, synthetic_tables: dict) -> dict:
    """
    Evaluate synthetic data quality across referential integrity,
    cardinality, column fidelity, and business constraints.

    Args:
        real_tables:      dict of real cleaned DataFrames.
        synthetic_tables: dict of synthetic DataFrames.

    Returns:
        summary dict with pass/fail results for each metric.
    """
    print(f"\n[{time.strftime('%H:%M:%S')}] ── STEP 6: Evaluation ──")

    report_lines = []
    def rprint(line=""):
        print(line)
        report_lines.append(str(line))

    rprint("=" * 70)
    rprint("EVALUATION REPORT")
    rprint("=" * 70)

    summary = {}

    # ── 6A: Referential Integrity ──────────────────────────
    rprint("\n── 6A: Referential Integrity ──")
    synth_cids = set(synthetic_tables["customers"]["customer_id"])
    synth_oids = set(synthetic_tables["orders"]["order_id"])

    orders_ri = (
        synthetic_tables["orders"]["customer_id"]
        .isin(synth_cids).mean() * 100
    )
    items_ri = (
        synthetic_tables["order_items"]["order_id"]
        .isin(synth_oids).mean() * 100
    )
    rprint(f"  Orders → Customers FK: {orders_ri:.2f}%  {'PASS' if orders_ri == 100 else 'FAIL'}")
    rprint(f"  Items  → Orders    FK: {items_ri:.2f}%   {'PASS' if items_ri  == 100 else 'FAIL'}")
    summary["referential_integrity"] = {
        "orders": round(orders_ri, 2),
        "items":  round(items_ri,  2),
        "pass":   (orders_ri == 100 and items_ri == 100),
    }

    # ── 6B: Cardinality — Orders per Customer ─────────────
    rprint("\n── 6B: Cardinality — Orders per Customer ──")
    real_opc  = real_tables["orders"].groupby("customer_id")["order_id"].count()
    synth_opc = synthetic_tables["orders"].groupby("customer_id")["order_id"].count()
    ks_stat, p_value = ks_2samp(real_opc.values, synth_opc.values)
    card_pass = ks_stat < 0.10
    rprint(f"  KS statistic : {ks_stat:.4f}")
    rprint(f"  p-value      : {p_value:.4f}")
    rprint(f"  Result       : {'PASS' if card_pass else 'FAIL'} (threshold KS < 0.10)")
    summary["cardinality_ks"] = {
        "ks_stat": round(ks_stat, 4),
        "p_value": round(p_value, 4),
        "pass":    card_pass,
    }

    # ── 6C: Column-Level KS Tests (Numerical) ─────────────
    rprint("\n── 6C: Column-Level KS Tests (Numerical) ──")
    ks_cols = {
        "customers":   ["customer_zip_code_prefix"],
        "orders":      ["delivery_delay_days"],
        "order_items": ["price", "freight_value", "item_total"],
    }
    ks_results = []
    rprint(f"  {'Column':<35} {'KS stat':>8} {'p-value':>10} {'Result':>8}")
    rprint("  " + "-" * 65)
    for tbl, cols in ks_cols.items():
        for col in cols:
            try:
                r = real_tables[tbl][col].dropna().values
                s = synthetic_tables[tbl][col].dropna().values
                if len(r) > 0 and len(s) > 0:
                    k, p = ks_2samp(r, s)
                    passed = p > 0.05
                    rprint(f"  {col:<35} {k:>8.4f} {p:>10.4f} {'PASS' if passed else 'FAIL':>8}")
                    ks_results.append({"col": col, "ks": k, "p": p, "pass": passed})
            except Exception as e:
                rprint(f"  {col}: ERROR — {e}")

    # ── 6C: Column-Level Chi-Square Tests (Categorical) ───
    rprint("\n── 6C: Column-Level Chi-Square Tests (Categorical) ──")
    chi2_targets = {
        "customers": ["customer_state"],
        "orders":    ["order_status"],
    }
    chi2_results = []
    rprint(f"  {'Column':<35} {'chi2':>10} {'p-value':>10} {'Result':>8}")
    rprint("  " + "-" * 67)

    def run_chi2(real_ser, synth_ser, col_name):
        try:
            cats = pd.Index(
                real_ser.value_counts().index.tolist() +
                synth_ser.value_counts().index.tolist()
            ).unique()
            r_counts = real_ser.value_counts().reindex(cats, fill_value=0)
            s_counts = synth_ser.value_counts().reindex(cats, fill_value=0)
            ct = pd.DataFrame({"real": r_counts, "synth": s_counts})
            chi2_stat, p, _, _ = chi2_contingency(ct.T)
            passed = p > 0.05
            rprint(f"  {col_name:<35} {chi2_stat:>10.2f} {p:>10.4f} {'PASS' if passed else 'FAIL':>8}")
            return {"col": col_name, "chi2": chi2_stat, "p": p, "pass": passed}
        except Exception as e:
            rprint(f"  {col_name}: ERROR — {e}")
            return {"col": col_name, "chi2": None, "p": None, "pass": False}

    for tbl, cols in chi2_targets.items():
        for col in cols:
            if col in real_tables[tbl].columns and col in synthetic_tables[tbl].columns:
                res = run_chi2(real_tables[tbl][col], synthetic_tables[tbl][col], col)
                chi2_results.append(res)

    # Top-20 cities chi2
    if "customer_city" in real_tables["customers"].columns:
        r_city = real_tables["customers"]["customer_city"]
        s_city = synthetic_tables["customers"]["customer_city"]
        top20  = r_city.value_counts().nlargest(20).index
        res = run_chi2(
            r_city[r_city.isin(top20)],
            s_city[s_city.isin(top20)],
            "customer_city (top 20)"
        )
        chi2_results.append(res)

    all_col_results = ks_results + chi2_results
    pass_rate = (sum(1 for r in all_col_results if r["pass"]) / max(len(all_col_results), 1)) * 100
    rprint(f"\n  Overall Column KS/Chi2 Pass Rate: {pass_rate:.1f}%  "
           f"{'PASS' if pass_rate >= 75 else 'FAIL'} (target > 75%)")
    summary["column_ks_pass_rate"] = round(pass_rate, 1)

    # ── 6D: Descriptive Stats Comparison ──────────────────
    rprint("\n── 6D: Descriptive Stats Comparison ──")
    num_cols_map = {
        "customers":   ["customer_zip_code_prefix"],
        "orders":      ["delivery_delay_days"],
        "order_items": ["price", "freight_value", "item_total", "order_total"],
    }
    rprint(f"  {'Column':<28} {'Real Mean':>11} {'Synth Mean':>11} "
           f"{'Real Std':>10} {'Synth Std':>10} {'Real Med':>10} {'Synth Med':>10}")
    rprint("  " + "-" * 93)
    for tbl, cols in num_cols_map.items():
        for col in cols:
            try:
                r = pd.to_numeric(real_tables[tbl][col],      errors="coerce").dropna()
                s = pd.to_numeric(synthetic_tables[tbl][col], errors="coerce").dropna()
                rprint(
                    f"  {col:<28} {r.mean():>11.2f} {s.mean():>11.2f} "
                    f"{r.std():>10.2f} {s.std():>10.2f} "
                    f"{r.median():>10.2f} {s.median():>10.2f}"
                )
            except Exception as e:
                rprint(f"  {col}: ERROR — {e}")

    # ── 6E: Business Constraint Validation ────────────────
    rprint("\n── 6E: Business Constraint Validation ──")
    df_so = synthetic_tables["orders"].copy()
    df_si = synthetic_tables["order_items"].copy()

    for col in ["order_purchase_timestamp", "order_delivered_customer_date"]:
        if col in df_so.columns:
            df_so[col] = pd.to_datetime(df_so[col], errors="coerce")

    # Delivery date >= order date
    delivery_mask = df_so["order_delivered_customer_date"].notna()
    if delivery_mask.sum() > 0:
        valid_delivery = (
            df_so.loc[delivery_mask, "order_delivered_customer_date"] >=
            df_so.loc[delivery_mask, "order_purchase_timestamp"]
        ).mean() * 100
    else:
        valid_delivery = 100.0
    delivery_pass = valid_delivery == 100.0
    rprint(f"  Delivery >= Order date : {valid_delivery:.2f}%  {'PASS' if delivery_pass else 'FAIL'}")
    summary["delivery_constraint_pass"] = delivery_pass

    # Order total matches sum of items (within 1%)
    if "order_id" in df_si.columns and "item_total" in df_si.columns:
        item_sums  = df_si.groupby("order_id")["item_total"].sum().reset_index()
        item_sums.rename(columns={"item_total": "calc_total"}, inplace=True)
        if "order_total" in df_si.columns:
            ot = df_si[["order_id", "order_total"]].drop_duplicates()
            merged = item_sums.merge(ot, on="order_id", how="inner")
            match_pct = (
                (merged["calc_total"] - merged["order_total"]).abs()
                <= merged["order_total"].abs() * 0.01
            ).mean() * 100
        else:
            match_pct = 100.0
        total_pass = match_pct >= 99.0
        rprint(f"  Order total matches items : {match_pct:.2f}%  {'PASS' if total_pass else 'FAIL'}")
    else:
        total_pass = False
        rprint("  Order total check: SKIP (columns missing)")
    summary["order_total_constraint_pass"] = total_pass

    # Outlier check
    if "price" in df_si.columns:
        p99 = pd.to_numeric(df_si["price"], errors="coerce").quantile(0.99)
        outliers = (pd.to_numeric(df_si["price"], errors="coerce") > 3 * p99).sum()
        rprint(f"  Price outliers (> 3x 99th pct = {3*p99:.2f}): {outliers:,} items")

    summary["overall_pass"] = (
        summary["referential_integrity"]["pass"] and
        summary["cardinality_ks"]["pass"] and
        summary["column_ks_pass_rate"] >= 75 and
        summary["delivery_constraint_pass"] and
        summary["order_total_constraint_pass"]
    )

    # ── 6F: Save Evaluation Report ────────────────────────
    report_path   = BASE_DIR / "evaluation_report.txt"
    summary_path  = BASE_DIR / "evaluation_summary.json"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"\n  [6F] Report saved  → {report_path}")

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"  [6F] Summary saved → {summary_path}")

    print(f"[{time.strftime('%H:%M:%S')}] Evaluation complete.")
    return summary


# ============================================================
# STEP 7 — VISUALIZATION
# ============================================================

def visualize(real_tables: dict, synthetic_tables: dict):
    """
    Generate and save 8 comparison plots (real vs synthetic) to PLOTS_DIR.

    Args:
        real_tables:      dict of real cleaned DataFrames.
        synthetic_tables: dict of synthetic DataFrames.
    """
    print(f"\n[{time.strftime('%H:%M:%S')}] ── STEP 7: Visualization ──")
    sns.set_style("whitegrid")
    REAL_COLOR  = "#2196F3"
    SYNTH_COLOR = "#FF5722"
    DPI = 150

    def _save(fig, name):
        path = PLOTS_DIR / name
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}")

    # 1. orders_per_customer_distribution.png
    try:
        real_opc  = real_tables["orders"].groupby("customer_id")["order_id"].count()
        synth_opc = synthetic_tables["orders"].groupby("customer_id")["order_id"].count()
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(real_opc,  bins=30, alpha=0.4, color=REAL_COLOR,  label="Real",      density=True)
        ax.hist(synth_opc, bins=30, alpha=0.4, color=SYNTH_COLOR, label="Synthetic", density=True)
        real_opc.plot.kde( ax=ax, color=REAL_COLOR,  linewidth=2)
        synth_opc.plot.kde(ax=ax, color=SYNTH_COLOR, linewidth=2, linestyle="--")
        ax.set_xscale("log")
        ax.set_title("Orders per Customer Distribution")
        ax.set_xlabel("Orders per Customer (log scale)")
        ax.set_ylabel("Density")
        ax.legend()
        _save(fig, "orders_per_customer_distribution.png")
    except Exception as e:
        print(f"  [WARN] Plot 1 failed: {e}")

    # 2. price_distribution.png
    try:
        r_price = pd.to_numeric(real_tables["order_items"]["price"],      errors="coerce").dropna()
        s_price = pd.to_numeric(synthetic_tables["order_items"]["price"], errors="coerce").dropna()
        cap = r_price.quantile(0.99)
        r_price = r_price[r_price <= cap]
        s_price = s_price[s_price <= cap]
        fig, ax = plt.subplots(figsize=(10, 6))
        r_price.plot.kde(ax=ax, color=REAL_COLOR,  label="Real",      linewidth=2)
        s_price.plot.kde(ax=ax, color=SYNTH_COLOR, label="Synthetic", linewidth=2, linestyle="--")
        ax.set_xscale("log")
        ax.set_title("Item Price Distribution (clipped to 99th pct)")
        ax.set_xlabel("Price (log scale)")
        ax.set_ylabel("Density")
        ax.legend()
        _save(fig, "price_distribution.png")
    except Exception as e:
        print(f"  [WARN] Plot 2 failed: {e}")

    # 3. freight_distribution.png
    try:
        r_fv = pd.to_numeric(real_tables["order_items"]["freight_value"],      errors="coerce").dropna()
        s_fv = pd.to_numeric(synthetic_tables["order_items"]["freight_value"], errors="coerce").dropna()
        fig, ax = plt.subplots(figsize=(10, 6))
        r_fv.plot.kde(ax=ax, color=REAL_COLOR,  label="Real",      linewidth=2)
        s_fv.plot.kde(ax=ax, color=SYNTH_COLOR, label="Synthetic", linewidth=2, linestyle="--")
        ax.set_title("Freight Value Distribution")
        ax.set_xlabel("Freight Value")
        ax.set_ylabel("Density")
        ax.legend()
        _save(fig, "freight_distribution.png")
    except Exception as e:
        print(f"  [WARN] Plot 3 failed: {e}")

    # 4. order_status_distribution.png
    try:
        r_status = real_tables["orders"]["order_status"].value_counts(normalize=True) * 100
        s_status = synthetic_tables["orders"]["order_status"].value_counts(normalize=True) * 100
        cats = r_status.index.union(s_status.index)
        r_status = r_status.reindex(cats, fill_value=0)
        s_status = s_status.reindex(cats, fill_value=0)
        x = np.arange(len(cats))
        width = 0.35
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(x - width/2, r_status.values, width, label="Real",      color=REAL_COLOR,  alpha=0.8)
        ax.bar(x + width/2, s_status.values, width, label="Synthetic", color=SYNTH_COLOR, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(cats, rotation=30, ha="right")
        ax.set_title("Order Status Distribution (%)")
        ax.set_xlabel("Order Status")
        ax.set_ylabel("Proportion (%)")
        ax.legend()
        _save(fig, "order_status_distribution.png")
    except Exception as e:
        print(f"  [WARN] Plot 4 failed: {e}")

    # 5. customer_state_distribution.png
    try:
        top15 = real_tables["customers"]["customer_state"].value_counts().nlargest(15).index
        r_state = real_tables["customers"]["customer_state"].value_counts().reindex(top15, fill_value=0)
        s_state = synthetic_tables["customers"]["customer_state"].value_counts().reindex(top15, fill_value=0)
        x = np.arange(len(top15))
        width = 0.35
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(x - width/2, r_state.values, width, label="Real",      color=REAL_COLOR,  alpha=0.8)
        ax.bar(x + width/2, s_state.values, width, label="Synthetic", color=SYNTH_COLOR, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(top15, rotation=30, ha="right")
        ax.set_title("Top 15 Customer States")
        ax.set_xlabel("State")
        ax.set_ylabel("Count")
        ax.legend()
        _save(fig, "customer_state_distribution.png")
    except Exception as e:
        print(f"  [WARN] Plot 5 failed: {e}")

    # 6. delivery_delay_distribution.png
    try:
        r_dd = pd.to_numeric(real_tables["orders"].get("delivery_delay_days"),      errors="coerce").dropna()
        s_dd = pd.to_numeric(synthetic_tables["orders"].get("delivery_delay_days"), errors="coerce").dropna()
        fig, ax = plt.subplots(figsize=(10, 6))
        r_dd.plot.kde(ax=ax, color=REAL_COLOR,  label="Real",      linewidth=2)
        s_dd.plot.kde(ax=ax, color=SYNTH_COLOR, label="Synthetic", linewidth=2, linestyle="--")
        ax.set_title("Delivery Delay Distribution")
        ax.set_xlabel("Delivery Delay (days)")
        ax.set_ylabel("Density")
        ax.legend()
        _save(fig, "delivery_delay_distribution.png")
    except Exception as e:
        print(f"  [WARN] Plot 6 failed: {e}")

    # 7. ks_results_heatmap.png
    try:
        ks_cols_map = {
            "customers":   ["customer_zip_code_prefix"],
            "orders":      ["delivery_delay_days"],
            "order_items": ["price", "freight_value", "item_total"],
        }
        ks_records = []
        for tbl, cols in ks_cols_map.items():
            for col in cols:
                try:
                    r = pd.to_numeric(real_tables[tbl][col],      errors="coerce").dropna().values
                    s = pd.to_numeric(synthetic_tables[tbl][col], errors="coerce").dropna().values
                    if len(r) > 0 and len(s) > 0:
                        k, p = ks_2samp(r, s)
                        ks_records.append({"column": col, "ks_stat": k, "pass": p > 0.05})
                except Exception:
                    pass
        if ks_records:
            df_ks = pd.DataFrame(ks_records).set_index("column")
            ks_cmap = LinearSegmentedColormap.from_list("ks", ["#F44336", "#4CAF50"])
            fig, ax = plt.subplots(figsize=(10, max(4, len(df_ks) * 0.7)))
            heat_data = df_ks[["ks_stat"]].T
            sns.heatmap(
                heat_data,
                annot=True, fmt=".4f",
                cmap=ks_cmap,
                ax=ax, linewidths=0.5,
                vmin=0, vmax=0.2,
            )
            ax.set_title("KS Statistics per Column\n(green=PASS p>0.05, red=FAIL)")
            ax.set_xlabel("Column")
            ax.set_ylabel("")
            _save(fig, "ks_results_heatmap.png")
    except Exception as e:
        print(f"  [WARN] Plot 7 failed: {e}")

    # 8. order_total_distribution.png
    try:
        r_ot = pd.to_numeric(real_tables["order_items"].get("order_total"),      errors="coerce").dropna()
        s_ot = pd.to_numeric(synthetic_tables["order_items"].get("order_total"), errors="coerce").dropna()
        r_ot = r_ot[r_ot > 0]
        s_ot = s_ot[s_ot > 0]
        fig, ax = plt.subplots(figsize=(10, 6))
        r_ot.plot.kde(ax=ax, color=REAL_COLOR,  label="Real",      linewidth=2)
        s_ot.plot.kde(ax=ax, color=SYNTH_COLOR, label="Synthetic", linewidth=2, linestyle="--")
        ax.set_xscale("log")
        ax.set_title("Order Total Distribution")
        ax.set_xlabel("Order Total (log scale)")
        ax.set_ylabel("Density")
        ax.legend()
        _save(fig, "order_total_distribution.png")
    except Exception as e:
        print(f"  [WARN] Plot 8 failed: {e}")

    print(f"[{time.strftime('%H:%M:%S')}] Visualization complete.")


# ============================================================
# STEP 8 — SAVE OUTPUTS
# ============================================================

def save_outputs(synthetic_tables: dict):
    """
    Save the three synthetic DataFrames to CSV files in OUTPUT_DIR.

    Args:
        synthetic_tables: dict of synthetic DataFrames.
    """
    print(f"\n[{time.strftime('%H:%M:%S')}] ── STEP 8: Save Outputs ──")

    file_map = {
        "customers":   "synthetic_customers.csv",
        "orders":      "synthetic_orders.csv",
        "order_items": "synthetic_order_items.csv",
    }

    for key, filename in file_map.items():
        try:
            df   = synthetic_tables[key]
            path = OUTPUT_DIR / filename
            df.to_csv(path, index=False)
            size_mb = path.stat().st_size / (1024 ** 2)
            print(f"  Saved {filename}: {len(df):,} rows, {size_mb:.2f} MB → {path}")
        except Exception as e:
            print(f"  [ERROR] Could not save {filename}: {e}")

    print(f"[{time.strftime('%H:%M:%S')}] Outputs saved.")


# ============================================================
# STEP 9 — MAIN ORCHESTRATOR
# ============================================================

def main():
    """
    Orchestrate the full pipeline: load -> preprocess -> schema ->
    generate -> constrain -> evaluate -> visualize -> save.
    Prints per-step timing and total wall-clock time at the end.
    """
    print("=" * 60)
    print("EX 6: Multi-Table Synthetic Data Generation -- Olist")
    print("USING: MOSTLY AI Local Mode (mostlyai[local])")
    print("=" * 60)

    timings = {}  # step_label -> elapsed seconds

    def _run(label, fn, *args, **kwargs):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        timings[label] = time.perf_counter() - t0
        return result

    pipeline_start = time.perf_counter()

    tables           = _run("1. Load Data",            load_data)
    tables           = _run("2. Preprocess",            preprocess_data,          tables)
    schema           = _run("3. Define Schema",         define_schema,            tables)
    synthetic_tables = _run("4. Generate (MOSTLY AI)",  generate_synthetic_data,  tables, target_orders=50000)
    synthetic_tables = _run("5. Enforce Constraints",   enforce_constraints,      synthetic_tables)
    summary          = _run("6. Evaluate",              evaluate,                 tables, synthetic_tables)
    _run("7. Visualize",           visualize,    tables, synthetic_tables)
    _run("8. Save Outputs",        save_outputs, synthetic_tables)

    total_elapsed = time.perf_counter() - pipeline_start

    # Final Scorecard
    print("\n" + "=" * 60)
    print("FINAL EVALUATION SCORECARD")
    print("=" * 60)
    ri = summary["referential_integrity"]
    ck = summary["cardinality_ks"]
    print(f"Referential Integrity (orders):   {'PASS' if ri['orders']==100 else 'FAIL'} ({ri['orders']:.1f}%)")
    print(f"Referential Integrity (items):    {'PASS' if ri['items']==100 else 'FAIL'} ({ri['items']:.1f}%)")
    print(f"Orders-per-Customer KS:           {'PASS' if ck['pass'] else 'FAIL'} ({ck['ks_stat']:.4f})")
    print(f"Column KS/Chi2 Pass Rate:         {'PASS' if summary['column_ks_pass_rate']>=75 else 'FAIL'} ({summary['column_ks_pass_rate']:.1f}%)")
    print(f"Delivery Date Constraint:         {'PASS' if summary['delivery_constraint_pass'] else 'FAIL'}")
    print(f"Order Total Constraint:           {'PASS' if summary['order_total_constraint_pass'] else 'FAIL'}")
    print("=" * 60)
    print(f"OVERALL: {'PASS' if summary['overall_pass'] else 'FAIL'}")
    print("=" * 60)

    # Per-Step Timing Summary
    print("\n" + "=" * 60)
    print("PIPELINE TIMING SUMMARY")
    print("=" * 60)
    print(f"  {'Step':<32} {'Time':>10}")
    print("  " + "-" * 44)
    for step, secs in timings.items():
        m, s = divmod(secs, 60)
        if m >= 1:
            print(f"  {step:<32} {int(m)}m {s:05.2f}s")
        else:
            print(f"  {step:<32} {secs:>9.2f}s")
    print("  " + "-" * 44)
    total_m, total_s = divmod(total_elapsed, 60)
    if total_m >= 1:
        print(f"  {'TOTAL':<32} {int(total_m)}m {total_s:05.2f}s")
    else:
        print(f"  {'TOTAL':<32} {total_elapsed:>9.2f}s")
    print("=" * 60)
    print("\nAll done. Check /output and /plots folders.")


if __name__ == "__main__":
    main()

