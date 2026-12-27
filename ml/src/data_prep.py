"""Dataset loader (real PaySim CSV when present) + realistic deterministic PaySim-schema generator."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import DATA_RAW_DIR


def load_or_generate_dataset(csv_path: Path | None = None, n_rows: int = 60_000, seed: int = 42) -> tuple[pd.DataFrame, str]:
    """Load real PaySim CSV if available; otherwise generate a realistic PaySim-schema banking ledger."""
    candidate = csv_path or (DATA_RAW_DIR / "paysim.csv")
    if candidate.exists():
        df = pd.read_csv(candidate)
        required = {"step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFraud"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"PaySim CSV missing columns: {sorted(missing)}")
        df = df.rename(
            columns={
                "type": "txn_type",
                "nameOrig": "account_id",
                "oldbalanceOrg": "old_balance_orig",
                "newbalanceOrig": "new_balance_orig",
                "oldbalanceDest": "old_balance_dest",
                "newbalanceDest": "new_balance_dest",
                "isFraud": "is_fraud",
            }
        )
        # Deterministic enrichment for device/cross-border signals if absent in raw PaySim
        rng = np.random.default_rng(seed)
        if "device_mismatch" not in df.columns:
            p_dev = np.where(df["is_fraud"] == 1, 0.62, 0.04)
            df["device_mismatch"] = (rng.random(len(df)) < p_dev).astype(int)
        if "cross_border_flag" not in df.columns:
            p_xb = np.where(df["is_fraud"] == 1, 0.55, 0.06)
            df["cross_border_flag"] = (rng.random(len(df)) < p_xb).astype(int)
        return df.sort_values("step").reset_index(drop=True), f"paysim_csv:{candidate.name}"

    return generate_paysim_like_dataset(n_rows=n_rows, seed=seed), f"synthetic_paysim_v1:{n_rows}"


def generate_paysim_like_dataset(n_rows: int = 60_000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic 31-day (744 hourly steps) imbalanced banking ledger with PaySim semantics.

    Includes overlapping legitimate high-value transfers, occasional false alarms, velocity bursts,
    account-takeover drains, and pass-through cash-outs so evaluation metrics stay realistic.
    """
    rng = np.random.default_rng(seed)

    # 31 days * 24 hours = 744 hourly steps
    steps = np.sort(rng.integers(1, 745, size=n_rows))
    n_accounts = max(2_500, n_rows // 15)
    account_ids = np.array([f"ACC-{i:05d}" for i in rng.integers(1, n_accounts + 1, size=n_rows)])

    txn_types = rng.choice(
        ["PAYMENT", "CASH_OUT", "CASH_IN", "TRANSFER", "DEBIT"],
        size=n_rows,
        p=[0.35, 0.32, 0.21, 0.10, 0.02],
    )

    # Realistic log-normal starting balances and transaction amounts
    old_bal_orig = np.round(np.exp(rng.normal(7.8, 1.5, size=n_rows)), 2)
    old_bal_dest = np.round(np.exp(rng.normal(8.2, 1.6, size=n_rows)), 2)
    amount = np.round(np.minimum(np.exp(rng.normal(5.3, 1.35, size=n_rows)), 250_000.0), 2)

    is_credit = txn_types == "CASH_IN"
    new_bal_orig = np.where(is_credit, old_bal_orig + amount, np.maximum(0.0, old_bal_orig - amount))
    new_bal_dest = np.where(is_credit, np.maximum(0.0, old_bal_dest - amount), old_bal_dest + amount)

    device_mismatch = (rng.random(n_rows) < 0.035).astype(int)
    cross_border = (rng.random(n_rows) < 0.055).astype(int)
    is_fraud = np.zeros(n_rows, dtype=int)

    # Inject ~1.4% realistic fraud patterns across TRANSFER and CASH_OUT channels
    n_fraud = int(n_rows * 0.014)
    fraud_indices = rng.choice(n_rows, size=n_fraud, replace=False)

    for idx in fraud_indices:
        pattern = rng.choice(["account_takeover", "velocity_drain", "stealth_cashout"], p=[0.45, 0.35, 0.20])
        is_fraud[idx] = 1
        txn_types[idx] = rng.choice(["TRANSFER", "CASH_OUT"], p=[0.55, 0.45])

        if pattern == "account_takeover":
            bal = float(np.round(np.exp(rng.normal(9.1, 0.9)), 2))
            old_bal_orig[idx] = bal
            drain_ratio = float(rng.uniform(0.88, 1.0))
            amt = float(np.round(bal * drain_ratio, 2))
            amount[idx] = amt
            new_bal_orig[idx] = 0.0 if drain_ratio > 0.94 else float(np.round(bal - amt, 2))
            new_bal_dest[idx] = old_bal_dest[idx] + (amt if rng.random() < 0.4 else 0.0)
            device_mismatch[idx] = int(rng.random() < 0.78)
            cross_border[idx] = int(rng.random() < 0.68)
        elif pattern == "velocity_drain":
            # Cluster into same account & hour to create real rolling velocity spikes
            bal = float(np.round(np.exp(rng.normal(8.6, 0.8)), 2))
            old_bal_orig[idx] = bal
            amt = float(np.round(bal * rng.uniform(0.35, 0.85), 2))
            amount[idx] = amt
            new_bal_orig[idx] = float(np.round(max(0.0, bal - amt), 2))
            new_bal_dest[idx] = old_bal_dest[idx] + amt
            device_mismatch[idx] = int(rng.random() < 0.50)
            cross_border[idx] = int(rng.random() < 0.42)
            # Assign nearby row to same account/step to form genuine burst
            if idx > 2 and is_fraud[idx - 1] == 0:
                account_ids[idx - 1] = account_ids[idx]
                steps[idx - 1] = steps[idx]
            if idx > 4 and is_fraud[idx - 2] == 0:
                account_ids[idx - 2] = account_ids[idx]
                steps[idx - 2] = steps[idx]
        else:
            # Harder stealth fraud (smaller drain, fewer obvious device flags)
            bal = float(np.round(np.exp(rng.normal(8.2, 1.0)), 2))
            old_bal_orig[idx] = bal
            amt = float(np.round(bal * rng.uniform(0.25, 0.60), 2))
            amount[idx] = amt
            new_bal_orig[idx] = float(np.round(bal - amt, 2))
            new_bal_dest[idx] = old_bal_dest[idx] + amt
            device_mismatch[idx] = int(rng.random() < 0.30)
            cross_border[idx] = int(rng.random() < 0.35)

    # Also add ~0.5% legitimate high-value / balance-clearing transactions (hard negatives!)
    legit_hard_idx = rng.choice(np.where(is_fraud == 0)[0], size=int(n_rows * 0.005), replace=False)
    for idx in legit_hard_idx:
        txn_types[idx] = "TRANSFER"
        amt = float(np.round(old_bal_orig[idx] * rng.uniform(0.75, 0.98), 2))
        amount[idx] = amt
        new_bal_orig[idx] = float(np.round(max(0.0, old_bal_orig[idx] - amt), 2))
        new_bal_dest[idx] = old_bal_dest[idx] + amt

    df = pd.DataFrame(
        {
            "step": steps,
            "account_id": account_ids,
            "txn_type": txn_types,
            "amount": amount,
            "old_balance_orig": old_bal_orig,
            "new_balance_orig": new_bal_orig,
            "old_balance_dest": old_bal_dest,
            "new_balance_dest": new_bal_dest,
            "device_mismatch": device_mismatch,
            "cross_border_flag": cross_border,
            "is_fraud": is_fraud,
        }
    )
    return df.sort_values("step", kind="mergesort").reset_index(drop=True)


def split_chronological(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Leakage-free chronological 70% / 15% / 15% split by hourly step boundary."""
    steps = np.sort(df["step"].unique())
    t1 = steps[int(len(steps) * 0.70)]
    t2 = steps[int(len(steps) * 0.85)]

    train_df = df[df["step"] <= t1].copy()
    val_df = df[(df["step"] > t1) & (df["step"] <= t2)].copy()
    test_df = df[df["step"] > t2].copy()
    return train_df, val_df, test_df
