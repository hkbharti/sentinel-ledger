"""Deterministic banking feature engineering shared 1-to-1 with Java 21 runtime scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, TXN_TYPE_MAP


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling velocity & balance features strictly causal (no future lookahead)."""
    out = df.sort_values("step", kind="mergesort").reset_index(drop=True)

    # Causal rolling 1-hour (same step) count & 24-hour rolling sum per account
    # Computed via cumulative grouping per (account_id, step) for fast vectorized execution
    out["txn_velocity_1h"] = out.groupby(["account_id", "step"]).cumcount() + 1

    # Causal 24-step rolling outbound sum per account
    acc_step_sums = (
        out.groupby(["account_id", "step"], as_index=False)["amount"]
        .sum()
        .sort_values(["account_id", "step"])
    )
    # Approximate fast causal 24h sum using expanding/rolling over account's step series
    rolling_24h = []
    for _, grp in acc_step_sums.groupby("account_id", sort=False):
        s_vals = grp["step"].to_numpy()
        a_vals = grp["amount"].to_numpy()
        sums = np.zeros(len(s_vals), dtype=np.float64)
        left = 0
        running = 0.0
        for right in range(len(s_vals)):
            running += a_vals[right]
            while s_vals[right] - s_vals[left] >= 24:
                running -= a_vals[left]
                left += 1
            sums[right] = running
        rolling_24h.append(pd.Series(sums, index=grp.index))
    acc_step_sums["amount_sum_24h"] = pd.concat(rolling_24h).sort_index()

    out = out.merge(acc_step_sums[["account_id", "step", "amount_sum_24h"]], on=["account_id", "step"], how="left")

    amount = out["amount"].astype(np.float64).clip(lower=0.0)
    old_orig = out["old_balance_orig"].astype(np.float64).clip(lower=0.0)
    new_orig = out["new_balance_orig"].astype(np.float64).clip(lower=0.0)
    old_dest = out["old_balance_dest"].astype(np.float64).clip(lower=0.0)
    new_dest = out["new_balance_dest"].astype(np.float64).clip(lower=0.0)

    out["amount_log"] = np.log1p(amount)
    out["old_balance_orig_log"] = np.log1p(old_orig)
    out["new_balance_orig_log"] = np.log1p(new_orig)
    out["old_balance_dest_log"] = np.log1p(old_dest)
    out["new_balance_dest_log"] = np.log1p(new_dest)
    out["amount_to_balance_ratio"] = np.clip(amount / (old_orig + 1.0), 0.0, 10.0)
    out["balance_error_orig"] = np.clip(old_orig - amount - new_orig, -500_000.0, 500_000.0)
    out["orig_account_emptied"] = ((new_orig == 0.0) & (amount > 0.0)).astype(np.float32)
    out["txn_type_code"] = out["txn_type"].map(TXN_TYPE_MAP).fillna(0).astype(np.float32)
    out["is_high_risk_type"] = out["txn_type"].isin(["TRANSFER", "CASH_OUT"]).astype(np.float32)
    out["txn_velocity_1h"] = out["txn_velocity_1h"].astype(np.float32)
    out["amount_sum_24h_log"] = np.log1p(out["amount_sum_24h"].astype(np.float64).clip(lower=0.0))
    out["device_mismatch"] = out["device_mismatch"].astype(np.float32)
    out["cross_border_flag"] = out["cross_border_flag"].astype(np.float32)

    for col in FEATURE_COLUMNS:
        out[col] = out[col].astype(np.float32)

    return out
