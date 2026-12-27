'use client';

import { useState } from 'react';
import { X } from 'lucide-react';
import type { ScoreTransactionRequest } from '@/lib/api';

interface CustomTxnModalProps {
  open: boolean;
  submitting: boolean;
  onClose: () => void;
  onSubmit: (payload: ScoreTransactionRequest) => Promise<void>;
}

export function CustomTxnModal({ open, submitting, onClose, onSubmit }: CustomTxnModalProps) {
  const [accountId, setAccountId] = useState('ACC-5521');
  const [txnType, setTxnType] = useState<ScoreTransactionRequest['txnType']>('TRANSFER');
  const [amount, setAmount] = useState('8500');
  const [oldBalanceOrig, setOldBalanceOrig] = useState('8600');
  const [merchantCountry, setMerchantCountry] = useState('RO');
  const [deviceMismatch, setDeviceMismatch] = useState(true);
  const [velocity1h, setVelocity1h] = useState('3');

  if (!open) return null;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const amt = Math.max(0.01, Number(amount) || 0.01);
    const oldOrig = Math.max(0, Number(oldBalanceOrig) || 0);
    const newOrig = txnType === 'CASH_IN' ? oldOrig + amt : Math.max(0, oldOrig - amt);
    const vel = Math.max(1, Number(velocity1h) || 1);

    await onSubmit({
      accountId: accountId.trim() || 'ACC-5521',
      txnType,
      amount: amt,
      oldBalanceOrig: oldOrig,
      newBalanceOrig: newOrig,
      oldBalanceDest: 500,
      newBalanceDest: 500 + amt,
      merchantCountry: merchantCountry.trim().toUpperCase() || 'IN',
      deviceMismatch,
      overrideVelocity1h: vel,
      overrideAmountSum24h: amt * vel,
    });
  }

  return (
    <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/45 p-4" onClick={onClose}>
      <div
        className="w-full max-w-md rounded-xl border border-[var(--border)] bg-[var(--surface)] shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-[var(--border)] px-5 py-4">
          <div>
            <h2 className="text-sm font-semibold text-[var(--ink)]">Score Custom Transaction</h2>
            <p className="text-xs text-[var(--muted)]">Run live Java 21 ONNX inference on custom inputs</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close modal"
            className="cursor-pointer rounded-lg p-1.5 text-[var(--muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4 p-5 text-xs">
          <div className="grid grid-cols-2 gap-3">
            <label className="space-y-1">
              <span className="font-medium text-[var(--muted)]">Account ID</span>
              <input
                value={accountId}
                onChange={(e) => setAccountId(e.target.value)}
                className="font-mono-nums w-full rounded-lg border border-[var(--border)] bg-[var(--canvas)] px-3 py-2 text-[var(--ink)] outline-none focus:border-[var(--brand)]"
                required
              />
            </label>
            <label className="space-y-1">
              <span className="font-medium text-[var(--muted)]">Channel Type</span>
              <select
                value={txnType}
                onChange={(e) => setTxnType(e.target.value as ScoreTransactionRequest['txnType'])}
                className="w-full rounded-lg border border-[var(--border)] bg-[var(--canvas)] px-3 py-2 text-[var(--ink)] outline-none focus:border-[var(--brand)]"
              >
                <option value="TRANSFER">TRANSFER</option>
                <option value="CASH_OUT">CASH_OUT</option>
                <option value="PAYMENT">PAYMENT</option>
                <option value="DEBIT">DEBIT</option>
                <option value="CASH_IN">CASH_IN</option>
              </select>
            </label>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <label className="space-y-1">
              <span className="font-medium text-[var(--muted)]">Amount (USD)</span>
              <input
                type="number"
                step="0.01"
                min="0.01"
                value={amount}
                onChange={(e) => setAmount(e.target.value)}
                className="font-mono-nums w-full rounded-lg border border-[var(--border)] bg-[var(--canvas)] px-3 py-2 text-[var(--ink)] outline-none focus:border-[var(--brand)]"
                required
              />
            </label>
            <label className="space-y-1">
              <span className="font-medium text-[var(--muted)]">Starting Balance (USD)</span>
              <input
                type="number"
                step="0.01"
                min="0"
                value={oldBalanceOrig}
                onChange={(e) => setOldBalanceOrig(e.target.value)}
                className="font-mono-nums w-full rounded-lg border border-[var(--border)] bg-[var(--canvas)] px-3 py-2 text-[var(--ink)] outline-none focus:border-[var(--brand)]"
                required
              />
            </label>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <label className="space-y-1">
              <span className="font-medium text-[var(--muted)]">Country Code</span>
              <input
                value={merchantCountry}
                maxLength={4}
                onChange={(e) => setMerchantCountry(e.target.value)}
                placeholder="IN, US, RO, NG"
                className="font-mono-nums w-full rounded-lg border border-[var(--border)] bg-[var(--canvas)] px-3 py-2 uppercase text-[var(--ink)] outline-none focus:border-[var(--brand)]"
              />
            </label>
            <label className="space-y-1">
              <span className="font-medium text-[var(--muted)]">1h Txn Velocity</span>
              <input
                type="number"
                min="1"
                max="50"
                value={velocity1h}
                onChange={(e) => setVelocity1h(e.target.value)}
                className="font-mono-nums w-full rounded-lg border border-[var(--border)] bg-[var(--canvas)] px-3 py-2 text-[var(--ink)] outline-none focus:border-[var(--brand)]"
              />
            </label>
          </div>

          <label className="flex cursor-pointer items-center gap-2.5 rounded-lg border border-[var(--border)] bg-[var(--canvas)] px-3 py-2.5">
            <input
              type="checkbox"
              checked={deviceMismatch}
              onChange={(e) => setDeviceMismatch(e.target.checked)}
              className="h-4 w-4 accent-[var(--brand)]"
            />
            <span className="text-[var(--ink)]">Unrecognized / new device fingerprint</span>
          </label>

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="cursor-pointer rounded-lg border border-[var(--border)] px-3.5 py-2 font-medium text-[var(--muted)] hover:bg-[var(--surface-subtle)]"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="cursor-pointer rounded-lg bg-[var(--brand)] px-4 py-2 font-medium text-white hover:bg-[var(--brand-hover)] disabled:opacity-60"
            >
              {submitting ? 'Scoring...' : 'Run ONNX Score'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
