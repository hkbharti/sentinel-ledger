'use client';

import { useCallback, useEffect, useMemo, useState } from 'react';
import { Activity, AlertTriangle, ArrowRight, Plus, RefreshCw, Search, ShieldAlert, Zap } from 'lucide-react';
import {
  api,
  formatCurrency,
  formatTimeAgo,
  type AlertDetailResponse,
  type DriftReportResponse,
  type MonitoringSummaryResponse,
  type ScoreTransactionRequest,
  type TransactionSummary,
} from '@/lib/api';
import { AlertDrawer } from './alert-drawer';
import { CustomTxnModal } from './custom-txn-modal';
import { DecisionBadge } from './decision-badge';

const FILTERS = ['ALL', 'BLOCK', 'REVIEW', 'APPROVE'] as const;

export function LiveConsole() {
  const [transactions, setTransactions] = useState<TransactionSummary[]>([]);
  const [monitoring, setMonitoring] = useState<MonitoringSummaryResponse | null>(null);
  const [drift, setDrift] = useState<DriftReportResponse | null>(null);
  const [filter, setFilter] = useState<(typeof FILTERS)[number]>('ALL');
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(true);
  const [simulating, setSimulating] = useState<string | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  const [customModalOpen, setCustomModalOpen] = useState(false);
  const [customSubmitting, setCustomSubmitting] = useState(false);

  const [selectedDetail, setSelectedDetail] = useState<AlertDetailResponse | null>(null);
  const [drawerLoading, setDrawerLoading] = useState(false);
  const [sarLoading, setSarLoading] = useState(false);
  const [dispositionLoading, setDispositionLoading] = useState(false);

  const refreshAll = useCallback(async () => {
    try {
      const [txns, summary, driftRep] = await Promise.all([
        api.listTransactions('ALL', 50),
        api.getMonitoringSummary(),
        api.getDriftReport(false),
      ]);
      setTransactions(txns);
      setMonitoring(summary);
      setDrift(driftRep);
      setApiError(null);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Unable to reach SentinelLedger Java API');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  async function openAlert(assessmentId: number) {
    setDrawerLoading(true);
    try {
      const detail = await api.getAlertDetail(assessmentId);
      setSelectedDetail(detail);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Failed to load alert detail');
    } finally {
      setDrawerLoading(false);
    }
  }

  async function handleSimulate(scenario: 'normal' | 'velocity' | 'cross_border' | 'takeover') {
    setSimulating(scenario);
    try {
      const created = await api.simulateScenario(scenario);
      await refreshAll();
      await openAlert(created.assessmentId);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Simulation failed');
    } finally {
      setSimulating(null);
    }
  }

  async function handleCustomSubmit(payload: ScoreTransactionRequest) {
    setCustomSubmitting(true);
    try {
      const created = await api.scoreTransaction(payload);
      setCustomModalOpen(false);
      await refreshAll();
      await openAlert(created.assessmentId);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Custom scoring failed');
    } finally {
      setCustomSubmitting(false);
    }
  }

  async function handleGenerateSar() {
    if (!selectedDetail) return;
    setSarLoading(true);
    try {
      const sar = await api.generateSarDraft(selectedDetail.summary.assessmentId);
      setSelectedDetail({ ...selectedDetail, latestSar: sar });
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'SAR draft generation failed');
    } finally {
      setSarLoading(false);
    }
  }

  async function handleDisposition(status: 'CONFIRMED_FRAUD' | 'FALSE_POSITIVE') {
    if (!selectedDetail) return;
    setDispositionLoading(true);
    try {
      await api.recordDisposition(selectedDetail.summary.assessmentId, status);
      const updated = await api.getAlertDetail(selectedDetail.summary.assessmentId);
      setSelectedDetail(updated);
      await refreshAll();
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Failed to record disposition');
    } finally {
      setDispositionLoading(false);
    }
  }

  const filteredTxns = useMemo(() => {
    const q = query.trim().toLowerCase();
    return transactions.filter((t) => {
      if (filter !== 'ALL' && t.decision !== filter) return false;
      if (!q) return true;
      return (
        t.externalTxnId.toLowerCase().includes(q) ||
        t.accountId.toLowerCase().includes(q) ||
        t.txnType.toLowerCase().includes(q) ||
        t.merchantCountry.toLowerCase().includes(q)
      );
    });
  }, [transactions, filter, query]);

  const flaggedCount = (monitoring?.blockedCount ?? 0) + (monitoring?.reviewCount ?? 0);
  const flaggedPct = monitoring && monitoring.totalScored > 0 ? ((flaggedCount / monitoring.totalScored) * 100).toFixed(1) : '0.0';

  return (
    <div className="space-y-6">
      {/* Connection Warning Banner (only if API offline) */}
      {apiError && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--warning)]/40 bg-[var(--warning-bg)] px-4 py-3 text-xs text-[var(--ink)]">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-[var(--warning)]" />
            <span>
              Backend API (<code className="font-mono-nums">{api.baseUrl}</code>) is currently waking up or offline. Start the Java 21 API or click retry.
            </span>
          </div>
          <button
            type="button"
            onClick={() => void refreshAll()}
            className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-2.5 py-1 font-medium"
          >
            <RefreshCw className="h-3 w-3" />
            Retry
          </button>
        </div>
      )}

      {/* 1-Click Scenario Simulator Strip */}
      <section className="flex flex-col justify-between gap-4 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4 sm:flex-row sm:items-center sm:p-5">
        <div>
          <h1 className="text-base font-semibold tracking-tight text-[var(--ink)]">Live Fraud Scoring Console</h1>
          <p className="mt-0.5 text-xs text-[var(--muted)]">
            Trigger a simulated banking transaction to run real-time Java 21 ONNX inference, TreeSHAP explanations, and Hybrid RAG SAR drafting.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={simulating !== null}
            onClick={() => void handleSimulate('normal')}
            className="cursor-pointer rounded-lg border border-[var(--border)] bg-[var(--canvas)] px-3 py-1.5 text-xs font-medium text-[var(--ink)] transition hover:bg-[var(--surface-subtle)] disabled:opacity-60"
          >
            {simulating === 'normal' ? 'Scoring...' : '+ Normal Payment'}
          </button>
          <button
            type="button"
            disabled={simulating !== null}
            onClick={() => void handleSimulate('velocity')}
            className="cursor-pointer rounded-lg border border-[var(--warning)]/50 bg-[var(--warning-bg)] px-3 py-1.5 text-xs font-medium text-[var(--warning)] transition hover:opacity-85 disabled:opacity-60"
          >
            {simulating === 'velocity' ? 'Scoring...' : '+ Velocity Spike'}
          </button>
          <button
            type="button"
            disabled={simulating !== null}
            onClick={() => void handleSimulate('takeover')}
            className="cursor-pointer rounded-lg bg-[var(--brand)] px-3 py-1.5 text-xs font-medium text-white transition hover:bg-[var(--brand-hover)] disabled:opacity-60"
          >
            {simulating === 'takeover' ? 'Scoring...' : '+ Account Takeover'}
          </button>
          <button
            type="button"
            onClick={() => setCustomModalOpen(true)}
            className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-xs font-medium text-[var(--muted)] transition hover:text-[var(--ink)]"
          >
            <Plus className="h-3.5 w-3.5" />
            Custom
          </button>
        </div>
      </section>

      {/* 4 Clean KPI Cards */}
      <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4">
          <div className="flex items-center justify-between text-xs text-[var(--muted)]">
            <span>Transactions Scored</span>
            <Activity className="h-4 w-4 text-[var(--brand)]" />
          </div>
          <div className="font-mono-nums mt-1.5 text-2xl font-bold text-[var(--ink)]">
            {monitoring ? monitoring.totalScored.toLocaleString() : '—'}
          </div>
          <div className="mt-1 text-xs text-[var(--muted)]">In-process JVM ONNX</div>
        </div>

        <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4">
          <div className="flex items-center justify-between text-xs text-[var(--muted)]">
            <span>Blocked / Review</span>
            <ShieldAlert className="h-4 w-4 text-[var(--danger)]" />
          </div>
          <div className="font-mono-nums mt-1.5 text-2xl font-bold text-[var(--ink)]">
            {monitoring ? flaggedCount.toLocaleString() : '—'}
          </div>
          <div className="mt-1 text-xs text-[var(--muted)]">{flaggedPct}% flagged rate</div>
        </div>

        <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4">
          <div className="flex items-center justify-between text-xs text-[var(--muted)]">
            <span>P99 Scoring Latency</span>
            <Zap className="h-4 w-4 text-[var(--success)]" />
          </div>
          <div className="font-mono-nums mt-1.5 text-2xl font-bold text-[var(--ink)]">
            {monitoring ? `${monitoring.p99LatencyMs.toFixed(2)} ms` : '—'}
          </div>
          <div className="mt-1 text-xs text-[var(--success)]">Target &lt; 25 ms SLA</div>
        </div>

        <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4">
          <div className="flex items-center justify-between text-xs text-[var(--muted)]">
            <span>Feature Drift (Max PSI)</span>
            <AlertTriangle className="h-4 w-4 text-[var(--muted)]" />
          </div>
          <div className="font-mono-nums mt-1.5 text-2xl font-bold text-[var(--ink)]">
            {drift ? drift.maxPsi.toFixed(2) : '—'}
          </div>
          <div
            className="mt-1 text-xs font-medium"
            style={{
              color:
                drift?.overallStatus === 'DRIFT_ALERT'
                  ? 'var(--danger)'
                  : drift?.overallStatus === 'MONITOR'
                    ? 'var(--warning)'
                    : 'var(--success)',
            }}
          >
            {drift ? drift.overallStatus.replace('_', ' ') : 'Checking baseline...'}
          </div>
        </div>
      </section>

      {/* Transaction Feed Card */}
      <section className="overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--surface)]">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] px-4 py-3.5 sm:px-5">
          <div>
            <h2 className="text-sm font-semibold text-[var(--ink)]">Recent Banking Transactions</h2>
            <p className="text-xs text-[var(--muted)]">Click any row to open TreeSHAP explainability &amp; SAR Copilot</p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--muted)]" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search TXN / Account..."
                className="w-44 rounded-lg border border-[var(--border)] bg-[var(--canvas)] py-1.5 pr-3 pl-8 text-xs text-[var(--ink)] outline-none focus:border-[var(--brand)]"
              />
            </div>
            <div className="flex items-center gap-1 rounded-lg border border-[var(--border)] bg-[var(--canvas)] p-0.5 text-xs">
              {FILTERS.map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setFilter(f)}
                  className={`cursor-pointer rounded-md px-2.5 py-1 font-medium transition ${
                    filter === f ? 'bg-[var(--brand)] text-white' : 'text-[var(--muted)] hover:text-[var(--ink)]'
                  }`}
                >
                  {f === 'ALL' ? 'All' : f.charAt(0) + f.slice(1).toLowerCase()}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--border)] bg-[var(--canvas)] text-[var(--muted)]">
                <th className="px-4 py-2.5 font-medium sm:px-5">Transaction / Account</th>
                <th className="px-4 py-2.5 font-medium">Type &amp; Amount</th>
                <th className="px-4 py-2.5 font-medium">Fraud Risk</th>
                <th className="px-4 py-2.5 font-medium">Decision</th>
                <th className="px-4 py-2.5 font-medium">Latency</th>
                <th className="px-4 py-2.5 text-right font-medium sm:px-5">Inspect</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {loading ? (
                <tr>
                  <td colSpan={6} className="px-5 py-10 text-center text-[var(--muted)]">
                    Loading live transactions from Java 21 API...
                  </td>
                </tr>
              ) : filteredTxns.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-5 py-10 text-center text-[var(--muted)]">
                    No matching transactions. Click a simulation button above to score one now.
                  </td>
                </tr>
              ) : (
                filteredTxns.map((t) => (
                  <tr
                    key={t.assessmentId}
                    onClick={() => void openAlert(t.assessmentId)}
                    className="cursor-pointer transition hover:bg-[var(--surface-subtle)]/70"
                  >
                    <td className="px-4 py-3 sm:px-5">
                      <div className="font-mono-nums font-semibold text-[var(--ink)]">{t.externalTxnId}</div>
                      <div className="text-[var(--muted)]">
                        {t.accountId} • {t.merchantCountry} • {formatTimeAgo(t.evaluatedAt)}
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <div className="font-mono-nums font-semibold text-[var(--ink)]">{formatCurrency(t.amount)}</div>
                      <div className="text-[var(--muted)]">{t.txnType}</div>
                    </td>
                    <td className="font-mono-nums px-4 py-3 font-semibold text-[var(--ink)]">
                      {(t.fraudProbability * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-3">
                      <DecisionBadge decision={t.decision} />
                    </td>
                    <td className="font-mono-nums px-4 py-3 text-[var(--muted)]">{t.inferenceMs.toFixed(2)} ms</td>
                    <td className="px-4 py-3 text-right sm:px-5">
                      <span className="inline-flex items-center gap-1 font-medium text-[var(--brand)]">
                        Inspect
                        <ArrowRight className="h-3.5 w-3.5" />
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      <CustomTxnModal
        open={customModalOpen}
        submitting={customSubmitting}
        onClose={() => setCustomModalOpen(false)}
        onSubmit={handleCustomSubmit}
      />

      <AlertDrawer
        detail={selectedDetail}
        loading={drawerLoading}
        sarLoading={sarLoading}
        dispositionLoading={dispositionLoading}
        onClose={() => setSelectedDetail(null)}
        onGenerateSar={handleGenerateSar}
        onDisposition={handleDisposition}
      />
    </div>
  );
}
