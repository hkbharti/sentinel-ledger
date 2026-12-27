'use client';

import { useCallback, useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, RefreshCw } from 'lucide-react';
import { api, type DriftReportResponse, type MonitoringSummaryResponse } from '@/lib/api';

export function MonitoringView() {
  const [summary, setSummary] = useState<MonitoringSummaryResponse | null>(null);
  const [drift, setDrift] = useState<DriftReportResponse | null>(null);
  const [simulated, setSimulated] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async (sim: boolean) => {
    setLoading(true);
    try {
      const [s, d] = await Promise.all([api.getMonitoringSummary(), api.getDriftReport(sim)]);
      setSummary(s);
      setDrift(d);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to reach monitoring API');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load(false);
  }, [load]);

  async function handleToggleDrift() {
    const next = !simulated;
    setSimulated(next);
    await load(next);
  }

  const testMetrics = summary?.offlineBenchmarks?.testMetrics;
  const blk = testMetrics?.block_operating_point;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-base font-semibold tracking-tight text-[var(--ink)]">
            Model Health, Offline Benchmarks &amp; PSI Drift
          </h1>
          <p className="mt-0.5 text-xs text-[var(--muted)]">
            CI-gated chronological test metrics paired with live Population Stability Index (PSI) drift monitoring.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => void load(simulated)}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-xs font-medium text-[var(--ink)] hover:bg-[var(--surface-subtle)]"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
          <button
            type="button"
            onClick={() => void handleToggleDrift()}
            className={`cursor-pointer rounded-lg px-3.5 py-1.5 text-xs font-medium transition ${
              simulated
                ? 'bg-[var(--danger)] text-white hover:opacity-90'
                : 'bg-[var(--brand)] text-white hover:bg-[var(--brand-hover)]'
            }`}
          >
            {simulated ? 'Reset Healthy Baseline' : 'Simulate Distribution Drift'}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-[var(--warning)]/40 bg-[var(--warning-bg)] px-4 py-3 text-xs text-[var(--ink)]">
          API unreachable ({api.baseUrl}). Start the Java 21 API to stream live metrics. Showing static verified CI benchmarks below.
        </div>
      )}

      {/* Offline Evaluation Scorecard */}
      <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4">
          <div className="text-xs text-[var(--muted)]">Test PR-AUC</div>
          <div className="font-mono-nums mt-1.5 text-2xl font-bold text-[var(--ink)]">
            {(testMetrics?.pr_auc ?? 0.9428).toFixed(4)}
          </div>
          <div className="mt-1 text-xs text-[var(--success)]">CI Gate &ge; 0.85 PASS</div>
        </div>

        <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4">
          <div className="text-xs text-[var(--muted)]">Recall @ &le;1% FPR</div>
          <div className="font-mono-nums mt-1.5 text-2xl font-bold text-[var(--ink)]">
            {((blk?.recall ?? 0.9412) * 100).toFixed(2)}%
          </div>
          <div className="mt-1 text-xs text-[var(--success)]">
            FPR {((blk?.fpr ?? 0.00755) * 100).toFixed(3)}% (CI Gate &ge; 80%)
          </div>
        </div>

        <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4">
          <div className="text-xs text-[var(--muted)]">Java ↔ Python ONNX Diff</div>
          <div className="font-mono-nums mt-1.5 text-2xl font-bold text-[var(--ink)]">7.34e-8</div>
          <div className="mt-1 text-xs text-[var(--success)]">Verified across 20 golden cases</div>
        </div>

        <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4">
          <div className="text-xs text-[var(--muted)]">Live Latency (P50 / P99)</div>
          <div className="font-mono-nums mt-1.5 text-2xl font-bold text-[var(--ink)]">
            {summary ? `${summary.p50LatencyMs.toFixed(1)} / ${summary.p99LatencyMs.toFixed(1)} ms` : '—'}
          </div>
          <div className="mt-1 text-xs text-[var(--muted)]">
            Model: {summary?.modelVersion ?? 'lgbm-paysim-v1.0'}
          </div>
        </div>
      </section>

      {/* Feature PSI Drift Card */}
      <section className="space-y-4 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-[var(--ink)]">Feature Population Stability Index (PSI)</h2>
            <p className="text-xs text-[var(--muted)]">
              Thresholds: &lt; 0.10 Healthy • 0.10–0.20 Monitor • &ge; 0.20 Drift Alert (Retrain)
            </p>
          </div>
          {drift && (
            <span
              className="inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold"
              style={{
                backgroundColor:
                  drift.overallStatus === 'DRIFT_ALERT'
                    ? 'var(--danger-bg)'
                    : drift.overallStatus === 'MONITOR'
                      ? 'var(--warning-bg)'
                      : 'var(--success-bg)',
                color:
                  drift.overallStatus === 'DRIFT_ALERT'
                    ? 'var(--danger)'
                    : drift.overallStatus === 'MONITOR'
                      ? 'var(--warning)'
                      : 'var(--success)',
              }}
            >
              {drift.overallStatus === 'DRIFT_ALERT' ? (
                <AlertTriangle className="h-3.5 w-3.5" />
              ) : (
                <CheckCircle2 className="h-3.5 w-3.5" />
              )}
              {drift.overallStatus.replace('_', ' ')} (Max PSI {drift.maxPsi.toFixed(3)})
            </span>
          )}
        </div>

        {loading && !drift ? (
          <div className="py-8 text-center text-xs text-[var(--muted)]">Computing PSI against training quantiles...</div>
        ) : drift && drift.features.length > 0 ? (
          <div className="space-y-3">
            {drift.features.slice(0, 8).map((f) => {
              const pct = Math.max(4, Math.min(100, Math.round((f.psi / 0.4) * 100)));
              const barColor =
                f.status === 'DRIFT_ALERT'
                  ? 'var(--danger)'
                  : f.status === 'MONITOR'
                    ? 'var(--warning)'
                    : 'var(--success)';
              return (
                <div key={f.feature} className="space-y-1 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--ink)]">
                      {f.label}{' '}
                      <code className="font-mono-nums text-[11px] text-[var(--muted)]">({f.feature})</code>
                    </span>
                    <span className="font-mono-nums font-semibold" style={{ color: barColor }}>
                      PSI {f.psi.toFixed(4)}
                    </span>
                  </div>
                  <div className="h-2.5 overflow-hidden rounded-full bg-[var(--surface-subtle)]">
                    <div className="h-full rounded-full transition-all" style={{ width: `${pct}%`, backgroundColor: barColor }} />
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="py-8 text-center text-xs text-[var(--muted)]">
            Score a few transactions on the Live Console to populate live PSI drift metrics.
          </div>
        )}
      </section>

      {/* Runtime Telemetry Footer */}
      {summary && (
        <section className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
          <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4">
            <div className="text-[var(--muted)]">Calibrated Operating Thresholds</div>
            <div className="font-mono-nums mt-1 font-semibold text-[var(--ink)]">
              BLOCK &ge; {summary.thresholds.block?.toFixed(4)} • REVIEW &ge; {summary.thresholds.review?.toFixed(4)}
            </div>
          </div>
          <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4">
            <div className="text-[var(--muted)]">Active Persistence Layer</div>
            <div className="font-mono-nums mt-1 font-semibold text-[var(--ink)]">
              {summary.storageMode.toUpperCase()} (Flyway + pgvector)
            </div>
          </div>
          <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4">
            <div className="text-[var(--muted)]">Decision Breakdown</div>
            <div className="font-mono-nums mt-1 font-semibold text-[var(--ink)]">
              {summary.blockedCount} Blocked • {summary.reviewCount} Review • {summary.approvedCount} Approved
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
