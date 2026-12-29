'use client';

import { useState } from 'react';
import { CheckCircle2, FileText, Loader2, ShieldAlert, X } from 'lucide-react';
import {
  formatCurrency,
  type AlertDetailResponse,
  type PolicyCitation,
  type SarDraftResponse,
} from '@/lib/api';
import { DecisionBadge } from './decision-badge';

interface AlertDrawerProps {
  detail: AlertDetailResponse | null;
  loading: boolean;
  sarLoading: boolean;
  dispositionLoading: boolean;
  onClose: () => void;
  onGenerateSar: () => Promise<void>;
  onDisposition: (status: 'CONFIRMED_FRAUD' | 'FALSE_POSITIVE') => Promise<void>;
}

export function AlertDrawer({
  detail,
  loading,
  sarLoading,
  dispositionLoading,
  onClose,
  onGenerateSar,
  onDisposition,
}: AlertDrawerProps) {
  const [expandedPolicy, setExpandedPolicy] = useState<string | null>(null);

  if (!detail && !loading) return null;

  const summary = detail?.summary;
  const sar: SarDraftResponse | null = detail?.latestSar ?? null;
  const maxImpact = Math.max(
    0.25,
    ...(detail?.shapTopFactors ?? []).map((d) => Math.abs(d.shapImpact))
  );

  return (
    <>
      <div className="fixed inset-0 z-30 bg-black/40" onClick={onClose} />
      <aside className="fixed top-0 right-0 z-40 flex h-full w-full flex-col border-l border-[var(--border)] bg-[var(--surface)] shadow-2xl sm:w-[520px]">
        {/* Header */}
        <div className="flex items-center justify-between gap-2 border-b border-[var(--border)] px-5 py-4">
          <div>
            <div className="font-mono-nums text-xs text-[var(--muted)]">
              {summary ? `${summary.externalTxnId} • Assessment #${summary.assessmentId}` : 'Loading alert...'}
            </div>
            <h2 className="text-sm font-semibold text-[var(--ink)]">Alert Investigation</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close drawer"
            className="cursor-pointer rounded-lg border border-[var(--border)] p-1.5 text-[var(--muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--ink)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 space-y-5 overflow-y-auto p-5 text-xs">
          {loading || !summary ? (
            <div className="flex items-center justify-center gap-2 py-16 text-[var(--muted)]">
              <Loader2 className="h-4 w-4 animate-spin" />
              Fetching SHAP attributions &amp; audit trail...
            </div>
          ) : (
            <>
              {/* Decision Summary Banner */}
              <div className="space-y-2.5 rounded-xl border border-[var(--border)] bg-[var(--canvas)] p-4">
                <div className="flex items-center justify-between gap-2">
                  <DecisionBadge decision={summary.decision} />
                  <span className="font-mono-nums text-[var(--muted)]">
                    {summary.inferenceMs.toFixed(2)} ms ONNX • {summary.modelVersion}
                  </span>
                </div>
                <div className="flex items-baseline justify-between gap-2 pt-1">
                  <span className="font-mono-nums text-xl font-bold text-[var(--ink)]">
                    {formatCurrency(summary.amount)}
                  </span>
                  <span className="font-mono-nums text-sm font-semibold text-[var(--ink)]">
                    {(summary.fraudProbability * 100).toFixed(1)}% Fraud Risk
                  </span>
                </div>
                <div className="flex flex-wrap gap-x-3 gap-y-1 text-[var(--muted)]">
                  <span>{summary.txnType}</span>
                  <span>•</span>
                  <span className="font-mono-nums">{summary.accountId}</span>
                  <span>•</span>
                  <span>
                    Balance: {formatCurrency(summary.oldBalanceOrig)} &rarr; {formatCurrency(summary.newBalanceOrig)}
                  </span>
                  <span>•</span>
                  <span>Country: {summary.merchantCountry}</span>
                  <span>•</span>
                  <span>{summary.deviceMismatch ? 'New Device' : 'Known Device'}</span>
                </div>
                <div className="flex items-center justify-between border-t border-[var(--border)] pt-2 text-[var(--muted)]">
                  <span>Isolation Forest Anomaly Score</span>
                  <span className="font-mono-nums font-medium text-[var(--ink)]">
                    {(summary.anomalyScore * 100).toFixed(1)}%
                  </span>
                </div>
              </div>

              {/* TreeSHAP Explainability Card */}
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-[var(--ink)]">Why Was This Flagged? (TreeSHAP)</h3>
                  <div className="flex items-center gap-2">
                    {detail.shapSource && (
                      <span
                        className="font-mono-nums rounded-full px-2 py-0.5 text-[11px] font-medium"
                        style={{
                          backgroundColor:
                            detail.shapSource === 'TREESHAP_EXACT' ? 'var(--success-bg)' : 'var(--surface-subtle)',
                          color: detail.shapSource === 'TREESHAP_EXACT' ? 'var(--success)' : 'var(--muted)',
                        }}
                      >
                        {detail.shapSource === 'TREESHAP_EXACT' ? 'TreeSHAP Exact' : 'Fast Fallback'}
                      </span>
                    )}
                    <span className="text-[var(--muted)]">Top {detail.shapTopFactors.length} drivers</span>
                  </div>
                </div>
                <div className="space-y-2.5 rounded-xl border border-[var(--border)] bg-[var(--canvas)] p-4">
                  {detail.shapTopFactors.map((d) => {
                    const isRiskUp = d.shapImpact >= 0;
                    const widthPct = Math.max(6, Math.min(100, Math.round((Math.abs(d.shapImpact) / maxImpact) * 100)));
                    return (
                      <div key={d.feature} className="space-y-1">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[var(--ink)]">{d.label}</span>
                          <span
                            className={`font-mono-nums font-semibold ${
                              isRiskUp ? 'text-[var(--danger)]' : 'text-[var(--success)]'
                            }`}
                          >
                            {isRiskUp ? '+' : ''}
                            {d.shapImpact.toFixed(3)}
                          </span>
                        </div>
                        <div className="h-2 overflow-hidden rounded-full bg-[var(--surface-subtle)]">
                          <div
                            className="h-full rounded-full transition-all"
                            style={{
                              width: `${widthPct}%`,
                              backgroundColor: isRiskUp ? 'var(--danger)' : 'var(--success)',
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Hybrid RAG Compliance SAR Copilot */}
              <div className="space-y-3 rounded-xl border border-[var(--border)] bg-[var(--canvas)] p-4">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h3 className="flex items-center gap-1.5 text-sm font-semibold text-[var(--ink)]">
                      <FileText className="h-4 w-4 text-[var(--brand)]" />
                      Compliance SAR Copilot
                    </h3>
                    <p className="text-[var(--muted)]">PostgreSQL pgvector + tsvector Hybrid RRF</p>
                  </div>
                  <button
                    type="button"
                    disabled={sarLoading}
                    onClick={onGenerateSar}
                    className="inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-lg bg-[var(--brand)] px-3 py-1.5 font-medium text-white hover:bg-[var(--brand-hover)] disabled:opacity-60"
                  >
                    {sarLoading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                    {sar ? 'Regenerate SAR' : 'Generate SAR Draft'}
                  </button>
                </div>

                {sar && (
                  <div className="space-y-3 border-t border-[var(--border)] pt-3">
                    <p className="leading-relaxed text-[var(--ink)]">{sar.executiveSummary}</p>

                    <div className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-3">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--muted)]">
                        Recommended Compliance Action
                      </div>
                      <p className="mt-1 text-[var(--ink)]">{sar.recommendedAction}</p>
                    </div>

                    <div className="space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--muted)]">
                          Retrieved Policy Citations (Click to inspect)
                        </span>
                        <span className="font-mono-nums text-[11px] text-[var(--muted)]">{sar.generationMode}</span>
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {sar.citedPolicies.map((p: PolicyCitation) => {
                          const active = expandedPolicy === p.policyCode;
                          return (
                            <button
                              key={p.policyCode}
                              type="button"
                              onClick={() => setExpandedPolicy(active ? null : p.policyCode)}
                              className={`font-mono-nums cursor-pointer rounded-md border px-2 py-1 text-[11px] font-medium transition ${
                                active
                                  ? 'border-[var(--brand)] bg-[var(--brand)] text-white'
                                  : 'border-[var(--border)] bg-[var(--surface)] text-[var(--brand)] hover:border-[var(--brand)]'
                              }`}
                            >
                              {p.policyCode}: {p.title}
                            </button>
                          );
                        })}
                      </div>
                      {expandedPolicy &&
                        sar.citedPolicies
                          .filter((p) => p.policyCode === expandedPolicy)
                          .map((p) => (
                            <div
                              key={p.policyCode}
                              className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-3 text-xs"
                            >
                              <div className="flex items-center justify-between font-semibold text-[var(--ink)]">
                                <span>
                                  [{p.policyCode}] {p.title}
                                </span>
                                <span className="font-mono-nums text-[11px] text-[var(--muted)]">
                                  RRF {p.rrfScore.toFixed(4)}
                                </span>
                              </div>
                              <p className="mt-1 leading-relaxed text-[var(--muted)]">{p.snippet}</p>
                            </div>
                          ))}
                    </div>
                  </div>
                )}
              </div>

              {/* Immutable Analyst Audit Trail */}
              {detail.auditHistory.length > 0 && (
                <div className="space-y-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">
                    Analyst Audit Trail
                  </h3>
                  <div className="space-y-1.5">
                    {detail.auditHistory.map((a, idx) => (
                      <div
                        key={idx}
                        className="flex items-center justify-between rounded-lg border border-[var(--border)] bg-[var(--canvas)] px-3 py-2"
                      >
                        <span>
                          <strong className="text-[var(--ink)]">{a.previousStatus}</strong> &rarr;{' '}
                          <strong className="text-[var(--brand)]">{a.newStatus}</strong>
                        </span>
                        <span className="font-mono-nums text-[var(--muted)]">{a.actor}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>

        {/* Footer Disposition Actions */}
        {summary && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border)] bg-[var(--canvas)] px-5 py-3.5 text-xs">
            <span className="font-medium text-[var(--muted)]">
              Status: <strong className="text-[var(--ink)]">{summary.analystStatus}</strong>
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={dispositionLoading}
                onClick={() => onDisposition('FALSE_POSITIVE')}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 font-medium text-[var(--ink)] hover:bg-[var(--surface-subtle)] disabled:opacity-60"
              >
                <CheckCircle2 className="h-3.5 w-3.5 text-[var(--success)]" />
                False Positive
              </button>
              <button
                type="button"
                disabled={dispositionLoading}
                onClick={() => onDisposition('CONFIRMED_FRAUD')}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-[var(--danger)] px-3 py-1.5 font-medium text-white hover:opacity-90 disabled:opacity-60"
              >
                <ShieldAlert className="h-3.5 w-3.5" />
                Confirm Fraud
              </button>
            </div>
          </div>
        )}
      </aside>
    </>
  );
}
