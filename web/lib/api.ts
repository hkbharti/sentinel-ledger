export type Decision = 'APPROVE' | 'REVIEW' | 'BLOCK';

export interface ScoreTransactionRequest {
  externalTxnId?: string;
  accountId: string;
  txnType: 'PAYMENT' | 'TRANSFER' | 'CASH_OUT' | 'DEBIT' | 'CASH_IN';
  amount: number;
  oldBalanceOrig: number;
  newBalanceOrig: number;
  oldBalanceDest: number;
  newBalanceDest: number;
  merchantCountry: string;
  deviceMismatch: boolean;
  overrideVelocity1h?: number;
  overrideAmountSum24h?: number;
}

export interface ShapDriver {
  feature: string;
  label: string;
  value: number;
  shapImpact: number;
}

export interface PolicyCitation {
  policyCode: string;
  title: string;
  category: string;
  snippet: string;
  rrfScore: number;
}

export interface SarDraftResponse {
  assessmentId: number;
  externalTxnId: string;
  executiveSummary: string;
  riskDrivers: string[];
  citedPolicies: PolicyCitation[];
  recommendedAction: string;
  generationMode: string;
  generatedAt: string;
}

export interface TransactionSummary {
  assessmentId: number;
  externalTxnId: string;
  accountId: string;
  txnType: string;
  amount: number;
  oldBalanceOrig: number;
  newBalanceOrig: number;
  merchantCountry: string;
  deviceMismatch: boolean;
  modelVersion: string;
  fraudProbability: number;
  anomalyScore: number;
  decision: Decision;
  inferenceMs: number;
  analystStatus: string;
  evaluatedAt: string;
}

export interface AuditEntry {
  previousStatus: string;
  newStatus: string;
  actor: string;
  notes: string | null;
  createdAt: string;
}

export interface AlertDetailResponse {
  summary: TransactionSummary;
  shapTopFactors: ShapDriver[];
  shapSource?: 'TREESHAP_EXACT' | 'LOCAL_FALLBACK' | string;
  latestSar: SarDraftResponse | null;
  auditHistory: AuditEntry[];
}

export interface FeaturePsi {
  feature: string;
  label: string;
  psi: number;
  status: 'HEALTHY' | 'MONITOR' | 'DRIFT_ALERT';
}

export interface DriftReportResponse {
  modelVersion: string;
  sampleCount: number;
  overallStatus: 'HEALTHY' | 'MONITOR' | 'DRIFT_ALERT';
  maxPsi: number;
  simulated: boolean;
  features: FeaturePsi[];
  checkedAt: string;
}

export interface MonitoringSummaryResponse {
  modelVersion: string;
  storageMode: string;
  totalScored: number;
  blockedCount: number;
  reviewCount: number;
  approvedCount: number;
  p50LatencyMs: number;
  p95LatencyMs: number;
  p99LatencyMs: number;
  offlineBenchmarks: {
    datasetSource?: string;
    trainedAtUtc?: string;
    onnxMaxParityDiff?: number;
    testMetrics?: {
      pr_auc?: number;
      roc_auc?: number;
      block_operating_point?: {
        recall?: number;
        precision?: number;
        fpr?: number;
        threshold?: number;
      };
    };
  };
  thresholds: Record<string, number>;
}

const PRODUCTION_RENDER_API = 'https://sentinel-ledger-api-29pf.onrender.com';

function resolveApiBase(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.trim();
  if (configured && configured !== 'https://sentinel-ledger-api.onrender.com') {
    return configured.replace(/\/$/, '');
  }
  if (typeof window !== 'undefined' && window.location.hostname.endsWith('.onrender.com')) {
    return PRODUCTION_RENDER_API;
  }
  return 'http://localhost:8080';
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${resolveApiBase()}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers || {}),
    },
    cache: 'no-store',
  });
  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`API ${res.status}: ${body || res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  get baseUrl() {
    return resolveApiBase();
  },
  listTransactions: (decision = 'ALL', limit = 40) =>
    requestJson<TransactionSummary[]>(`/api/v1/transactions?decision=${encodeURIComponent(decision)}&limit=${limit}`),
  simulateScenario: (scenario: 'normal' | 'velocity' | 'cross_border' | 'takeover') =>
    requestJson<TransactionSummary>(`/api/v1/demo/simulate/${scenario}`, { method: 'POST' }),
  scoreTransaction: (payload: ScoreTransactionRequest) =>
    requestJson<TransactionSummary>('/api/v1/transactions/score', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getAlertDetail: (assessmentId: number) => requestJson<AlertDetailResponse>(`/api/v1/alerts/${assessmentId}`),
  generateSarDraft: (assessmentId: number) =>
    requestJson<SarDraftResponse>(`/api/v1/alerts/${assessmentId}/sar-draft`, { method: 'POST' }),
  recordDisposition: (assessmentId: number, status: 'CONFIRMED_FRAUD' | 'FALSE_POSITIVE', notes?: string) =>
    requestJson<TransactionSummary>(`/api/v1/alerts/${assessmentId}/disposition`, {
      method: 'POST',
      body: JSON.stringify({ status, actor: 'demo-analyst', notes: notes || '' }),
    }),
  getMonitoringSummary: () => requestJson<MonitoringSummaryResponse>('/api/v1/monitoring/summary'),
  getDriftReport: (simulate = false) =>
    requestJson<DriftReportResponse>(`/api/v1/monitoring/drift?simulate=${simulate}`),
};

export function formatCurrency(amount: number): string {
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(amount);
}

export function formatTimeAgo(iso: string): string {
  const diffSec = Math.max(0, Math.floor((Date.now() - new Date(iso).getTime()) / 1000));
  if (diffSec < 60) return `${diffSec}s ago`;
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  return new Date(iso).toLocaleDateString();
}
