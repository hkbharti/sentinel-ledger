import { Cpu, Database, FileSearch, GitBranch, Layers, ShieldCheck } from 'lucide-react';

export const metadata = {
  title: 'How It Works | SentinelLedger',
};

export default function ArchitecturePage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-base font-semibold tracking-tight text-[var(--ink)]">
          System Architecture &amp; Engineering Trade-Offs
        </h1>
        <p className="mt-0.5 text-xs text-[var(--muted)]">
          Built to separate ultra-fast ML scoring on the 100%-traffic hot path from explainability and GenAI compliance workflows on the ~2% flagged cold path.
        </p>
      </div>

      {/* Hot Path vs Cold Path */}
      <section className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="space-y-2.5 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5">
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-[var(--brand)]">
            <Cpu className="h-4 w-4" />
            Hot Path • 100% Traffic (&lt;20 ms SLA)
          </div>
          <h2 className="text-sm font-semibold text-[var(--ink)]">Java 21 + Spring Boot + In-Process ONNX Runtime</h2>
          <p className="text-xs leading-relaxed text-[var(--muted)]">
            Incoming banking transactions run on Java 21 Virtual Threads. Indexed PostgreSQL window queries compute 1-hour velocity and 24-hour cumulative outflow, and both exported ONNX models (<code className="font-mono-nums">fraud_lgbm.onnx</code> + <code className="font-mono-nums">isolation_forest.onnx</code>) execute natively inside the JVM with zero Python network hop.
          </p>
        </div>

        <div className="space-y-2.5 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5">
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-[var(--warning)]">
            <FileSearch className="h-4 w-4" />
            Cold Path • ~1–3% Flagged Alerts Only
          </div>
          <h2 className="text-sm font-semibold text-[var(--ink)]">TreeSHAP Explainability + pgvector Hybrid RAG Copilot</h2>
          <p className="text-xs leading-relaxed text-[var(--muted)]">
            Only <code className="font-mono-nums">REVIEW</code> and <code className="font-mono-nums">BLOCK</code> alerts trigger exact TreeSHAP feature attributions and single-SQL-CTE Hybrid RAG search (PostgreSQL <code className="font-mono-nums">tsvector</code> GIN + <code className="font-mono-nums">pgvector</code> HNSW fused via Reciprocal Rank Fusion) to draft cited Suspicious Activity Reports with a deterministic fallback.
          </p>
        </div>
      </section>

      {/* Why These Trade-Offs */}
      <section className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <div className="space-y-2 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5">
          <Database className="h-5 w-5 text-[var(--brand)]" />
          <h3 className="text-sm font-semibold text-[var(--ink)]">PostgreSQL + pgvector over Standalone Vector DB</h3>
          <p className="text-xs leading-relaxed text-[var(--muted)]">
            Transactions, risk assessments, SHAP JSONB, audit trails, and compliance policy embeddings live inside one Flyway-versioned ACID database—eliminating dual-write drift and extra hosting costs.
          </p>
        </div>

        <div className="space-y-2 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5">
          <ShieldCheck className="h-5 w-5 text-[var(--success)]" />
          <h3 className="text-sm font-semibold text-[var(--ink)]">Chronological Split &amp; CI Parity Gates</h3>
          <p className="text-xs leading-relaxed text-[var(--muted)]">
            Strictly time-ordered 70/15/15 splits prevent financial lookahead leakage. GitHub Actions blocks merges if PR-AUC drops below 0.85, Recall@1%FPR drops below 80%, or Python ↔ Java ONNX diff exceeds 1e-5.
          </p>
        </div>

        <div className="space-y-2 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-5">
          <GitBranch className="h-5 w-5 text-[var(--warning)]" />
          <h3 className="text-sm font-semibold text-[var(--ink)]">Production Resilience on $0 Free Tier</h3>
          <p className="text-xs leading-relaxed text-[var(--muted)]">
            Hosted on Render (Next.js, Java 21 API &amp; Python FastAPI Docker) + Neon (PostgreSQL 16 + pgvector). Deterministic SAR and local PSI/SHAP fallbacks ensure live recruiter demos never fail due to cold starts or LLM quotas.
          </p>
        </div>
      </section>

      {/* Verified Benchmarks Table */}
      <section className="overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--surface)]">
        <div className="flex items-center gap-2 border-b border-[var(--border)] px-5 py-3.5">
          <Layers className="h-4 w-4 text-[var(--brand)]" />
          <h2 className="text-sm font-semibold text-[var(--ink)]">Verified Engineering Benchmarks</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--border)] bg-[var(--canvas)] text-[var(--muted)]">
                <th className="px-5 py-2.5 font-medium">Dimension</th>
                <th className="px-5 py-2.5 font-medium">Automated CI Gate</th>
                <th className="px-5 py-2.5 font-medium">Measured Result</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              <tr>
                <td className="px-5 py-3 font-medium text-[var(--ink)]">Chronological Held-Out Test PR-AUC</td>
                <td className="font-mono-nums px-5 py-3 text-[var(--muted)]">&ge; 0.85</td>
                <td className="font-mono-nums px-5 py-3 font-semibold text-[var(--success)]">0.9428 (8,855 test txns)</td>
              </tr>
              <tr>
                <td className="px-5 py-3 font-medium text-[var(--ink)]">Fraud Recall @ &le; 1% False Positive Rate</td>
                <td className="font-mono-nums px-5 py-3 text-[var(--muted)]">&ge; 80.0%</td>
                <td className="font-mono-nums px-5 py-3 font-semibold text-[var(--success)]">94.12% (at 0.755% FPR)</td>
              </tr>
              <tr>
                <td className="px-5 py-3 font-medium text-[var(--ink)]">Python LightGBM ↔ Java 21 ONNX Max Diff</td>
                <td className="font-mono-nums px-5 py-3 text-[var(--muted)]">&lt; 1.00e-5</td>
                <td className="font-mono-nums px-5 py-3 font-semibold text-[var(--success)]">7.34e-08 (20 golden fixtures)</td>
              </tr>
              <tr>
                <td className="px-5 py-3 font-medium text-[var(--ink)]">Hybrid RAG Compliance Retrieval (RRF)</td>
                <td className="font-mono-nums px-5 py-3 text-[var(--muted)]">Recall@3 &ge; 90%</td>
                <td className="font-mono-nums px-5 py-3 font-semibold text-[var(--success)]">100% Recall@3 / 1.00 MRR (vs. 0.9583 vector-only)</td>
              </tr>
              <tr>
                <td className="px-5 py-3 font-medium text-[var(--ink)]">Java 21 Virtual Threads ONNX Benchmark</td>
                <td className="font-mono-nums px-5 py-3 text-[var(--muted)]">2,000 concurrent txns</td>
                <td className="font-mono-nums px-5 py-3 font-semibold text-[var(--success)]">1,439.8 TPS • 7.95 ms P50 • 20.81 ms P99</td>
              </tr>
              <tr>
                <td className="px-5 py-3 font-medium text-[var(--ink)]">Exported ONNX Artifact Footprint</td>
                <td className="font-mono-nums px-5 py-3 text-[var(--muted)]">Lightweight JVM bundle</td>
                <td className="font-mono-nums px-5 py-3 font-semibold text-[var(--ink)]">338 KB LightGBM + 877 KB IsoForest</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
