import type { Decision } from '@/lib/api';

export function DecisionBadge({ decision }: { decision: Decision | string }) {
  if (decision === 'BLOCK') {
    return (
      <span className="inline-flex items-center rounded-full bg-[var(--danger-bg)] px-2.5 py-0.5 text-xs font-semibold text-[var(--danger)]">
        BLOCK
      </span>
    );
  }
  if (decision === 'REVIEW') {
    return (
      <span className="inline-flex items-center rounded-full bg-[var(--warning-bg)] px-2.5 py-0.5 text-xs font-semibold text-[var(--warning)]">
        REVIEW
      </span>
    );
  }
  return (
    <span className="inline-flex items-center rounded-full bg-[var(--success-bg)] px-2.5 py-0.5 text-xs font-semibold text-[var(--success)]">
      APPROVE
    </span>
  );
}
