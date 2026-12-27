#!/usr/bin/env bash
set -euo pipefail

API_URL="${API_URL:-http://localhost:8080}"
REQUESTS="${REQUESTS:-2000}"
CONCURRENCY="${CONCURRENCY:-32}"

echo "Benchmarking ${API_URL}/api/v1/transactions/score (${REQUESTS} requests, concurrency=${CONCURRENCY})..."

PAYLOAD='{
  "accountId": "ACC-BENCH-01",
  "txnType": "TRANSFER",
  "amount": 1450.00,
  "oldBalanceOrig": 8200.00,
  "newBalanceOrig": 6750.00,
  "oldBalanceDest": 1100.00,
  "newBalanceDest": 2550.00,
  "merchantCountry": "IN",
  "deviceMismatch": false
}'

if command -v hey >/dev/null 2>&1; then
  hey -n "${REQUESTS}" -c "${CONCURRENCY}" -m POST -H "Content-Type: application/json" -d "${PAYLOAD}" "${API_URL}/api/v1/transactions/score"
else
  echo "Install 'hey' (https://github.com/rakyll/hey) to run HTTP load benchmarks."
  exit 1
fi
