---
doc_id: sre-db-pool-exhaustion
domain: sre
source: internal-runbook
title: PostgreSQL connection pool exhaustion
---
# PostgreSQL connection pool exhaustion

## Symptoms

- API latency spikes and requests fail with `timeout acquiring connection`.
- `pg_stat_activity` shows many sessions `idle in transaction`.
- Active connections sit at the pool ceiling (default 20 per replica).

## Diagnosis

Long-running transactions hold pool slots. Common causes are missing commits
in an exception path, or a background job that opens a transaction and then
sleeps. `SELECT state, count(*) FROM pg_stat_activity GROUP BY state` makes the
leak visible.

## Remediation

1. Terminate the longest `idle in transaction` sessions with
   `pg_terminate_backend(pid)` after confirming they are stale.
2. Fix the code path that leaks the transaction.
3. Set `idle_in_transaction_session_timeout` to 30 seconds.
4. Size the pool from measured concurrency, not from the replica count.
