---
doc_id: sre-http-429
domain: sre
source: internal-runbook
title: Upstream 429 rate limiting and retry storms
---
# Upstream 429 rate limiting and retry storms

## Symptoms

- Clients receive HTTP 429 with `Retry-After` from a dependency.
- Retry volume amplifies load and keeps the dependency saturated.

## Diagnosis

Synchronised retries from every replica create a thundering herd. Without
jitter, all clients retry in the same second. Budgets are usually per API key,
so a single noisy caller can exhaust the quota for everyone.

## Remediation

1. Honour `Retry-After` and add full jitter to the backoff.
2. Cap retries (for example 5) and fail fast after that.
3. Add a per-caller token budget and a circuit breaker.
4. Alert on `eval_429_retries_total` and dependency 429 rate.
