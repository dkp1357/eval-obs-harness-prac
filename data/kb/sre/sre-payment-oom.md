---
doc_id: sre-payment-oom
domain: sre
source: internal-runbook
title: Payment service 502s after deploy (OOMKilled)
---
# Payment service 502s after deploy

## Symptoms

- `payment-service` returns HTTP 502 for roughly 40% of requests.
- Pods restart every 2-4 minutes and readiness probes flap.
- Clients see `upstream connect error or disconnect/reset before headers`.

## Diagnosis

`kubectl describe pod` shows the container terminated with reason `OOMKilled`
and exit code 137. The container memory limit is `512Mi`, and the post-deploy
build now holds a larger in-memory idempotency cache. Heap growth crosses the
limit about 90 seconds after startup.

## Logs

```
04:12:07Z payment-service ERROR heap allocation failed: out of memory
04:12:08Z payment-service INFO  shutting down: received SIGKILL
04:12:09Z kubelet          WARN  container payment-service OOMKilled (exit 137)
```

## Remediation

1. Roll back the last deployment, or raise the memory limit to `1Gi` with a
   matching request of `768Mi`.
2. Cap the idempotency cache size and add a heap headroom alert at 80% of limit.
3. Confirm recovery with `kubectl rollout status deploy/payment-service`.
