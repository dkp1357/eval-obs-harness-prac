---
doc_id: sre-k8s-502-runbook
domain: sre
source: internal-runbook
title: Kubernetes 502 / 503 after a rollout
---
# Kubernetes 502 / 503 after a rollout

## Symptoms

- Ingress returns 502 or 503 immediately after a new ReplicaSet is rolled out.
- Old pods are gone but new pods are not Ready yet.

## Diagnosis

A 502 usually means the ingress has no healthy upstream: either readiness
probes fail, or the service selector no longer matches the new pod labels.
Check `kubectl get endpoints <service>` - an empty endpoint list means the
selector or readiness gate is wrong. A 503 with `no healthy upstream` points to
the same class of problem.

## Remediation

1. `kubectl rollout status deploy/<service>` and inspect `kubectl get pods`.
2. Compare the Service selector with the Deployment pod labels.
3. If the new revision is broken, `kubectl rollout undo deploy/<service>`.
4. Keep `maxUnavailable: 0` and a readiness probe so traffic only shifts to
   healthy pods.
