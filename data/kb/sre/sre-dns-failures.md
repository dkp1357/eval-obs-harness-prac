---
doc_id: sre-dns-failures
domain: sre
source: internal-runbook
title: Intermittent DNS resolution failures in-cluster
---
# Intermittent DNS resolution failures in-cluster

## Symptoms

- Requests fail with `no such host` or `Temporary failure in name resolution`.
- Failures are intermittent and cluster-wide, roughly every 30 seconds.

## Diagnosis

The `ndots:5` default makes short names try five search domains before the
absolute name, multiplying CoreDNS queries. Under load CoreDNS drops UDP
packets, so clients retry after a timeout. `kubectl logs -n kube-system` shows
`i/o timeout` and `SERVFAIL`.

## Remediation

1. Use fully-qualified names (`svc.namespace.svc.cluster.local`) in hot paths.
2. Lower `ndots` to 2 for application pods.
3. Scale CoreDNS and enable the `autopath`/NodeLocal DNSCache add-on.
4. Alert on CoreDNS `SERVFAIL` rate.
