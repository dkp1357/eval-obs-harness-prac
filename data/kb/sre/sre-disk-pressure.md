---
doc_id: sre-disk-pressure
domain: sre
source: internal-runbook
title: Node disk pressure and pod eviction
---
# Node disk pressure and pod eviction

## Symptoms

- Node reports `DiskPressure=True` and pods are evicted with reason `Evicted`.
- kubelet logs `ImageGCFailed` or `failed to garbage collect required amount of images`.
- `/var/log` and `/var/lib/docker` grow without bound.

## Diagnosis

Container logs are not rotated, so `/var/log/pods` fills the volume. The
kubelet then evicts pods to reclaim space, which looks like random pod churn.

## Remediation

1. Check `df -h /var/lib/docker /var/log` on the node.
2. Rotate and delete old pod logs, then prune unused images.
3. Set a `logrotate` policy and a container log size limit.
4. Add a disk-usage alert at 80% per node.
