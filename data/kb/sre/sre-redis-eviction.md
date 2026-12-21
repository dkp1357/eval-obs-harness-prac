---
doc_id: sre-redis-eviction
domain: sre
source: internal-runbook
title: Redis latency and key eviction under memory pressure
---
# Redis latency and key eviction under memory pressure

## Symptoms

- p99 latency on `redis-cache` rises from 2 ms to 60 ms.
- `evicted_keys` climbs quickly and cache hit ratio drops below 70%.
- Application logs report `OOM command not allowed when used memory > maxmemory`.

## Diagnosis

`INFO memory` shows `used_memory` pinned at `maxmemory` with
`maxmemory-policy allkeys-lru`. A recent feature started writing unbounded
session keys, so the working set no longer fits. Eviction storms add latency
because every write triggers a synchronous eviction scan.

## Remediation

1. Find the top key prefixes with `redis-cli --bigkeys` and `MEMORY USAGE`.
2. Add TTLs to session keys and cap the prefix cardinality.
3. Raise `maxmemory` only after the key-growth bug is fixed.
4. Alert on `evicted_keys > 0` sustained for five minutes.
