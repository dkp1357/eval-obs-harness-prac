---
doc_id: sre-deploy-rollback
domain: sre
source: internal-runbook
title: Checking deployment status and rolling back safely
---
# Checking deployment status and rolling back safely

## Symptoms

- A change is suspected after a latency or error-rate regression.
- You need the currently deployed version and commit before deciding to roll back.

## Diagnosis

Use the deployment status tool to read the live version, rollout state, and
commit for the service. A `degraded` rollout with a recent `deployed_at`
timestamp right before the regression is strong evidence. Compare error rate
before and after the deploy window.

## Remediation

1. Confirm the deployed version and commit.
2. Roll back to the previous known-good version with
   `kubectl rollout undo deploy/<service>`.
3. Watch error rate and latency for ten minutes.
4. File a follow-up to add a canary stage before full rollout.
