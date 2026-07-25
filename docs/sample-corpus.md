# Meridian Platform — Engineering Handbook (Sample Corpus)

> This is a small synthetic document bundled so that a fresh clone of DocuSense
> has something to ingest and query immediately. Replace it with your own PDFs
> or text files in `docs/` for real use.

## 1. Service overview

The Meridian Platform is an internal event-processing system that ingests
telemetry from field devices and exposes aggregated metrics to downstream
dashboards. It processes approximately 40 million events per day at a steady
state, with peaks of 3,200 events per second during the 08:00–09:00 UTC window.

Meridian is composed of three services:

- **Collector** — terminates device connections and writes raw events to the
  durable log. Written in Go. Deployed across three availability zones.
- **Aggregator** — consumes the durable log and computes rolling windows.
  Written in Python 3.11. Horizontally scaled by partition count.
- **Query API** — serves aggregates to dashboards. Written in Python, fronted
  by a read-through cache with a 45-second TTL.

## 2. Service level objectives

The platform commits to the following SLOs, measured over a trailing 30-day
window:

| Objective | Target |
|---|---|
| Collector write availability | 99.95% |
| Query API p95 latency | under 400 ms |
| Query API p99 latency | under 900 ms |
| End-to-end event freshness | under 90 seconds |

Breaching any SLO for two consecutive weeks triggers a mandatory reliability
review chaired by the platform lead. The error budget is calculated monthly and
resets on the first calendar day of each month.

## 3. Data retention

Raw events are retained in the durable log for 14 days. Hourly aggregates are
retained for 13 months to support year-over-year comparison. Minute-level
aggregates are retained for 7 days only, because the storage cost of retaining
them longer exceeded the analytical value in the 2025 review.

Deletion is performed by a nightly compaction job that runs at 02:30 UTC. The
job is idempotent and safe to re-run; it acquires an advisory lock so that two
concurrent invocations cannot corrupt partition state.

## 4. Known limitations

- The Aggregator does not currently support late-arriving events older than the
  window it has already closed. Events arriving more than 90 seconds late are
  counted in a `dropped_late` metric and discarded.
- The read-through cache in the Query API is not invalidated on write. A
  dashboard may therefore display data up to 45 seconds stale, which is within
  the freshness SLO but has caused confusion during incident response.
- There is no multi-region failover. A full regional outage results in complete
  unavailability until manual recovery, estimated at 40 minutes.

## 5. On-call expectations

On-call engineers are expected to acknowledge a page within 5 minutes during
business hours and within 15 minutes overnight. The escalation path is:
primary on-call, then secondary on-call, then the platform lead. Pages that go
unacknowledged for 30 minutes escalate automatically to the engineering
director.

Runbooks live alongside the service code. Any incident that requires an action
not covered by an existing runbook must result in a new runbook entry before
the incident can be closed.
