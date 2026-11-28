# probetune

[![CI](https://github.com/SlateGitOrg/probetune/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/probetune/actions/workflows/ci.yml)

![probetune](assets/hero.png)

probetune replays Kubernetes probe settings against recorded container startup times and health-check latency. For the startup and liveness gate it computes the kill probability exactly (a Wilson interval on the recorded sample) and cross-checks a seeded Monte Carlo of the kubelet state machine against that formula. For readiness it replays a 1 s latency trace with labelled real outages and shows the trade-off between detection delay and false-unready seconds as a frontier. `probetune recommend` prints a patched probe YAML snippet.

## The problem

Spring Boot services on Kubernetes often restart in a storm after a JDK or dependency upgrade: startup gets slower, the liveness probe kills pods before they finish booting, and a rollout or node failure turns into CrashLoopBackOff. In the same fleets, readiness probes with a 1 second timeout pull healthy pods out of a Service during garbage-collection pauses. Probe values are copied from chart to chart, and nobody can say what kill probability or outage-detection delay a given setting buys. probetune puts numbers on both.

## How it works

```mermaid
flowchart LR
    D[Deployment YAML<br/>probe specs] --> S[spec: defaults and<br/>API validation]
    T[Recorded traces<br/>startup times, 1 s latency,<br/>labelled outages] --> K
    S --> K[kubelet<br/>probe state machine]
    S --> C[closedform<br/>exact kill probability]
    T --> C
    K --> M[montecarlo<br/>seeded bootstrap]
    T --> M
    M <-->|must agree within<br/>4 standard errors| C
    S --> R[readiness replay]
    T --> R
    C --> X[recommend<br/>grid search]
    R --> X
    M --> A[analyze tables]
    X --> P[patched probe YAML]
```

* **Probe schedule.** A probe runs at `t = initialDelaySeconds + k * periodSeconds`. It succeeds iff the app is up (startup time `T <= t`) and the response latency is at most `timeoutSeconds`. The startupProbe gates the liveness and readiness probes. `failureThreshold` consecutive startup or liveness failures kill the container, which then restarts through CrashLoopBackOff (10 s doubling to a 300 s cap, reset after 10 healthy minutes).
* **Closed form.** With zero latency the gate kills iff `T > initialDelaySeconds + (failureThreshold - 1) * periodSeconds`. Kill probability is the empirical survival function at that threshold, with a Wilson interval computed on the number of recorded starts.
* **Monte Carlo.** Startup times are bootstrapped from the recorded sample and every probe latency from the recorded trace. With zero latency its kill probability must match the closed form; with the recorded latency it adds the effect of slow health checks, plus the probability of three consecutive kills (CrashLoopBackOff) and time-to-ready p50 and p95 including restarts.
* **Readiness.** The replay marks the pod unready after `failureThreshold` failed probes and ready again after `successThreshold` passes. An unready episode that overlaps a labelled outage is a detection; any other episode is a false alarm. A failed probe is declared failed `timeoutSeconds` after it was sent, because a real outage is a hung app.
* **Recommendation.** The startup budget is the shortest `(failureThreshold - 1) * periodSeconds` on a grid whose upper Wilson bound on kill probability is at most `--max-kill-prob`. The readiness config is the one with the fewest false-unready seconds that detects every outage within `--max-detect-seconds`, judged at its worst probe phase.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

probetune synth --seed 11 --out .tmp/data
probetune analyze --deployments tests/fixtures/deployments.yaml --data .tmp/data
probetune recommend payments-api --deployments tests/fixtures/deployments.yaml --data .tmp/data
probetune frontier quotes-svc --deployments tests/fixtures/deployments.yaml --data .tmp/data
```

`--data` defaults to `.tmp/data`. `probetune recommend` takes `--max-kill-prob` (default 0.005) and `--max-detect-seconds` (default 30). A Deployment field the Kubernetes API would reject, such as `successThreshold: 2` on a livenessProbe, stops the run with the field path and exit code 2.

The data is synthetic. `probetune synth` writes, for each service, 1,000 cold-start durations, a 6 hour health-latency trace at 1 s resolution and a list of labelled real outages. Planted properties:

* `payments-api`: lognormal startup with median 52 s and a slow tail of exactly 120 of 1,000 starts at 85 s or more. Its liveness probe (initial delay 60, period 10, failure threshold 3, no startupProbe) has an 80 s budget.
* `quotes-svc`: fast start, 9 GC pauses of 2 to 6 s and 2 real outages of 45 s. Each pause is placed so that it covers one tick of the shipped 10 s readiness schedule, so the shipped `failureThreshold: 1` flaps on every pause.
* `ledger-batch`: a well-configured control with a startupProbe budget of 290 s.

## Example output

`probetune analyze` (seed 11, 20,000 draws):

```text
Startup / liveness gate (kill prob: closed form, MC at zero and at recorded latency)
service       kill budget  kill prob  95% Wilson        MC zero-lat (20000)  MC recorded-lat (20000)  CrashLoop  ready p50 s  ready p95 s
------------  -----------  ---------  ----------------  -------------------  -----------------------  ---------  -----------  -----------
payments-api  80 s         0.1200     [0.1013, 0.1416]  0.1171               0.1171                   0.0015     60           150
quotes-svc    50 s         0.0000     [0.0000, 0.0038]  0.0000               0.0000                   0.0000     10           20
ledger-batch  290 s        0.0000     [0.0000, 0.0038]  0.0000               0.0000                   0.0000     40           60

Readiness replay on the 6 h trace
service       readiness                   false-unready s  flaps  detect delay s per outage
------------  --------------------------  ---------------  -----  -------------------------
payments-api  period 10 timeout 1 fail 3  0                0      28, 27
quotes-svc    period 10 timeout 1 fail 1  81               9      7, 8
ledger-batch  period 10 timeout 3 fail 3  0                0      32
```

`probetune recommend payments-api`:

```yaml
# probetune recommendation for payments-api (container app)
# startupProbe: periodSeconds 10 x failureThreshold 25 = 240 s budget
# kill probability now 0.1200 [0.1013, 0.1416] -> 0.0000 [0.0000, 0.0038] (95% Wilson, n=1000 recorded starts)
# readiness now: false-unready 0 s, 0 flaps, detection delay 30s, 30s
# readiness new: false-unready 0 s, 0 flaps, detection delay 30s, 30s
containers:
- name: app
  startupProbe:
    httpGet:
      path: /actuator/health/liveness
      port: 8080
    periodSeconds: 10
    timeoutSeconds: 1
    failureThreshold: 25
  livenessProbe:
    httpGet:
      path: /actuator/health/liveness
      port: 8080
    periodSeconds: 10
    timeoutSeconds: 1
    failureThreshold: 3
  readinessProbe:
    httpGet:
      path: /actuator/health/readiness
      port: 8080
    periodSeconds: 10
    timeoutSeconds: 1
    failureThreshold: 3
```

`probetune frontier quotes-svc`:

```text
Readiness frontier for quotes-svc (non-dominated configs)
worst detect s  false-unready s  flaps  period  timeout  fail  ok  probes
--------------  ---------------  -----  ------  -------  ----  --  ------
1               16               7      1       1        1     1   21600
2               9                5      1       1        2     1   21600
3               4                2      2       2        1     1   10800
4               1                1      1       1        4     1   21600
5               0                0      2       2        2     1   10800
```

## Design decisions

* **Two implementations of the probe rules.** `kubelet.run_attempt` is a plain scalar statement of the rules; `montecarlo.run_batch` is a vectorised twin that steps many starts in lock-step. The tests compare them draw by draw on random probe configs with random latencies, so the fast path used for 20,000 draws is checked against the readable one. The cost is two places to change when a rule changes.
* **Wilson bound on the recorded sample, not on draws.** Bootstrapping more draws makes the Monte Carlo smoother but adds no information about the fleet, so recommendations use `n` = recorded starts. A target the sample cannot support (for 100 starts even zero kills leave an upper bound of 3.7%) is an error instead of a guess.
* **Readiness as a frontier, judged at the worst probe phase.** One trace cannot name a single best value, so `frontier` lists the non-dominated (worst detection delay, false-unready seconds) points. Each config is replayed at every probe phase `0 .. period - 1` and scored by its worst phase, so a config does not win by lining up with the recorded pauses. The cost is a replay per phase; run-length replay keeps the whole grid under a second.
* **Failed probes cost `timeoutSeconds`.** Detection delay includes the time to give up on a hung probe, which is what makes a long timeout a real trade-off. The grid only contains `timeoutSeconds <= periodSeconds`.
* **Zero latency for the exact check.** The closed form needs a fixed probe outcome, so `analyze` runs the Monte Carlo twice with the same seed, once without latency (the cross-check against the closed form) and once with the recorded latency. For `payments-api` both give 0.1171 against the exact 0.1200: the recorded latency changes no outcome here, and the gap to 0.1200 is bootstrap noise (about 1.3 standard errors at 20,000 draws), not a latency effect.
* **Two readiness views.** The `analyze` table replays each readiness probe on its own schedule (its `initialDelaySeconds` is the phase), so it shows what the shipped config does on this trace. `recommend` scores both its "now" and "new" lines at the worst probe phase, so the two are comparable; for `payments-api` the shipped config reads 28 s, 27 s in `analyze` and 30 s, 30 s in `recommend`. The `quotes-svc` result that `failureThreshold: 1` flaps on all 9 pauses depends on the generator placing each pause on a 10 s tick of that schedule.
* **False-unready counts only episodes that miss every outage.** An unready episode that overlaps a labelled outage is a detection, so unready time inside it before the outage starts or after it ends (recovery lag) is not counted as false-unready seconds. The recovery lag is reported separately per outage in the replay result.
* **Only the first container is read.** `containers[0]` of each Deployment supplies the probes; sidecar containers are ignored.
* **Replay recommendations are trace-bound.** The readiness pick is only as good as the outages and pauses in the trace; a quiet trace such as `payments-api` has no pause that punishes a short detection window, so the shipped readiness config is kept, but a sparser trace could justify an aggressive one (failure threshold 1); check that the trace contains the pauses you care about.

## Testing

```bash
pytest -q
```

80 tests pass. They cover the spec defaults and validation, the kubelet rules (including the 80 s and 80.5 s boundary, a 250 s start behind a startupProbe, latency above the timeout and the backoff sequence 10, 20, 40, 80, 160, 300, 300), the Wilson interval, Monte Carlo against the closed form for every service and every startup-budget config up to 1,200 s, the vectorised and scalar simulators, the readiness replay against a second-by-second loop, the recommenders, the CLI and byte-identical output for a fixed seed.

## Project layout

```text
src/probetune/
  spec.py         Deployment YAML parsing, Kubernetes defaults, API validation
  kubelet.py      scalar probe state machine, CrashLoopBackOff delays
  closedform.py   exact kill probability, Wilson interval
  montecarlo.py   vectorised simulator and seeded bootstrap Monte Carlo
  readiness.py    trace replay, detection delay, false-unready seconds
  recommend.py    grid search, frontier, patched YAML
  analysis.py     per-service orchestration
  report.py       text tables
  synth.py        seeded trace generator
  data.py         CSV reading and writing
  cli.py          analyze, recommend, frontier, synth
tests/            pytest suite and tests/fixtures/deployments.yaml
```

## License

MIT
