# Benchmark smoke fixture

Five synthetic questions validate the dataset interface. Four have fixed answers; one open-ended question is assessed by the judge. To run the CLI, first configure a model provider for the base and judge. Running the CLI makes provider calls and can incur cost.

```bash
evohive benchmark run examples/benchmark/smoke.jsonl --mode fast --population 6 --generations 1 --token-budget-control strict
```

The default benchmark compares a single configured model with a lean orchestrated run using that model. It is not a test of the full multi-provider or swarm system. Treat this fixture as a plumbing test, not quality evidence. Report per-item outcomes, latency and estimated cost; for a credible evaluation, freeze a larger task set and scoring rules before the run.
