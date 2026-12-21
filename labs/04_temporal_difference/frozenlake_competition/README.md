# FrozenLake midterm competition (team: Santiago Aispur, Bryan Amaya)

Goal of the in-class competition: train a model-free agent on slippery 4x4 FrozenLake with a fixed
budget (30,000 training transitions), then report its greedy success rate on 10 official evaluation
seeds (2,000 episodes each, 100-step horizon). Only sampled transitions may be used: no access to the
environment's transition model.

| file | role |
|---|---|
| `solution.py` | Final pipeline: tabular Q-learning with a visit-count learning rate and linear ε decay; writes `results/` |
| `config.json` | Selected hyper-parameters (γ = 0.99, α = 0.5/(1+N/50)^0.6, ε 1.0 → 0.05 over 80 % of the budget) |
| `tune.py`, `tuning.json` | Development search over 8 predeclared configurations on separate development seeds (official seeds never used for selection) |
| `expanded_study.py`, `expanded_study.json`, `expanded_config.json`, `expanded_results/` | Wider comparison of Monte Carlo, SARSA and Q-learning variants |
| `AispurS_BryanM_MidtermScript.py` | Submitted script: runs the locked configuration and verifies the outputs |
| `verify.py` | Re-runs and checks the reported numbers against `results/` |
| `test_updates.py` | Unit tests for the first-visit return and TD terminal handling |

Result (`results/report.json`): mean success **0.733** over the 10 official seeds (best 0.7455, worst 0.726),
training + evaluation in about 7 s.

```bash
pip install -r requirements.txt
python solution.py          # writes results/submission.csv and results/report.json
python -m unittest test_updates
```

AI assistance: parts of this folder were drafted with an AI coding assistant (OpenAI Codex), as noted at the top of
each file.
