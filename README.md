# Reinforcement Learning and LLM Agents: course work

> **Coursework.** Labs and projects for **Intelligent Agents**, Yachay Tech University (Ecuador), semester II-2026.
> Team work by **Santiago Aispur** ([@iceorsantiago](https://github.com/iceorsantiago)) and **Bryan Amaya**
> ([@BR2903](https://github.com/BR2903)). These are class exercises and course projects, not products.

## Contents

| folder | what it shows | technologies |
|---|---|---|
| [`rl-dqn-project/`](rl-dqn-project/) | **Main project.** Tabular Q-learning vs DQN written from scratch, compared on environment steps with 10 seeds and 95 % confidence intervals; DQN ablations (no target network, no replay, Double, Dueling) | PyTorch, Gymnasium (CartPole, MountainCar, LunarLander), NumPy, SciPy (Welch t-tests), multiprocessing, pytest |
| [`stackscout/`](stackscout/) | **Final project.** LLM agent that triages focus-stacking photo series (stack / ask the biologist / reshoot), with a human-in-the-loop step and a measured evaluation (E1–E3) | LangGraph, LangChain (LCEL), Ollama (Qwen2.5 7B, local), Pydantic structured output, OpenCV, Streamlit |
| `labs/01_dynamic_programming/` | Policy evaluation, policy improvement and stochastic Bellman/value iteration on a grid world, with figures in `rl101_results/` | NumPy, Gymnasium, Matplotlib |
| `labs/02_frozenlake_basics/` | FrozenLake state/action spaces, transition model inspection, BFS shortest safe path, value iteration | Gymnasium |
| `labs/03_monte_carlo/` | First-visit and every-visit Monte Carlo control | Gymnasium, NumPy |
| `labs/04_temporal_difference/` | TD(0), SARSA and Q-learning on FrozenLake; from-scratch Cliff Walking (SARSA vs Q-learning, 50 seeds); warehouse routing with Q-learning plus a BFS cross-check test; the FrozenLake midterm competition pipeline | NumPy, Gymnasium, unittest |

## Results

**Tabular vs DQN** (`rl-dqn-project/ANALYSIS.md`, mean ± 95 % CI over 10 seeds):

- CartPole-v1: DQN reached a score of 475 in **56k ± 16k** environment steps vs **382k ± 58k** for the best table
  (10 bins), about 7× fewer samples, but each step cost about 23× more CPU.
- LunarLander-v3 ablation: full DQN final return **234 ± 29** (10/10 seeds solved); without a replay buffer
  **−376 ± 188** (2/10, p = 4e-05); without a target network learning is as fast but less stable (176 ± 37, p = 0.014).
  Double and Dueling DQN made no significant difference here (p = 0.98 and 0.82).
- MountainCar (sparse reward): optimistic tabular Q (Q₀ = 0) found the flag on 10/10 seeds, the same table with
  Q₀ = −100 on 0/10, and ε-greedy DQN on only 3/10, with Q-values diverging in most runs that found it.

**StackScout** (17 labelled cases, `stackscout/eval/results/results.md`): few-shot prompting raised router
accuracy from 0.588 (zero-shot) to **0.765**; the deterministic configuration (T = 0.1) was 100 % consistent across
3 runs. The full LangGraph agent scored lower than the plain chain (0.706 and 0.529 vs 0.765); the write-up
documents why (self-reinforcing memory, then weak similarity retrieval) and what to change next.

**Labs:** Cliff Walking reproduces the textbook result: Q-learning learns the shorter cliff-edge route (13 steps)
while SARSA learns the safer one (17 steps) and gets a better training return (−25.2 vs −48.9). The FrozenLake
competition agent reached a mean success rate of 0.733 on the 10 official seeds.

## How to run

Python 3.12+ (developed on 3.13).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r rl-dqn-project/requirements.txt

cd rl-dqn-project
python -m pytest -q tests                                # 10 tests
python experiments/tier1_cartpole.py --quick --workers 2  # ~1 min smoke run, writes results/quick/
python experiments/run_all.py                            # full study: ~22 CPU-hours

cd ../labs/04_temporal_difference/warehouse_qlearning && python -m unittest test_qlearning_warehouse
cd ../frozenlake_competition && python -m unittest test_updates && python solution.py
```

Each lab script runs on its own from its folder (`python <script>.py`). Scripts that open a render window
(`lab_1_4_policy_evaluation.py`, `rl101-frozenlake-DP-PolicyImprovement.py`,
`rl101-frozenlake-MonteCarlo-FirstVisit-02.py`) also need `pip install pygame`.

StackScout needs [Ollama](https://ollama.com) with `qwen2.5:7b` and `embeddinggemma`; see
[`stackscout/README.md`](stackscout/README.md). The insect photo dataset is not included.

## What was verified for this copy (Dec 2026, Debian 13, Python 3.13, CPU only)

- `rl-dqn-project`: 10/10 pytest tests pass; `tier1_cartpole.py --quick` completes in ~75 s.
- Warehouse tests (4) and competition tests (2) pass; every lab script runs to completion except the three
  render-window scripts (need pygame) and `expanded_study.py` (longer than the 90 s smoke limit).
- StackScout: dependencies install, all modules import, the image tools run on synthetic JPGs.
  The LLM evaluation itself was not re-run (needs a local Ollama model).
- Per-seed training logs and model weights (~50 MB) are left out; figures, tables and the analysis are included.

## Skills shown

Reinforcement learning (DP, Monte Carlo, TD, Q-learning, SARSA, DQN and its variants), PyTorch, experiment design
with seeds and confidence intervals, statistical testing, parallel experiment runners with caching, unit testing,
LLM agent design with LangGraph, prompt engineering and structured outputs, evaluation of LLM systems, Streamlit UIs.

## Credits and AI assistance

Both team members worked on the labs and projects. In StackScout, Bryan Amaya wrote the first prototype and the
Streamlit interface; Santiago Aispur added the memory, human-in-the-loop step and the E1–E3 evaluation.
Some lab code was drafted with an AI coding assistant; those files say so in their header.

## License

Code: MIT, see [LICENSE](LICENSE).
