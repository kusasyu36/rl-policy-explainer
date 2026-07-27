# rl-policy-explainer

[![CI](https://github.com/kusasyu36/rl-policy-explainer/actions/workflows/ci.yml/badge.svg)](https://github.com/kusasyu36/rl-policy-explainer/actions/workflows/ci.yml)

Teach a language model to explain **what a frozen RL policy is trying to do** —
"heading for the key first", "detouring around the pit", "unlocking the door" —
in natural language, trained with **SFT and then GRPO against a programmatic
verifier**, with no human annotations anywhere in the loop.

Everything is from scratch and small enough to run on a laptop CPU in minutes:
a tabular Q-learning policy, a 635K-parameter character-level transformer, a
prompt-masked SFT loop, and a minimal GRPO implementation
(group sampling → verifier reward → group-normalized advantage → policy gradient + KL to reference).

## Pipeline

```
gridworld (key → door → goal, pits)
   │  tabular Q-learning                        explainer/qlearn.py
   ▼
frozen policy (Q-table)
   │  greedy lookahead → intent labels          explainer/intent.py
   │  (key / door / goal, + pit-avoidance)      ← no human labeling
   ▼
(board ASCII, explanation) pairs                explainer/dataset.py
   │  prompt-masked SFT                         explainer/sft.py
   ▼
tiny char-level transformer (635K params)       explainer/model.py
   │  GRPO with verifier reward                 explainer/grpo.py + verify.py
   ▼
evaluation: intent-match accuracy               explainer/evaluate.py
```

The key trick: because the policy is frozen and the world is known, the *ground-truth
intent* of any state can be derived mechanically (greedy rollout → first milestone
reached). That gives us free SFT labels **and** a free verifier — so GRPO can improve
the model using rewards alone, never seeing a gold explanation.

## Results

Same data, same model architecture. `SFT-300` is deliberately under-trained (300 steps);
GRPO starts from it and optimizes only verifier reward (milestone correctness,
avoidance mention, well-formedness) on training prompts.

| checkpoint | val intent acc | val reward | train intent acc |
|---|---|---|---|
| SFT-300 (under-trained) | 81.8% | 1.07 | 100% |
| **SFT-300 + GRPO (60 iters)** | **90.9%** | **1.16** | 100% |
| SFT-1500 (5× longer SFT) | 90.9% | 1.16 | 100% |

GRPO recovered the generalization gap of the under-trained model — matching a 5×
longer SFT run — **without any gold text**, only scalar rewards from the verifier.
When we instead started GRPO from the saturated SFT-1500 model, nothing improved:
every sampled group got identical rewards, so the group-relative advantage was zero
everywhere. Two honest lessons visible in miniature: *verifier-based RL can substitute
for labels*, and *GRPO needs reward variance to learn*.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m explainer.qlearn --episodes 6000      # train the frozen policy
python -m explainer.dataset --seed 0            # derive intent labels → data/
python -m explainer.sft --steps 300 --out artifacts/sft300.pt
python -m explainer.grpo --sft artifacts/sft300.pt --iters 60 --out artifacts/grpo300.pt
python -m explainer.evaluate --ckpt artifacts/sft300.pt artifacts/grpo300.pt --show-samples 3

pytest -q                                       # 20 tests, CPU-only, ~4s
```

Example (real model output):

```
##########        Q: (board with agent A, key=1)
#..P..#.G#
#.##.#D..#        model: 鍵を持っているので、ドアを開けに向かっている。
#..#.#.###               ("Has the key, so heading to unlock the door.")
#K.#...###
#....P..##
##########
```

## Design notes

- **Prompt-masked SFT** — loss is computed only on the explanation tokens, not the board.
- **GRPO, minimally** (Shao et al., 2024) — no critic; advantage is the group-normalized
  reward; a token-averaged KL to the frozen SFT reference keeps the policy from drifting.
- **Unreachable states are filtered** (BFS from the start state) — early versions labeled
  physically impossible states (standing in the goal room without the key) and polluted
  the dataset.
- **The verifier is intentionally strict**: mentioning two milestones at once counts as
  wrong, rewarding precise explanations over hedged ones.

## References

- Shao et al. (2024) — *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (GRPO)
- Corbett & Anderson-style tabular Q-learning; Sutton & Barto for the RL basics
