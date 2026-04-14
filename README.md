# Snake RL

Ett modulärt och reproducerbart Python-projekt för att träna en reinforcement learning-agent att spela Snake med en DQN-baslinje.

## Projektstruktur

```text
snake_rl/
  configs/default.json
  snake_ai/
    agent.py
    config.py
    env.py
    evaluate.py
    metrics.py
    model.py
    play.py
    replay.py
    train.py
    utils.py
  tests/
```

## Designöversikt

- Miljö: enkel 2D-grid med tre relativa actions: `straight`, `turn_left`, `turn_right`.
- State representation: 11 features med direkt fara fram/vänster/höger, nuvarande riktning samt matens relativa position.
- Reward design:
  - `+1.0` för äpple
  - `-1.0` vid död
  - `-0.01` per steg för att undvika passivitet
  - liten shaping beroende på om huvudet rör sig närmare eller längre bort från maten
- Algoritm: DQN med replay buffer, target network och epsilon-greedy exploration.
- Utbyggbarhet: `double_dqn` och `dueling` finns redan som config-flaggor i agenten/nätverket.

## Filer och varför de finns

- `snake_ai/env.py`: egen Snake-miljö och state-encoding.
- `snake_ai/agent.py`: DQN-agent, optimering och checkpoints.
- `snake_ai/model.py`: Q-nätverk, inklusive dueling-stöd.
- `snake_ai/replay.py`: replay buffer för stabilare träning.
- `snake_ai/train.py`: träningsslinga, eval-intervall, checkpointing och metrics-export.
- `snake_ai/evaluate.py`: fasta evalrundor utan exploration.
- `snake_ai/play.py`: visuell replay av en tränad modell med `pygame`.
- `snake_ai/metrics.py`: CSV/JSON-export och träningskurvor.
- `configs/default.json`: central settings-struktur.
- `tests/`: miljötester, config-test och shape checks för agenten.

## Installation

Använd Python 3.11.

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e .
```

## Körning

Träna modellen:

```bash
python -m snake_ai.train --config configs/default.json
```

Eval utan exploration:

```bash
python -m snake_ai.evaluate --config configs/default.json --checkpoint artifacts/checkpoints/best_model.pt --episodes 50
```

Visuell uppspelning:

```bash
python -m snake_ai.play --config configs/default.json --checkpoint artifacts/checkpoints/best_model.pt --episodes 3
```

Tester:

```bash
python -m unittest discover -s tests -v
```

## Metrics som sparas

- `artifacts/metrics/train_metrics.csv`
- `artifacts/metrics/eval_metrics.csv`
- `artifacts/metrics/summary.json`
- `artifacts/plots/training_curves.png`

Eval rapporterar minst:

- medelscore
- maxscore
- medellivslängd
- antal äpplen per episod

## Status

Kodbasen är implementerad och verifierad i Python 3.11-miljön med installerade beroenden.

Verifierat lokalt:

- full testsvit med miljölogik, config och agent-shape checks
- smoke-träning som sparar checkpoints, metrics och träningskurvor
- separat eval av sparad modell utan exploration
- import av replay-modulen för visuell uppspelning
