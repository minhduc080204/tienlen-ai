# Tiến Lên AI: Reinforcement learning bot (PPO)

An end-to-end reinforcement learning project for **Tiến Lên**, the Vietnamese shedding card game, using Southern-style rules. It covers a custom game environment, **Proximal Policy Optimization** implemented in PyTorch, self-play training, model evaluation and a FastAPI inference service.

It powers the *Hard* bot of [Tiến Lên Miền Núi](https://tienlenmiennui.vercel.app).  
**Related repositories:** [Backend](https://github.com/minhduc080204/tienlen-be) · [Frontend](https://github.com/minhduc080204/tienlen-fe)

## Why this is an interesting problem

Tiến Lên is a game of **imperfect information** for up to four players. The agent cannot see other hands, has to account for what has already been played, and must decide when to spend strong cards and when to keep them.

## Highlights

- **Custom environment** with combinations, cutting rules, starting rules and instant-win hands
- **235-dimension state** covering the hand, the current trick, opponents and discarded cards
- **Action masking**, so the policy only chooses legal moves
- **Compact action space**: the policy picks a move type and length, then a resolver picks the concrete cards
- **Actor-critic network** with a shared residual trunk
- **Reward shaping** for blocking opponents who are close to finishing, cutting 2s and not wasting bombs
- **Self-play training** with entropy decay, GAE and checkpointing; training runs reached 87,000 episodes
- **Head-to-head evaluation** between checkpoints in 1v1 or 2v2 mode
- **Inference API** returning the chosen cards, value estimate, confidence and top alternative actions

## State representation

| Component | Dims | Description |
|---|---:|---|
| Hand | 65 | 52-bit card presence and 13 hand statistics |
| Current trick | 70 | 52-bit trick presence and 18 trick features |
| Opponents | 30 | Card counts, danger score, passed flags |
| Discard pile | 70 | 52-bit seen cards and 18 aggregate features |
| **Total** | **235** | |

## Model

```text
state (235)
  → Linear 512 + LayerNorm + ReLU + Dropout
  → Residual block × 2
  → Linear 256 + LayerNorm + ReLU
      ├── policy head → action logits (legal moves only)
      └── value head  → state value
```

## Training

| Phase | Episodes (default config) | Opponents | Experience collected from |
|---|---|---|---|
| Warm-up | disabled (`WARMUP_EPISODES = 0`) | Rule-based bots | Seat 0 |
| Self-play | up to 25,000 | Current policy | Seat 0 |
| Shared model | after 25,000 | Current policy | All four seats |

Settings are in `train/config.py`.

## Getting started

```bash
python -m venv venv
# Windows:      .\venv\Scripts\Activate.ps1
# Linux/macOS:  source venv/bin/activate
pip install -r requirements.txt
```

### Train

```bash
python -m train.train_loop --episodes 500 --device cpu          # quick check
python -m train.train_loop --episodes 100000 --device cuda      # full run
python -m train.train_loop --episodes 3000 --init-model-path checkpoints/latest.pt
python -m train.train_loop_share_model --episodes 5000 --device auto   # all seats share one model
```

Metrics are written to `logs/`. See [the metrics guide](docs/model_evaluation_report.md) (in Vietnamese).

### Evaluate

```bash
python -m train.evaluate --models checkpoints/model_a.pt checkpoints/model_b.pt --episodes 300 --mode 2vs2
```

### Serve

```bash
uvicorn inference.ai_service:app --host 0.0.0.0 --port 8000
curl http://127.0.0.1:8000/health
```

Model weights are not included in the repository. The service loads `checkpoints/latest.pt`; if that file is missing or was trained with a different network architecture, it logs a warning and starts with an untrained network.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "hand": [{"rank": 3, "suit": 1}, {"rank": 7, "suit": 4}, {"rank": 15, "suit": 2}],
    "opponent_counts": [13, 13, 13],
    "current_trick": [],
    "discard_pile": [],
    "player_id": 0,
    "num_players": 4,
    "inference_mode": "greedy",
    "temperature": 1.0,
    "top_k_actions": 3
  }'
```

Cards use rank 3 to 15 (15 is the 2) and suit 1 to 4 (♠, ♣, ♦, ♥).

### Test

```bash
pytest
```

Part of the suite still targets an older `Card` format and needs updating.

## Project structure

```text
action/     # Action space, legal action mask
bots/       # Rule-based opponents
core/       # Cards, deck, rules, move resolution
env/        # Game environment and rewards
state/      # State encoders
rl/         # Actor-critic model, PPO agent, buffers
train/      # Training loops, evaluation, config
inference/  # FastAPI service
tests/      # Tests
```
