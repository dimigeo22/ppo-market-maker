# PPO Market Maker

A reinforcement-learning market maker. A PPO (Proximal Policy Optimization) agent learns where to place its bid and ask quotes so that it earns the spread while keeping its inventory under control. It is trained in a simulated market and can then be run against the Bitfinex paper-trading exchange.

![Bid and ask quotes placed by the trained agent over one simulated trading day](docs/trading_day.png)

## How it works

**Market simulator.** The environment follows the Avellaneda–Stoikov market-making model:

- The mid-price moves as a random walk (Brownian motion).
- A baseline spread is computed from the time left in the session, a risk-aversion parameter and the market depth.
- Each quote fills with a probability that falls exponentially the further it sits from the mid-price, using a Poisson arrival model.
- Volatility is tracked online with an exponentially weighted moving average.

**Agent.** At every step the agent observes five values: mid-price, inventory, time remaining, realised PnL change and estimated volatility. It outputs two numbers that shift the bid and the ask away from the baseline spread. Both the actor and the critic are small fully connected networks, and actions are sampled from a Gaussian policy. PPO's clipped objective keeps each policy update small and stable.

**Reward.** The reward is the change in realised PnL. Losses are penalised more heavily when inventory is large, and the agent is penalised if it holds more than two units close to the end of the session. This teaches it to flatten its position before the close.

**Live paper trading.** `Bitfinex_API_Wrapper.py` wraps the Bitfinex API: balances, market, limit and fill-or-kill orders, order status and trade history. `live_paper_trading.ipynb` swaps the simulator for a live environment on Bitfinex's TESTBTC/TESTUSD paper-trading pair. It rebuilds inventory and average cost from the trade history and places the agent's quotes as real orders.

## Results (1,000 simulated episodes)

| Final inventory | Final realised PnL |
|---|---|
| ![Distribution of final inventory](docs/final_inventory.png) | ![Distribution of final realised PnL](docs/final_realised_pnl.png) |

During training, the average episode reward rises from about −410 to about +42 over 3,000 episodes. In testing, about 9 in 10 episodes end with an inventory between −1 and +1 units, and all 1,000 test episodes close with a positive realised PnL (median about 43).

## Project structure

| File | What it is |
|---|---|
| `simulation.ipynb` | Simulator, PPO agent, training loop, 1,000-episode evaluation and plots |
| `ppo_module.py` | PPO agent (actor-critic network, update step, rollout memory, training loop) |
| `live_paper_trading.ipynb` | Live environment that trades on Bitfinex paper trading |
| `Bitfinex_API_Wrapper.py` | Thin wrapper around the Bitfinex REST API |
| `Trained_models/PPO_testing.pth` | Trained policy weights |

## Running it

```bash
pip install -r requirements.txt
jupyter notebook simulation.ipynb
```

The simulation notebook needs no API keys. To try live paper trading, copy `.env.example` to `.env`, add Bitfinex paper-trading API keys, and open `live_paper_trading.ipynb`.

## Tech

Python · PyTorch · Gym · NumPy · pandas · Matplotlib · Bitfinex API
