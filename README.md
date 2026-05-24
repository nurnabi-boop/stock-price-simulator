# 📈 Stock Price Simulator — NumPy Project

Simulates stock price movement using **Geometric Brownian Motion (GBM)**,
the same mathematical model behind the Black-Scholes options formula.

## Setup

```bash
# 1. Create a folder and open in VS Code
mkdir stock-simulator && cd stock-simulator
code .

# 2. Install dependencies
pip install numpy matplotlib

# 3. Run
python simulator.py
```

## What it does

- Runs **200 simulated price paths** over 252 trading days (1 year)
- Plots all paths with **percentile bands** (5th / 25th / median / 75th / 95th)
- Shows a **final price distribution histogram** (green = profit, red = loss)
- Prints a **stats summary**: mean, median, std dev, probability of profit
- Saves the chart to `output.png`

## Key NumPy concepts used

| Concept | Where |
|---|---|
| `np.random.randn()` | Generate random daily shocks |
| `np.exp()` | GBM formula — convert log returns to price multipliers |
| `np.cumprod()` | Compound daily returns into a price path |
| `np.vstack()` | Prepend starting price row |
| `np.percentile()` | Compute risk bands over time |
| `np.mean()`, `np.std()` | Final price statistics |
| `np.histogram()` | Distribution of final prices |

## Tweak these parameters in simulator.py

```python
STARTING_PRICE    = 100.0   # Change starting price
ANNUAL_RETURN     = 0.12    # Expected return (0.12 = 12%)
ANNUAL_VOLATILITY = 0.25    # Risk level (higher = wilder swings)
TRADING_DAYS      = 252     # Simulation length
NUM_SIMULATIONS   = 200     # More = smoother bands, slower run
SEED              = 42      # Set to None for random each run
```

## Extensions to try

- [ ] Add a **second stock** and compare volatilities side by side
- [ ] Add a **stop-loss rule**: path ends if price drops below X%
- [ ] Simulate a **portfolio** of 3 correlated stocks using `np.random.multivariate_normal()`
- [ ] Export the price paths to a CSV with `np.savetxt()`
