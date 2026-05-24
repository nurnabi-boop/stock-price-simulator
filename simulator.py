"""
Stock Price Simulator — NumPy Project
======================================
Simulates stock price movement using Geometric Brownian Motion (GBM).
This is the same mathematical model used in the Black-Scholes options formula.

Run:
    python simulator.py

Requirements:
    pip install numpy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ──────────────────────────────────────────
# PARAMETERS — tweak these to experiment
# ──────────────────────────────────────────

STARTING_PRICE   = 100.0    # Initial stock price ($)
ANNUAL_RETURN    = 0.12     # Expected yearly return (12%)
ANNUAL_VOLATILITY = 0.25    # Yearly volatility (25% — typical for a mid-cap stock)
TRADING_DAYS     = 252      # 1 year of trading days
NUM_SIMULATIONS  = 200      # How many price paths to simulate
SEED             = 42       # Set to None for different results each run


# ──────────────────────────────────────────
# STEP 1: Convert annual params → daily
# ──────────────────────────────────────────

dt = 1 / TRADING_DAYS                     # One trading day as fraction of year
daily_return = ANNUAL_RETURN * dt         # Daily drift
daily_vol    = ANNUAL_VOLATILITY * np.sqrt(dt)  # Daily volatility (sqrt of time)

print(f"Daily drift:      {daily_return:.6f}")
print(f"Daily volatility: {daily_vol:.6f}")


# ──────────────────────────────────────────
# STEP 2: Simulate price paths
# ──────────────────────────────────────────

if SEED is not None:
    np.random.seed(SEED)

# Generate random daily returns for all simulations at once
# Shape: (TRADING_DAYS, NUM_SIMULATIONS)
random_shocks = np.random.randn(TRADING_DAYS, NUM_SIMULATIONS)

# GBM formula: daily multiplier = exp(drift - 0.5*vol² + vol*Z)
# The -0.5*vol² is the Ito correction (makes expected return = drift)
daily_multipliers = np.exp(
    (daily_return - 0.5 * daily_vol**2) + daily_vol * random_shocks
)

# Start all paths at STARTING_PRICE, then compound day by day
# np.cumprod multiplies along rows (axis=0)
price_paths = STARTING_PRICE * np.cumprod(daily_multipliers, axis=0)

# Prepend the starting price row so day 0 = STARTING_PRICE
start_row   = np.full((1, NUM_SIMULATIONS), STARTING_PRICE)
price_paths = np.vstack([start_row, price_paths])  # Shape: (253, 200)

days = np.arange(TRADING_DAYS + 1)


# ──────────────────────────────────────────
# STEP 3: Statistics across all paths
# ──────────────────────────────────────────

final_prices = price_paths[-1, :]   # All ending prices

mean_price   = np.mean(final_prices)
median_price = np.median(final_prices)
std_price    = np.std(final_prices)
p5           = np.percentile(final_prices, 5)    # Worst 5%
p95          = np.percentile(final_prices, 95)   # Best 5%
prob_profit  = np.mean(final_prices > STARTING_PRICE) * 100

print(f"\n── Final Price Statistics ({NUM_SIMULATIONS} simulations) ──")
print(f"Mean:          ${mean_price:.2f}")
print(f"Median:        ${median_price:.2f}")
print(f"Std Dev:       ${std_price:.2f}")
print(f"5th  pct (bad): ${p5:.2f}")
print(f"95th pct (good): ${p95:.2f}")
print(f"Probability of profit: {prob_profit:.1f}%")


# ──────────────────────────────────────────
# STEP 4: Compute percentile bands over time
# ──────────────────────────────────────────

band_5  = np.percentile(price_paths, 5,  axis=1)
band_25 = np.percentile(price_paths, 25, axis=1)
band_50 = np.percentile(price_paths, 50, axis=1)
band_75 = np.percentile(price_paths, 75, axis=1)
band_95 = np.percentile(price_paths, 95, axis=1)


# ──────────────────────────────────────────
# STEP 5: Plot
# ──────────────────────────────────────────

fig = plt.figure(figsize=(14, 9), facecolor="#0d1117")
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

ax1 = fig.add_subplot(gs[0, :])   # Top row — full width
ax2 = fig.add_subplot(gs[1, 0])   # Bottom left
ax3 = fig.add_subplot(gs[1, 1])   # Bottom right

DARK   = "#0d1117"
GREEN  = "#3fb950"
RED    = "#f85149"
YELLOW = "#e3b341"
BLUE   = "#58a6ff"
GRAY   = "#8b949e"
WHITE  = "#c9d1d9"

# ── Plot 1: All simulation paths + percentile bands ──
ax1.set_facecolor(DARK)
ax1.plot(days, price_paths[:, :50], color=BLUE, alpha=0.07, linewidth=0.5)
ax1.fill_between(days, band_5,  band_95, color=BLUE,   alpha=0.12, label="5–95th pct")
ax1.fill_between(days, band_25, band_75, color=BLUE,   alpha=0.20, label="25–75th pct")
ax1.plot(days, band_50, color=GREEN,  linewidth=2,   label="Median path")
ax1.axhline(STARTING_PRICE, color=GRAY, linewidth=1, linestyle="--", alpha=0.5)
ax1.set_title(f"Stock Price Simulation  ·  {NUM_SIMULATIONS} paths  ·  {TRADING_DAYS} trading days",
              color=WHITE, fontsize=12, pad=12)
ax1.set_xlabel("Trading Day", color=GRAY, fontsize=9)
ax1.set_ylabel("Price ($)", color=GRAY, fontsize=9)
ax1.tick_params(colors=GRAY, labelsize=8)
ax1.spines[:].set_color("#30363d")
ax1.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor=WHITE, fontsize=8)

# ── Plot 2: Final price distribution ──
ax2.set_facecolor(DARK)
bins = np.linspace(final_prices.min(), final_prices.max(), 40)
counts, edges = np.histogram(final_prices, bins=bins)
colors_hist = [GREEN if (e > STARTING_PRICE) else RED for e in edges[:-1]]
ax2.bar(edges[:-1], counts, width=np.diff(edges), color=colors_hist, alpha=0.8, align="edge")
ax2.axvline(STARTING_PRICE, color=YELLOW, linewidth=1.5, linestyle="--", label=f"Start ${STARTING_PRICE:.0f}")
ax2.axvline(mean_price,     color=GREEN,  linewidth=1.5, linestyle="-",  label=f"Mean  ${mean_price:.0f}")
ax2.set_title("Final Price Distribution", color=WHITE, fontsize=10, pad=10)
ax2.set_xlabel("Final Price ($)", color=GRAY, fontsize=9)
ax2.set_ylabel("Count", color=GRAY, fontsize=9)
ax2.tick_params(colors=GRAY, labelsize=8)
ax2.spines[:].set_color("#30363d")
ax2.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor=WHITE, fontsize=8)

# ── Plot 3: Summary stats as text card ──
ax3.set_facecolor(DARK)
ax3.axis("off")
stats = [
    ("Starting Price",        f"${STARTING_PRICE:.2f}",  WHITE),
    ("Mean Final Price",      f"${mean_price:.2f}",       GREEN),
    ("Median Final Price",    f"${median_price:.2f}",     GREEN),
    ("Std Deviation",         f"${std_price:.2f}",        YELLOW),
    ("5th Percentile",        f"${p5:.2f}",               RED),
    ("95th Percentile",       f"${p95:.2f}",              GREEN),
    ("Probability of Profit", f"{prob_profit:.1f}%",      GREEN if prob_profit > 50 else RED),
    ("Annual Return (param)", f"{ANNUAL_RETURN*100:.0f}%",BLUE),
    ("Annual Volatility",     f"{ANNUAL_VOLATILITY*100:.0f}%", BLUE),
]
ax3.set_title("Summary", color=WHITE, fontsize=10, pad=10)
for idx, (label, value, color) in enumerate(stats):
    y = 0.92 - idx * 0.105
    ax3.text(0.02, y, label,  transform=ax3.transAxes, color=GRAY,  fontsize=8.5)
    ax3.text(0.98, y, value,  transform=ax3.transAxes, color=color, fontsize=8.5,
             ha="right", fontweight="bold")
    ax3.axhline(y - 0.03, color="#21262d", linewidth=0.5)

plt.suptitle("Geometric Brownian Motion — Stock Simulator",
             color=WHITE, fontsize=14, fontweight="bold", y=0.98)

plt.savefig("output.png", dpi=150, bbox_inches="tight", facecolor=DARK)
print("\nChart saved → output.png")
plt.show()
