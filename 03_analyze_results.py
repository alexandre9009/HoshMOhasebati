
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. Load experiment results
# ==========================================

setting = (
    "weather_336_96_full_P_sLSTM_"
    "custom_ftM_sl336_ll18_pl96_0"
)

result_dir = Path("results") / setting
output_dir = Path("analysis_results") / setting
output_dir.mkdir(parents=True, exist_ok=True)

pred = np.load(result_dir / "pred.npy")
true = np.load(result_dir / "true.npy")
x = np.load(result_dir / "x.npy")

print("Input shape:", x.shape)
print("Prediction shape:", pred.shape)
print("Ground truth shape:", true.shape)

assert pred.shape == true.shape

# ==========================================
# 2. Dataset column names
# ==========================================

df = pd.read_csv("dataset/weather.csv")

columns = [
    c for c in df.columns
    if c not in ["date", "OT"]
] + ["OT"]

assert pred.shape[-1] == len(columns)

# ==========================================
# 3. Overall evaluation metrics
# ==========================================

error = pred - true

mse = np.mean(error ** 2)
mae = np.mean(np.abs(error))
rmse = np.sqrt(mse)

print("\nOverall metrics:")
print("MSE:", mse)
print("MAE:", mae)
print("RMSE:", rmse)

# ==========================================
# 4. Metrics for each weather variable
# ==========================================

mse_channels = np.mean(error ** 2, axis=(0, 1))
mae_channels = np.mean(np.abs(error), axis=(0, 1))

metrics = pd.DataFrame({
    "Variable": columns,
    "MSE": mse_channels,
    "MAE": mae_channels,
    "RMSE": np.sqrt(mse_channels)
})

print("\nPer-variable metrics:")
print(metrics.to_string(index=False))

metrics.to_csv(
    output_dir / "channel_metrics.csv",
    index=False
)

# ==========================================
# 5. Restore original physical units
# ==========================================

train_size = int(len(df) * 0.7)

train_df = df[columns].iloc[:train_size]

mean = train_df.mean().to_numpy(copy=True)
std = train_df.std(ddof=0).to_numpy(copy=True)

std[std == 0] = 1.0

# ==========================================
# 6. Actual vs predicted plots
# ==========================================

sample = 0

selected = [
    "T (degC)",
    "rh (%)",
    "p (mbar)",
    "wv (m/s)"
]

past_time = np.arange(
    -x.shape[1] + 1, 1
) / 6

future_time = np.arange(
    1, pred.shape[1] + 1
) / 6

fig, axes = plt.subplots(
    2, 2, figsize=(14, 8)
)

for ax, variable in zip(
    axes.flatten(), selected
):
    j = columns.index(variable)

    history = (
        x[sample, :, j] * std[j] + mean[j]
    )

    actual = (
        true[sample, :, j] * std[j] + mean[j]
    )

    forecast = (
        pred[sample, :, j] * std[j] + mean[j]
    )

    ax.plot(
        past_time, history,
        color="gray",
        label="Historical data"
    )

    ax.plot(
        future_time, actual,
        color="royalblue",
        label="Actual",
        linewidth=2
    )

    ax.plot(
        future_time, forecast,
        color="darkorange",
        linestyle="--",
        label="P-sLSTM",
        linewidth=2
    )

    ax.axvline(
        0, color="black", linestyle=":"
    )

    ax.axvspan(
        0, future_time[-1],
        color="orange", alpha=0.07
    )

    ax.set_title(variable)
    ax.set_xlabel("Relative time (hours)")
    ax.set_ylabel(variable)
    ax.grid(alpha=0.2)
    ax.legend()

fig.suptitle(
    "P-sLSTM Weather Forecasting",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    output_dir / "weather_forecast.png",
    dpi=300
)

plt.close()

# ==========================================
# 7. Error versus prediction horizon
# ==========================================

horizon_mse = np.mean(
    error ** 2, axis=(0, 2)
)

horizon_mae = np.mean(
    np.abs(error), axis=(0, 2)
)

plt.figure(figsize=(10, 5))

plt.plot(
    future_time,
    horizon_mse,
    label="MSE",
    linewidth=2
)

plt.plot(
    future_time,
    horizon_mae,
    label="MAE",
    linewidth=2
)

plt.xlabel("Prediction horizon (hours)")
plt.ylabel("Error (standardized data)")
plt.title("Error vs Forecast Horizon")
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    output_dir / "horizon_error.png",
    dpi=300
)

plt.close()

# ==========================================
# 8. Error per variable
# ==========================================

sorted_metrics = metrics.sort_values("MSE")

plt.figure(figsize=(10, 9))

plt.barh(
    sorted_metrics["Variable"],
    sorted_metrics["MSE"]
)

plt.xlabel("MSE (standardized data)")
plt.title("P-sLSTM Error per Weather Variable")
plt.tight_layout()

plt.savefig(
    output_dir / "channel_errors.png",
    dpi=300
)

plt.close()

print("\nAnalysis completed.")
print("Output directory:", output_dir)
