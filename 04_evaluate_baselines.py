
from pathlib import Path
import numpy as np
import pandas as pd

setting = (
    "weather_336_96_full_P_sLSTM_"
    "custom_ftM_sl336_ll18_pl96_0"
)

folder = Path("results") / setting

x = np.load(folder / "x.npy")
true = np.load(folder / "true.npy")
pred = np.load(folder / "pred.npy")

horizon = true.shape[1]

# Baseline 1: Persistence
persistence = np.repeat(
    x[:, -1:, :],
    horizon,
    axis=1
)

# Baseline 2: Seasonal Naive
# 144 observations = 24 hours
period = 144

seasonal = x[
    :, -period:-period + horizon, :
]

assert seasonal.shape == true.shape

# Evaluation
def evaluate(name, prediction):
    error = (
        prediction.astype(np.float64)
        - true.astype(np.float64)
    )

    mse = np.mean(error ** 2)
    mae = np.mean(np.abs(error))

    return {
        "Model": name,
        "MSE": mse,
        "MAE": mae,
        "RMSE": np.sqrt(mse)
    }

results = pd.DataFrame([
    evaluate("Persistence", persistence),
    evaluate("Seasonal Naive", seasonal),
    evaluate("P-sLSTM", pred)
])

print("\nModel Comparison:")
print(results.to_string(index=False))

baseline_mse = results.iloc[0]["MSE"]
model_mse = results.iloc[2]["MSE"]

improvement = (
    1 - model_mse / baseline_mse
) * 100

print(
    f"\nMSE improvement over Persistence: "
    f"{improvement:.2f}%"
)

output = Path("analysis_results") / setting
output.mkdir(parents=True, exist_ok=True)

results.to_csv(
    output / "baseline_comparison.csv",
    index=False
)

print("\nResults saved successfully.")
