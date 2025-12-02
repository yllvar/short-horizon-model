# Short‑Horizon Crypto Price Forecasting (ETH/BTC, 30‑minute Bars)

This repository contains a full, working deep‑learning pipeline for forecasting short‑horizon cryptocurrency returns from historical OHLCV data. It covers:

- **Data retrieval** from the Binance API.
- **Feature engineering** with technical indicators.
- **Sequence dataset construction** for supervised learning.
- **GRU‑based sequence modeling** in PyTorch.
- **Simple PnL / backtest style evaluation** and diagnostic plots.

The code is written in a “research notebook translated to scripts” style, suitable for course projects and portfolio demonstration of time‑series modeling and quantitative ML.

> Contributions, improvements, and extensions are welcome.

---

## Repository Structure

- **`data_processing/`**  
  Scripts and intermediate files for turning raw Binance candles into model‑ready arrays:
  - `01_Retrieve_API_Data.py` – pulls 30‑minute candles (e.g., `ETHUSDT` or `BTCUSDT`) from the Binance API, computes indicators (RSI, Bollinger Bands), and saves a CSV such as `ETHUSDT_30m_10years.csv`.
  - `02_Data_Preprocessing.py` – builds train/val/test splits, windowed sequences, and saves them to `preprocessed_data*.npz` (e.g., `preprocessed_sequences.npz`), plus metadata files like `column_names.csv` and `mu_sigma_df.csv`.
  - Several cached artifacts: `*_30m_10years.csv`, `preprocessed_sequences.npz`, `preprocessed_data_COMBINED*.npz`, etc.

- **`models_gru/`**  
  PyTorch GRU‑based sequence model and downstream evaluation:
  - `GRU.py` – main training script. Loads `preprocessed_data*.npz` (e.g., `preprocessed_sequences.npz`), trains a GRU/Encoder‑GRU on log‑returns, tracks metrics, and saves the best model to `gru_best_model.pth`, along with a `gru_loss_curves.jpg` plot and `exp_results.pkl` in the repo root.
  - `Assess_Predictions.py` – optional analysis of model predictions vs. ground truth.
  - `PnL.py` – takes model predictions and implements a simple long/short PnL experiment over the test set, writing `equity_curve.csv` and related logs.
  - Outputs include: `gru_best_model.pth`, `equity_curve.csv`, `trades_log.csv`, `gru_loss_curves.jpg`, etc.

- **`artifacts/`**  
  Saved plots and CSVs summarizing test behavior, e.g.:
  - `test_scatter.png` – scatter of predicted vs. true log‑returns.
  - `test_err_hist.png` – error histogram.
  - `test_pnl.png` – tiny long/short cumulative PnL curve.
  - `test_preds.csv` – CSV of `[y_true_logret, y_pred_logret]`.

- **`mlp_baseline_template.py`**  
  A standalone, generic PyTorch MLP template for tabular/time‑series experiments on the same `preprocessed_sequences.npz` format. It:
  - Flattens sequences to a vector.
  - Trains an MLP to predict future log‑returns.
  - Logs metrics, plots loss curves, and writes result artifacts under `artifacts/`.

- **Top‑level files**  
  - `LICENSE` – project license.
  - `exp_results.pkl`, `gru_loss_curves.jpg`, `mlp_flat_loss_curves.jpg`, `mlp_flat_return_loss_curves.jpg` – example experiment outputs.

---

## Data Pipeline Overview

1. **Raw candles from Binance**  
   `data_processing/01_Retrieve_API_Data.py` uses the official `binance.spot.Spot` client to query 30‑minute candles over a multi‑year horizon (default ~10 years) for a symbol like `ETHUSDT` or `BTCUSDT`.

2. **Technical indicators & cleaning**  
   - Prices and volumes are cast to numeric types.
   - Indicators such as **RSI(14)** and **Bollinger Bands(20, 2σ)** are computed with `pandas_ta`.
   - Initial rows with insufficient lookback (indicator NaNs) are dropped.

3. **Preprocessing & dataset construction**  
   `data_processing/02_Data_Preprocessing.py` (not shown here, but present in the repo) converts the raw CSV into:
   - Windowed sequences of features.
   - Future‑horizon targets (e.g., log‑return of future close).
   - Train/validation/test splits with strict temporal separation.
   - A `preprocessed_data*.npz` file containing arrays such as `X_train_batches`, `Y_train_batches`, etc., plus helper metadata CSVs.

4. **Modeling & evaluation**  
   - `models_gru/GRU.py` trains a GRU/Encoder‑GRU on sequences to predict future log‑returns.
   - Baseline metrics (e.g., zero‑return and persistence baselines) are computed for comparison.
   - A simple PnL‑style backtest (via `GRU/PnL.py` and/or utilities in `Skeleton_Neural_Net_Template.py`) converts predictions into a toy trading strategy and plots an equity curve.

---

## Requirements & Setup

This project assumes a recent Python 3 environment with commonly used scientific/ML libraries. At minimum, you will need:

- `numpy`, `pandas`, `pandas_ta`
- `matplotlib`
- `torch` (PyTorch)
- `python-binance` (or the modern `binance-connector-python` providing `binance.spot.Spot`)

There is no pinned `requirements.txt` in this repository. To get started, you can manually install dependencies, for example:

```bash
pip install numpy pandas pandas_ta matplotlib torch python-binance
```

or adapt to your environment/conda setup as needed.

### Binance API keys

`data_processing/01_Retrieve_API_Data.py` expects **valid Binance API keys** and currently loads them from hard‑coded file paths, e.g.:

```python
api_key = str(np.loadtxt("/path/to/public_key.txt", dtype=str))
api_secret = str(np.loadtxt("/path/to/private_key.txt", dtype=str))
```

You will likely want to **modify these paths** (or the loading mechanism) to point to your own key files or environment variables. The script uses the `Spot` client with `base_url='https://api.binance.us'` by default; adjust this if you target a different Binance endpoint.

---

## How to Run the End‑to‑End Pipeline

Below is a typical workflow using the existing scripts.

### 1. Retrieve raw candle data

From the repository root:

```bash
python "data_processing/01_Retrieve_API_Data.py"
```

This will:

- Query the Binance API for `symbol` (e.g., `ETHUSDT` or `BTCUSDT`) at a given `interval` (default `30m`).
- March forward in time in 1000‑candle blocks.
- Save a CSV named like `ETHUSDT_30m_10years.csv` in `data_processing/`.

Adjust `symbol`, `interval`, and `years_of_data` inside the script as needed.

### 2. Preprocess into model‑ready sequences

Still from the repository root:

```bash
python "data_processing/02_Data_Preprocessing.py"
```

This script (see its source for details) will:

- Load the CSV(s) from `data_processing/`.
- Engineer log‑returns and any additional features.
- Create sliding‑window sequences and targets.
- Split into train/val/test.
- Save one or more `preprocessed_data*.npz` files plus `column_names.csv` and `mu_sigma_df.csv`.

If multiple assets/datasets are combined or shuffled, the appropriate `_COMBINED` / `_SHUFFLED` filenames are used. `models_gru/GRU.py` reads these based on its `COMBINE_DATA` and `BLOCK_SHUFFLE` flags.

### 3. Train the GRU model

Change into the `models_gru/` directory and run the training script:

```bash
cd models_gru
python GRU.py
```

This will:

- Load the selected `preprocessed_data*.npz` from `../data_processing/`.
- Build a GRU/Encoder‑GRU model with the configured hyperparameters.
- Train for `NUM_EPOCHS`, tracking train/val loss.
- Save the best weights to `cur_best_model.pth`.
- Save a `loss_curve.png` chart and experiment summary (`exp_results.pkl`).

You can adjust hyperparameters (e.g., `SEQ_LEN`, horizon, `NUM_GRU_LAYERS`, learning rate, etc.) directly inside `GRU.py`.

### 4. Run PnL / equity‑curve evaluation

From inside `models_gru/` after training:

```bash
python PnL.py
```

This script loads model predictions and/or the saved model to:

- Generate a simple long/short strategy based on the predicted sign of log‑returns.
- Compute and save an equity curve to `equity_curve.csv` and plots.
- Write a trade log to `trades_log.csv` for further analysis.

Additionally, running `mlp_baseline_template.py` from the repository root trains an MLP on the same `preprocessed_sequences.npz` and writes its own diagnostics under `artifacts/`.

---

## Notes & Limitations

- **Hard‑coded paths**: Some scripts (especially data retrieval) contain hard‑coded absolute paths for API keys or data files. You should adapt these to your environment before running.
- **Environment management**: There is no fully specified environment file; for reproducible research, you may want to create your own `requirements.txt` or `environment.yml` based on the packages you install.
- **Single‑asset focus**: The default configuration centers on one symbol at a time (e.g., `ETHUSDT`), with optional combined datasets via the `_COMBINED` NPZ variants.

---

## Disclaimer

This project is strictly for **research and educational purposes**. It is **not** trading advice, a recommendation, nor a production‑grade trading system. Use any ideas or code here at your own risk.

---

## Results & Visuals (Notebook Snapshot)

The single‑notebook implementation in `crypto_forecast_pipeline.ipynb` trains an `EncoderGRU`‑style model on the preprocessed sequences (e.g., `data_processing/preprocessed_data_COMBINED_SHUFFLED.npz`). A recent run produced the following indicative metrics:

- **Training performance**
  - Final train loss (MSE on normalized target): ~**0.18**
  - Final validation loss: ~**0.80**
  - Best validation loss across epochs: ~**0.67**

- **Test‑set performance** (on a held‑out subset of sequences)
  - Mean Absolute Error (MAE): ~**0.64** (in normalized log‑return units)
  - Root Mean Square Error (RMSE): ~**0.88**
  - Sign accuracy (direction of return): ~**0.77**
  - Pearson correlation between true and predicted targets: ~**0.71**

The notebook also generates several diagnostic plots:

- **Training vs validation loss curves**  
  A line plot of loss vs. epoch (log‑scaled y‑axis) showing the training curve trending down and validation stabilizing around its best value. This is useful for spotting overfitting or under‑training.

- **2×2 evaluation figure on the test set**
  - *Top‑left*: **True vs predicted scatter** – each point is a test sample, with an identity line overlay to visualize bias and spread.
  - *Top‑right*: **Error histogram** – distribution of `prediction − target`, indicating error symmetry and tail behavior.
  - *Bottom‑left*: **Time‑series comparison** – overlay of true and predicted log‑returns for the first ~200 samples to visually assess tracking.
  - *Bottom‑right*: **Residuals vs predicted** – residuals plotted against predictions, with a zero line, to reveal heteroskedasticity or systematic bias.

Below is a snapshot of the six main notebook output figures saved in the repository root:

![Output 1](output1.png)
![Output 2](output2.png)
![Output 3](output3.png)
![Output 4](output4.png)
![Output 5](output5.png)
![Output 6](output6.png)

To reproduce these numbers and plots, open `crypto_forecast_pipeline.ipynb` in Jupyter, run all cells with a compatible environment (see `NOTEBOOK_GUIDE.md`), and review the training and evaluation sections.
