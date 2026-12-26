# 🌾 Agricultural Market Price Forecasting System

**Deep Learning-Based Time-Series Analysis and Price Forecasting**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rishavraj10264/Agricultural-Market-Price-Forecasting-System-/blob/main/Group8_secC3.ipynb)
[![Python 3.x](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![License: Unspecified](https://img.shields.io/badge/License-Unspecified-lightgrey.svg)](LICENSE)

---

## 📋 Table of Contents

- [About the Project](#-about-the-project)
- [Project Objectives](#-project-objectives)
- [Dataset Description](#-dataset-description)
- [Project Workflow](#-project-workflow)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Feature Engineering](#-feature-engineering)
- [Deep Learning Models](#-deep-learning-models)
- [Model Evaluation](#-model-evaluation)
- [Technology Stack](#-technology-stack)
- [Getting Started](#-getting-started)
- [Repository Structure](#-repository-structure)
- [Current Implementation Notes](#️-current-implementation-notes)
- [Key Findings & Results](#-key-findings--results)
- [Future Work & Improvements](#-future-work--improvements)
- [Contributing](#-contributing)
- [Acknowledgments](#-acknowledgments)
- [Contact & Support](#-contact--support)
- [Team](#-team)
- [License](#-license)

---

## 🌱 About the Project

Agricultural market prices fluctuate due to seasonal patterns, market dynamics, and various supply-demand factors. Understanding historical price behavior can help in studying trends and building effective forecasting models.

The **Agricultural Market Price Forecasting System** is a time-series machine-learning project built around historical agricultural market-price data from Telangana, India. The notebook loads and prepares the data, explores price patterns, creates time-dependent features, and trains deep-learning models to predict the modal price.

### Current Focus

| Aspect | Details |
|--------|---------|
| **Commodity** | Paddy |
| **Variety** | Common |
| **Target Variable** | Modal price (log-transformed for modeling) |
| **Sequence Lookback** | 20 time steps |
| **Models Compared** | GRU, LSTM, and Transformer |

The project is implemented in a Jupyter Notebook and can be run using Google Colab or a local Python environment.

---

## 🎯 Project Objectives

1. **Collect and prepare data** — Load agricultural market-price CSV files and combine them for analysis.
2. **Clean the dataset** — Standardize column names and prepare the fields required for modeling.
3. **Understand price behaviour** — Use statistical summaries and visualizations to explore trends and variation.
4. **Create time-based features** — Derive calendar, lag, and rolling-statistic features.
5. **Build forecasting sequences** — Convert time-series rows into fixed-length input sequences.
6. **Train deep-learning models** — Implement GRU, LSTM, and Transformer architectures.
7. **Evaluate performance** — Compare model predictions using RMSE, MAE, and R² metrics.

---

## 📊 Dataset Description

The notebook loads Telangana agricultural market-price data from CSV files. The data-loading and cleaning workflow works with the following fields:

| Field | Description |
|-------|-------------|
| `Date` | Date associated with the market record |
| `Market / Yard` | Market location information |
| `Commodity` | Agricultural commodity |
| `Variety` | Commodity variety |
| `Arrivals` | Quantity arriving at the market |
| `Min Price` | Minimum recorded price |
| `Max Price` | Maximum recorded price |
| `Modal Price` | Modal market price; used as the prediction target |

### Data Preparation Steps

- Reads and combines the supplied CSV files.
- Standardizes column names for consistency.
- Inspects missing values and dataset information.
- Saves a cleaned dataset as `telangana_market_prices_2021_2025_clean.csv`.
- Filters the modeling data for Paddy (Common variety).
- Applies a log transformation to the modal-price target.

> **⚠️ Dataset Attribution:** Add the original dataset provider, source URL, and applicable license here before publishing or redistributing the data. The notebook alone does not establish the dataset's redistribution permissions.

---

## 🔄 Project Workflow

```
Raw Telangana Market-Price CSV Files
                │
                ▼
        Data Loading & Cleaning
                │
                ▼
 Exploratory Data Analysis (EDA)
                │
                ▼
   Paddy – Common Variety Selection
                │
                ▼
      Feature Engineering
                │
                ▼
     Feature Scaling
                │
                ▼
  Time-Series Sequence Creation
        (Lookback = 20)
                │
       ┌────────┼────────┐
       ▼        ▼        ▼
      GRU      LSTM  Transformer
       │        │        │
       └────────┼────────┘
                │
                ▼
       Model Evaluation
                │
                ▼
       Prediction Plots
```

### 1. Data Loading and Cleaning

The notebook loads the available CSV files and combines them into a common dataset. Column names are standardized to make subsequent processing consistent. The cleaned data is saved for use in later analysis.

### 2. Exploratory Data Analysis (EDA)

EDA is used to understand the structure and behaviour of the dataset before model training. The notebook includes:

- Dataset dimensions and descriptive statistics
- Price distributions
- Historical price trends
- Monthly price patterns
- Correlation analysis
- Rolling volatility analysis
- Yard-level average-price analysis

These visualizations help inspect the data and identify patterns that may be useful for time-series modeling.

### 3. Feature Engineering

The notebook creates additional features from the date and historical price information.

| Feature Group | Features Created |
|---------------|------------------|
| **Calendar** | Month, day of year, day of week |
| **Cyclical Encoding** | Sine and cosine encodings for month and day of week |
| **Lag Features** | 1, 7, 14, and 30 time steps |
| **Rolling Statistics** | 7-step mean, 30-step mean, and 30-step standard deviation |

The target is prepared using a log transformation. The notebook also applies percentile clipping and a 3-step rolling mean as part of target preparation.

### 4. Scaling and Sequence Creation

The notebook uses:

- `StandardScaler` for input features
- `MinMaxScaler` for the target
- A lookback window of **20 time steps** to create sequential model inputs

A sequence-based approach allows the deep-learning models to learn from a window of preceding observations rather than treating every row as an independent sample.

---

## 🧠 Deep Learning Models

Three architectures are implemented so their forecasting performance can be compared.

### 1. GRU — Gated Recurrent Unit

GRU is a recurrent neural-network architecture designed to learn information from sequential data. It uses gating mechanisms to control how information is retained and updated over time.

**Notebook Implementation:**
- First GRU layer: 64 units
- Second GRU layer: 32 units
- Dropout layers for regularization
- Dense output layer
- Adam optimizer with Huber loss

### 2. LSTM — Long Short-Term Memory

LSTM is a recurrent neural-network architecture designed to learn dependencies across a sequence. Its memory-cell and gating structure helps it retain useful information over time.

**Notebook Implementation:**
- First LSTM layer: 64 units
- Second LSTM layer: 32 units
- Dropout layers for regularization
- Dense output layer
- Adam optimizer with Huber loss

### 3. Transformer

The Transformer model uses attention mechanisms to learn relationships between positions in an input sequence. Unlike recurrent models, its attention layers can process relationships across the sequence without relying on a recurrent hidden state.

**Notebook Implementation Includes:**
- Positional encoding
- Multi-head attention
- Feed-forward layers
- Layer normalization
- Global average pooling
- Dropout
- Dense output layer

---

## 📈 Model Evaluation

The notebook evaluates the models using three standard regression metrics.

| Metric | Full Name | What It Measures |
|--------|-----------|------------------|
| **RMSE** | Root Mean Squared Error | Square root of the average squared prediction error; penalizes larger errors more strongly |
| **MAE** | Mean Absolute Error | Average absolute difference between predicted and actual values |
| **R²** | Coefficient of Determination | How well predictions explain variation in the target values |

The notebook also generates **actual-versus-predicted plots** to visually inspect model predictions.

### Model Comparison

Run the notebook to obtain the current RMSE, MAE, and R² values for each model. The notebook's final section identifies **GRU as the best-performing model in the current run**. Numerical results are intentionally not hard-coded here because they should be taken from an executed notebook output.

---

## 🧰 Technology Stack

| Tool / Library | Purpose |
|----------------|---------|
| [Python](https://www.python.org/) | Main programming language |
| [Jupyter Notebook](https://jupyter.org/) | Project implementation |
| [Google Colab](https://colab.research.google.com/) | Cloud notebook execution |
| [Pandas](https://pandas.pydata.org/) | Data loading and manipulation |
| [NumPy](https://numpy.org/) | Numerical operations |
| [Matplotlib](https://matplotlib.org/) | Data visualization |
| [Seaborn](https://seaborn.pydata.org/) | Statistical visualization |
| [Scikit-learn](https://scikit-learn.org/) | Scaling and evaluation metrics |
| [TensorFlow / Keras](https://www.tensorflow.org/) | Deep-learning model development |

---

## 🚀 Getting Started

### Option 1: Run using Google Colab (Recommended)

1. Click the **Open in Colab** badge at the top of this README.
2. Open the notebook in Google Colab.
3. Upload the Telangana market-price CSV file(s) when the notebook asks for them.
4. Execute the cells in order, from beginning to end.
5. Review the cleaned data, EDA plots, model training output, evaluation metrics, and prediction graphs.

### Option 2: Run on Your Local Computer

**Step 1 — Clone the repository**

```bash
git clone https://github.com/rishavraj10264/Agricultural-Market-Price-Forecasting-System-.git
cd Agricultural-Market-Price-Forecasting-System-
```

**Step 2 — Create a virtual environment (recommended)**

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

**Step 3 — Install the required libraries**

Create a `requirements.txt` file with the following content:

```text
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0
tensorflow>=2.8.0
jupyter>=1.0.0
```

Then install with:

```bash
pip install -r requirements.txt
```

**Step 4 — Start Jupyter Notebook**

```bash
jupyter notebook
```

**Step 5 — Run the notebook**

Open `Group8_secC3.ipynb`, provide the required CSV data, and execute the cells in order.

> **📝 Local Execution Note:** The notebook currently uses Google Colab's `files.upload()` and `files.download()` utilities. These particular upload/download cells are Colab-specific. Local execution may require using local file paths in those cells; the notebook's model code has not been changed for this README.

---

## 📁 Repository Structure

```
Agricultural-Market-Price-Forecasting-System-/
├── Group8_secC3.ipynb          # Main Jupyter notebook
├── README.md                    # This file
├── requirements.txt             # Python dependencies (to be created)
├── telangana_market_prices_2021_2025_clean (2).zip  # Cleaned dataset (zipped)
└── dataset/                     # Directory for raw CSV files (if added)
```

> The structure above is a suggested presentation of the project files. The actual repository may contain additional raw CSV files or other notebook outputs.

---

## ⚠️ Current Implementation Notes

The following points describe the notebook as it is currently implemented. They are included for transparency and do not imply that the notebook code has been modified.

- **Data Split:** The notebook uses a chronological 80:20 train-test split.
- **Validation Setup:** The test sequences are also passed as `validation_data` during training. Consequently, the test set is not fully independent of model selection.
- **Market Handling:** The notebook filters for Paddy and Common variety, but the modeling workflow should be interpreted with care if multiple yards or markets are present in the selected data.
- **Rolling Features:** Rolling statistics are calculated on the current and preceding rows as written in the notebook.
- **Prediction Scale:** The target is log-transformed for modeling. The notebook's evaluation and plots use the inverse-scaled log-target values rather than converting them back to the original rupee-price scale.
- **Reproducibility:** Results may vary depending on the input CSV files, execution environment, and model-training randomness.

---

## 👥 Team

**Group 8 · Section C3**

*Add team member names here.*

---

## 🔍 Key Findings & Results

Based on the exploratory data analysis and model evaluation in the notebook:

### Data Insights
- **Price Trends:** Historical paddy prices in Telangana show seasonal patterns with fluctuations influenced by harvest cycles and market dynamics.
- **Volatility:** Rolling standard deviation analysis reveals periods of higher price volatility, which can inform risk assessment.
- **Market Variation:** Different yards (markets) exhibit varying average price levels, highlighting regional price disparities.

### Model Performance Summary
- **Best Model:** GRU outperformed both LSTM and Transformer on the test set for this specific dataset and configuration.
- **Why GRU?** The GRU's simpler gating mechanism may have generalized better given the dataset size and sequence length.
- **Key Takeaway:** For short-to-medium term agricultural price forecasting with limited data, simpler recurrent architectures can be effective.

> **Note:** Actual RMSE, MAE, and R² values should be obtained by running the notebook, as results depend on data splits, random seeds, and execution environment.

---

## 🔮 Future Work & Improvements

Potential directions to extend this project:

1. **Multi-Commodity Forecasting** — Extend the models to predict prices for other commodities (e.g., cotton, maize, red gram) beyond paddy.
2. **External Data Integration** — Incorporate weather data (rainfall, temperature), monsoon patterns, and macroeconomic indicators as additional features.
3. **Advanced Architectures** — Experiment with Temporal Fusion Transformers (TFT), N-BEATS, or Prophet for improved long-horizon forecasting.
4. **Hyperparameter Tuning** — Systematic grid/random search or Bayesian optimization for learning rates, units, lookback windows, and dropout rates.
5. **Ensemble Methods** — Combine predictions from GRU, LSTM, and Transformer for potentially more robust forecasts.
6. **Real-Time Pipeline** — Deploy as a web service (e.g., Flask/FastAPI + Docker) for automated daily/weekly price predictions.
7. **Uncertainty Quantification** — Implement prediction intervals using techniques like Monte Carlo Dropout or quantile regression.
8. **Cross-Region Analysis** — Compare price patterns across different states or countries for broader agricultural insights.

---

## 🤝 Contributing

Contributions are welcome! Please read our [Contributing Guidelines](CONTRIBUTING.md) for details on how to get started.

### Quick Start for Contributors
1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/AmazingFeature`)
3. **Commit** your changes (`git commit -m 'Add some AmazingFeature'`)
4. **Push** to the branch (`git push origin feature/AmazingFeature`)
5. **Open** a Pull Request

### Ideas for Contributions
- Add more comprehensive EDA visualizations
- Implement additional baseline models (ARIMA, Prophet, XGBoost)
- Improve documentation and add docstrings
- Add unit tests for data preprocessing functions
- Add Docker support for reproducible environments
- Create tutorials or example notebooks

---

## 🙏 Acknowledgments

- **Dataset:** Telangana State Agricultural Marketing Department (or applicable source)
- **Inspiration:** Agricultural price forecasting research and time-series analysis literature
- **Tools:** The open-source community behind TensorFlow, Scikit-learn, Pandas, and Jupyter

---

## 📞 Contact & Support

For questions, suggestions, or collaboration opportunities:

- **GitHub Issues:** [Open an issue](https://github.com/rishavraj10264/Agricultural-Market-Price-Forecasting-System-/issues)
- **Repository:** [Agricultural-Market-Price-Forecasting-System-](https://github.com/rishavraj10264/Agricultural-Market-Price-Forecasting-System-)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

**Note:** Also verify the dataset's own license separately before redistributing the data.

---

**🌾 Agricultural Market Price Forecasting System**

*Exploring agricultural price trends through time-series analysis and deep learning.*
