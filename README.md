# MetroGuard AI 🚆
### Unsupervised Anomaly Detection for Railway Compressor Systems

MetroGuard AI is an end-to-end Machine Learning project designed to detect abnormal operating conditions in railway air production units using **Unsupervised Learning**.

The project analyzes industrial sensor measurements to identify unusual compressor behavior without relying on labeled fault data. Its objective is to support predictive maintenance, improve equipment reliability, and help identify potential failures before they become critical.

## 🎯 Project Objectives

- Detect abnormal operating patterns in railway compressor systems.
- Apply unsupervised machine learning to industrial time-series sensor data.
- Engineer meaningful features from raw sensor measurements.
- Monitor compressor conditions through an interactive dashboard.
- Deploy the anomaly detection model through a REST API.
- Track experiments and maintain a reproducible ML pipeline.

## 📊 Dataset

The project uses industrial air production unit sensor data.

The dataset contains measurements such as:

- TP2 and TP3 pressure
- H1 pressure
- DV pressure
- Reservoir pressure
- Oil temperature
- Motor current
- Compressor and other digital operating signals

The data is time-dependent, making temporal patterns important for understanding compressor behavior.

## ⚙️ Machine Learning Approach

MetroGuard AI uses **Unsupervised Anomaly Detection**.

The model learns patterns from normal operating data and identifies observations that significantly deviate from learned behavior.

The project explores anomaly detection algorithms, including:

- Isolation Forest
- Local Outlier Factor (LOF)
- One-Class Support Vector Machine (One-Class SVM)

The final model is selected based on its ability to identify meaningful abnormal operating patterns and its suitability for the deployment environment.

## 🔧 Feature Engineering

Additional features are generated from existing sensor measurements to capture relationships between signals.

Examples include:

- Pressure difference between TP2 and TP3.
- Oil temperature variation between consecutive measurements.

These features provide additional information about compressor operating conditions.

## 🏗️ Project Architecture

```text
MetroGuard-AI/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── features/
│   ├── models/
│   └── api/
│
├── models/
│
├── streamlit_app.py
├── requirements.txt
├── params.yaml
└── README.md
```

## 🚀 Technologies

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Experiment Tracking | MLflow |
| API Development | FastAPI |
| Dashboard | Streamlit |
| Visualization | Plotly |
| Containerization | Docker |
| Version Control | Git, GitHub |
| Data Versioning | DVC |

## 📈 Interactive Dashboard

The Streamlit dashboard provides:

- Live compressor condition monitoring.
- Sensor measurements visualization.
- Anomaly detection results.
- Anomaly score monitoring.
- Individual sensor contribution analysis.
- CSV replay and historical readings.

## 🌐 API Deployment

The trained anomaly detection model is exposed through a FastAPI REST API.

The API allows users to submit sensor measurements and receive anomaly detection results.

## 💻 Installation

Clone the repository:

```bash
git clone https://github.com/imenemhira/MetroGuard-AI-Unsupervised-Anomaly-Detection-for-Railway-Compressor-Systems.git

cd MetroGuard-AI-Unsupervised-Anomaly-Detection-for-Railway-Compressor-Systems
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Running the Application

Start the FastAPI server:

```bash
uvicorn main:app --reload
```

Launch the Streamlit dashboard in another terminal:

```bash
streamlit run streamlit_app.py
```

## 🔮 Future Improvements

- Real-time sensor data integration.
- Advanced temporal anomaly detection.
- Automated model retraining.
- Docker-based deployment.
- Production monitoring and alerting.

## 👩‍💻 Author

**Imen Mhira**

Machine Learning | MLOps | Artificial Intelligence

GitHub: [@imenemhira](https://github.com/imenemhira)

---

*MetroGuard AI — Intelligent monitoring for more reliable railway compressor systems.*
