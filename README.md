# ECG Arrhythmia Classification with Domain Adaptation

Real-time ECG analysis and arrhythmia detection using deep learning models trained on MIT-BIH and INCART databases. This project focuses on cross-database generalization through domain adaptation techniques.

## Overview

This system analyzes ECG signals to detect and classify cardiac arrhythmias with emphasis on high-risk ventricular beats (PVCs, ventricular escape, fusion beats). The models were trained on MIT-BIH Arrhythmia and Supraventricular databases, then fine-tuned on INCART data to improve generalization across different recording conditions.

**Best Model Performance:** 98.92% accuracy, 98.12% high-risk recall (Hybrid CNN-LSTM, 20% adaptation)

## Features

- **Beat-by-beat classification:** Normal, Moderate Risk (supraventricular), High Risk (ventricular)
- **VT detection:** Identifies ventricular tachycardia runs (3+ consecutive high-risk beats)
- **Multi-channel processing:** Handles dual-channel ECG data
- **Multiple file formats:** WFDB (.dat/.hea), CSV, synthetic data generation
- **Clinical risk assessment:** Risk stratification based on arrhythmia burden thresholds
- **Interactive visualization:** Real-time signal processing and R-peak detection

## Models

Trained 7 different architectures with domain adaptation:

| Model | Accuracy | High-Risk Recall | Adaptation |
|-------|----------|------------------|------------|
| **Hybrid CNN-LSTM** | 98.92% | 98.12% | 20% INCART |
| Simple CNN | 98.85% | 97.82% | 20% INCART |
| Attention CNN | 98.21% | 97.84% | 20% INCART |
| LSTM | 97.91% | 97.28% | 20% INCART |
| Hybrid CNN-LSTM (5%) | 97.88% | 96.93% | 5% INCART |

All models use 180-sample windows (0.5s at 360Hz) with dual-channel input.

## Project Structure

```
arrhythmia_classification/
├── app.py                          # Main Streamlit entry point
├── requirements.txt                # Python dependencies
│
├── streamlit_app/                  # Web application
│   └── pages/
│       ├── analysis_simple.py      # ECG upload, R-peak detection, beat extraction
│       ├── classification_simple.py # Model inference and risk assessment
│       └── visualization_simple.py  # Model performance metrics and plots
│
├── notebooks/                      # Training experiments
│   └── Domain_Adaptation_Exp4_6_Complete.ipynb
│
├── output_adaption/                # Trained models and results
│   ├── models_adaptation/          # .keras model files
│   │   ├── exp4_5pct/             # 5% INCART adaptation
│   │   └── exp6_20pct/            # 20% INCART adaptation (best)
│   ├── results_adaptation/         # Performance CSVs
│   └── visualizations_adaptation/  # Training plots
│
└── output_cross_db/                # Pre-training results
    ├── results_cross_db/
    └── visualizations_cross_db/
```

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/ecg-analysis.git
cd ecg-analysis/arrhythmia_classification

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run application
streamlit run app.py
```

Opens at `http://localhost:8501`

## Usage

### 1. ECG Analysis Page
- Upload ECG file (WFDB, CSV) or generate synthetic data
- Apply bandpass filter (0.5-40 Hz) and normalize signal
- Detect R-peaks using Pan-Tompkins algorithm
- Extract beats around R-peaks (90 samples before/after)
- Prepare beats for classification (dual-channel format)

### 2. Classification Page
- Select model (Hybrid CNN-LSTM recommended)
- Classify pre-extracted beats
- View beat-by-beat predictions with confidence scores
- Get clinical risk assessment:
  - **< 1% arrhythmia burden:** Normal
  - **1-3%:** Moderate Risk
  - **≥ 3%:** High Risk
  - **VT runs detected:** Critical - Life Threatening
- Download detailed results and summary report

### 3. Visualization Page
- Compare model performance across experiments
- View confusion matrices and ROC curves
- Analyze training history (accuracy/loss curves)
- Cross-database generalization analysis
- Per-class metrics (precision, recall, F1)

## Training Methodology

**Phase 1: Pre-training**
- Combined MIT-BIH Arrhythmia + Supraventricular databases
- Class mapping: Normal, SUP (A/S/J beats), VE (V/E/F beats)
- 50 epochs with callbacks (EarlyStopping, ReduceLROnPlateau)
- Results: ~65-85% accuracy on INCART (domain shift issue)

**Phase 2: Domain Adaptation**
- Fine-tuned on INCART database (5% and 20% of training data)
- Improved generalization to different recording conditions
- Results: 97-99% accuracy, significant improvement in high-risk recall

**Key Finding:** Domain adaptation essential for clinical deployment. Models trained only on MIT-BIH struggled with INCART data due to different recording equipment and patient populations.

## Clinical Risk Assessment

Risk thresholds based on ventricular arrhythmia burden:

- **VT Runs (3+ consecutive):** Critical emergency, immediate evaluation
- **≥ 3% high-risk beats:** High risk, urgent cardiology evaluation
- **1-3% high-risk beats:** Moderate risk, evaluation within 1-2 weeks
- **< 1% high-risk beats:** Normal, routine monitoring

High-risk beats include:
- **V:** Premature Ventricular Contractions (PVCs)
- **E:** Ventricular Escape Beats
- **F:** Fusion Beats

## Known Limitations

**VT Detection Challenge:** Models were trained predominantly on isolated ventricular ectopy, not VT episodes. Training data imbalance (~95% isolated PVCs, <1% VT runs) means the model sometimes misses ventricular beats within VT runs.

**Current Mitigation:**
- Lowered VT threshold to 2 consecutive beats
- Probability-based beat recovery (>30% high-risk confidence)
- Gap-filling algorithm (detects VT with 1 missed beat)
- Cluster-based warnings for high burden (≥10%)

**Future Work:** Retrain with VT-augmented data or implement sequence-based architecture for better temporal pattern recognition.

## Deployment

### Streamlit Cloud (Free)
```bash
# Push to GitHub
git add .
git commit -m "Deploy ECG app"
git push origin main

# Go to share.streamlit.io
# Connect GitHub repo
# Set main file: arrhythmia_classification/app.py
# Deploy
```

Your app will be live at `https://your-app.streamlit.app`

### Docker
```bash
docker build -t ecg-app .
docker run -p 8501:8501 ecg-app
```

### Google Cloud Run
```bash
gcloud builds submit --tag gcr.io/PROJECT_ID/ecg-app
gcloud run deploy ecg-app --image gcr.io/PROJECT_ID/ecg-app --platform managed
```

See `DEPLOYMENT_GUIDE.md` for detailed instructions.

## Technical Details

**Signal Processing:**
- Bandpass filter: 0.5-40 Hz (4th order Butterworth)
- R-peak detection: Pan-Tompkins algorithm with adaptive thresholding
- Beat extraction: 180 samples (90 before R-peak, 90 after)
- Normalization: Per-beat z-score normalization

**Model Architecture (Hybrid CNN-LSTM):**
```
Input: (batch, 180, 2)
├── Conv1D(64) + MaxPool + Dropout
├── Conv1D(128) + MaxPool + Dropout
├── Bidirectional LSTM(64)
├── Dense(64) + Dropout
└── Output: Dense(3, softmax)

Trainable params: 156,803
Training time: ~10 minutes (GPU)
```

**Data Augmentation:**
- Amplitude scaling (0.9-1.1x)
- Time shifting (±5 samples)
- Gaussian noise (SNR > 20dB)

## Research Notebooks

Training experiments and analysis are documented in Jupyter notebooks:

- `Domain_Adaptation_Exp4_6_Complete.ipynb`: Full training pipeline with 5% and 20% adaptation experiments
- Results include per-class metrics, confusion matrices, ROC curves, and training histories

## Performance Analysis

**High-Risk Beat Detection (Most Important):**
- Hybrid CNN-LSTM: 98.12% recall
- Simple CNN: 97.82% recall
- Attention CNN: 97.84% recall

**Moderate-Risk Beat Detection (Challenging):**
- Best: 79.92% recall (Hybrid CNN-LSTM)
- Challenge: Class imbalance in training data

**Overall Accuracy:**
- All models achieve >97% accuracy
- Best: 98.92% (Hybrid CNN-LSTM, 20% adaptation)

## Datasets Used

- **MIT-BIH Arrhythmia Database:** 48 half-hour recordings, 360 Hz
- **MIT-BIH Supraventricular Database:** 78 half-hour recordings, 128 Hz (resampled to 360 Hz)
- **INCART Database:** 75 recordings, 257 Hz (resampled to 360 Hz)

PhysioNet: https://physionet.org/

## Dependencies

Core libraries:
- TensorFlow 2.15.0 (deep learning)
- Streamlit 1.31.0 (web interface)
- WFDB 4.1.0 (ECG file handling)
- SciPy 1.11.2 (signal processing)
- NumPy, Pandas, Matplotlib, Seaborn

See `requirements.txt` for complete list.

## Acknowledgments

- PhysioNet for providing the MIT-BIH and INCART databases
- WFDB library maintainers for ECG file format support
- Streamlit team for the excellent web framework

## Medical Disclaimer

This software is for research and educational purposes only. It has not been clinically validated and should not be used for medical diagnosis or treatment decisions. Always consult qualified healthcare professionals for medical advice.

The model may miss ventricular tachycardia episodes due to training data limitations. Clinical ECG interpretation should always be performed by trained medical personnel.

## License

MIT License - see LICENSE file for details.

---

**Questions or issues?** Open an issue on GitHub or check the deployment guide for troubleshooting.

**Live Demo:** [Your Streamlit Cloud URL]
