# 🛡️ Unified Threat Detector — Intrusion · URL · Phishing-Email

A machine-learning cybersecurity project with a Streamlit dashboard that detects:

- **Network intrusions** (NSL-KDD dataset)
- **Malicious / phishing URLs** (lexical feature engineering)
- **Phishing emails** (TF-IDF + classical ML)
- **Phishing screenshots and QR codes** (OCR + QR decoding feeding the models above)

## Results

| Task | Best model | Accuracy | Precision | Recall | F1 |
|------|-----------|----------|-----------|--------|----|
| Intrusion detection | Random Forest | 99.64% | 99.72% | 99.50% | 99.61% |
| Phishing email | Logistic Regression | 98.45% | 98.09% | 98.94% | 98.52% |
| Malicious URL | Random Forest | 94.12% | 92.89% | 89.17% | 91.00% |

Several algorithms were compared per task (Random Forest, Gradient Boosting, Logistic Regression, SVM, KNN, Naive Bayes, Voting Classifier). Full tables are in `cyber_ml/models/metrics_*.csv`.

## Features

- Side-by-side model comparison tab
- Hybrid URL detection: ML score combined with a trusted-domain rule that resists tricks like `google.com.evil.xyz`
- "Scan email + links" mode extracts every URL from an email and scores each one
- Upload an email screenshot or QR code and get a verdict
- Batch intrusion detection from an uploaded CSV

## Screenshots

### URL detection
Hybrid ML + trusted-domain rule (top) and a malicious URL flagged at 99% risk (bottom).

![Trusted URL](docs/01_url_trusted_safe.png)
![Malicious URL](docs/02_url_malicious.png)

### Phishing email detection
A legitimate work email scores low, while prize-scam and account-suspension emails are flagged.

![Safe email](docs/06_email_safe.png)
![Phishing email - prize scam](docs/07_email_phishing_prize.png)
![Phishing email - account suspended](docs/08_email_phishing_account.png)

### Scan email + links
The email text and every URL inside it are scored together to give one overall verdict.

![Scan email and links](docs/05_scan_email_and_links.png)

### QR code scanning
A QR code is decoded, and the hidden URL is checked by the URL model.

![QR code scan](docs/04_qr_code_scan.png)

### Network intrusion detection (CSV upload)
Upload network traffic records and get benign/attack predictions per row.

![Intrusion detection](docs/03_intrusion_csv.png)

### Model comparison
Metrics for every algorithm tested on each task.

![Email metrics](docs/09_metrics_email.png)
![Intrusion and URL metrics](docs/10_metrics_intrusion_url.png)

## Project structure

```
cyber_ml/
├── app.py               # Streamlit dashboard
├── features.py          # URL feature extraction (shared by training + app)
├── train_url.py         # Train URL detector
├── train_email.py       # Train phishing-email detector
├── train_tabular.py     # Train intrusion detector (NSL-KDD)
├── make_test_csv.py     # Evaluate on unseen KDDTest+ and build a demo CSV
├── models/              # Metrics + small trained models
└── requirements.txt
testing mails/           # Sample emails, URLs and QR images for demos
docs/                    # Dashboard screenshots used in this README
```

## Setup

```bash
git clone https://github.com/laibashahzadi546-byte/cyber-threat-detector-ml.git
cd cyber-threat-detector-ml/cyber_ml
pip install -r requirements.txt
```

For image/OCR scanning, install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) as well.

## Datasets

Datasets are not stored in this repo (size limits). Download them and place them in `cyber_ml/data/`:

- **NSL-KDD** (intrusion) — University of New Brunswick, files `KDDTrain+.txt` and `KDDTest+.txt`
- **Malicious URLs** — Kaggle, `malicious_phish.csv`
- **Phishing emails** — Kaggle phishing-email collection (CEAS_08, Enron, Ling, Nazario, Nigerian Fraud, SpamAssassin)

## Train the models

```bash
python train_tabular.py --csv data/KDDTrain+.txt --nsl-kdd --name intrusion --pca
python train_url.py --csv data/malicious_phish.csv
python train_email.py --csv data/email/phishing_email.csv
```

## Run the dashboard

```bash
streamlit run app.py
```

## Tech stack

Python · scikit-learn · pandas · NumPy · Streamlit · OpenCV · Tesseract (pytesseract) · joblib

## Limitations and future work

- URL model uses lexical features only (no WHOIS, DNS or page content) and can over-flag legitimate long URLs (e.g. a raw 93% score on a YouTube link); a trusted-domain rule caps these false positives
- Add domain-age/WHOIS features and a larger benign URL set to reduce false positives
- Add SHAP explanations so users see *why* something was flagged
- Deploy a live demo on Streamlit Community Cloud
- Add unit tests and a CI workflow

## Author

**Laiba Shahzadi** — [LinkedIn](https://www.linkedin.com/in/laiba-shahzadi-397a85329) · [GitHub](https://github.com/laibashahzadi546-byte)
