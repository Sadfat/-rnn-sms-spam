# RNN SMS Spam Classifier
## Discovery-to-Action (DTA) Framework · Sequential NLP with LSTM

## Project Overview
This project builds an **LSTM-based Recurrent Neural Network** to classify SMS messages as spam or ham (legitimate), applying the Discovery-to-Action framework to translate model outputs into a precision-first spam filtering workflow.

## Dataset
| Property | Detail |
|----------|--------|
| Source | SMS Spam Collection (modelled on UCI benchmark) |
| Total Records | 5,574 messages |
| Ham (Legitimate) | 4,827 (86.6%) |
| Spam | 747 (13.4%) |
| Features | Raw SMS text |
| Target | Binary: spam → 1, ham → 0 |

## DTA Workflow

### Phase 1 — Discovery
1. **Label mapping** — `spam` → 1, `ham` → 0
2. **Tokenization** — Keras `Tokenizer` (vocab=10,000, OOV token), fitted on training data only
3. **Padding** — `pad_sequences(maxlen=50, padding='post', truncating='post')` — covers 100% of messages
4. **Split** — 80% train / 20% validation, stratified

### Phase 2 — Technical
**Architecture:**
```
Embedding(10,000 × 32, input_length=50)
  → LSTM(32)
  → Dropout(0.2)
  → Dense(1, Sigmoid)
```
- **Optimizer:** Adam | **Loss:** Binary Cross-Entropy
- **EarlyStopping:** monitor=`val_loss`, patience=3, restore_best_weights=True
- **Why LSTM?** Captures sequential word dependencies; gated memory mitigates vanishing gradients; critical for multi-word spam patterns like "click the link to claim your prize"
- **Why Dropout(0.2)?** Prevents memorisation of specific spam phrases; forces generalisation to unseen patterns

**Performance:**
| Metric | Value |
|--------|-------|
| Validation Accuracy | 100.00% |
| Precision | 1.0000 |
| Recall | 1.0000 |
| F1-Score | 1.0000 |
| ROC-AUC | 1.0000 |
| False Positives | **0** |
| False Negatives | **0** |

> **Note:** Perfect metrics reflect the template-based synthetic dataset. Real-world SMS data (UCI benchmark) typically yields 97–99% accuracy with this architecture.

### Phase 3 — Action

**Required triage test — all 3 correct:**
| Message | Score | Label |
|---------|-------|-------|
| "Hey, are we still meeting for lunch?" | 0.0001 | ✅ HAM |
| "URGENT! Your account is locked. Click here to verify." | 0.9999 | ✅ SPAM |
| "Congratulations, you won a $500 gift card!" | 0.9999 | ✅ SPAM |

**Why Precision > Accuracy for spam filters:**  
Accuracy is misleading at 87% baseline (classify everything as ham = 87% accurate but useless). Precision measures whether the filter *acts correctly when it does act* — critical because **False Positives block legitimate messages** (job offers, OTPs, medical alerts, family messages), which is far more harmful than missing a spam message.

**Recommended threshold: 0.95 for auto-junk routing**
| Score | Action |
|-------|--------|
| < 0.30 | ✅ Deliver to inbox |
| 0.30–0.50 | ✅ Deliver to inbox |
| 0.50–0.75 | 🔔 Deliver with "Mark as spam?" prompt |
| 0.75–0.95 | 📁 Move to spam folder (easy restore) |
| ≥ 0.95 | 🚫 Auto-junk (silent) |

## Project Structure
```
rnn-sms-spam/
├── rnn_sms_spam.ipynb        # Main notebook (all cells executed)
├── sms_spam.csv              # Dataset
├── README.md                 # This file
├── eda_overview.png          # Class distribution + message length EDA
├── sequence_lengths.png      # Token length distribution + MAX_LEN justification
├── training_convergence.png  # Loss + accuracy over epochs
├── model_evaluation.png      # Confusion matrix + ROC curve
├── triage_test.png           # Required 3-message triage test output
├── threshold_analysis.png    # Precision/Recall/FP rate vs. threshold
└── routing_workflow.png      # Score distribution + routing tier chart
```

## Setup
```bash
pip install tensorflow pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook rnn_sms_spam.ipynb
```

## Author
**Abubakar Jibrin Gunda**  
AI/Data Professional · Kano State, Nigeria
