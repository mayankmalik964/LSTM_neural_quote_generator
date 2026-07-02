# ⚡ Neural Quote Generator (LSTM)

A deep learning-based text generation model trained on a quotes dataset to predict the next word in a sequence. Features a sleek, responsive, cyberpunk-themed Streamlit UI.

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red.svg)

---

## 🚀 Features

- **Sequential LSTM Model:** Trained on `qoute_dataset.csv` for next-word token prediction.
- **Cyberpunk UI Theme:** Styled using custom HSL palettes, neon glows, glassmorphism cards, Orbitron/Rajdhani typography, and animated scanlines.
- **Double-Click Launcher:** Instantly boot the server with a simple Windows Batch script (`Start_Quote_Generator.bat`).

---

## 🛠️ Model Architecture

- **Embedding Layer:** Input vocab size of 9,000, output dimensions of 50.
- **LSTM Layer:** 128 units to capture sequence patterns.
- **Dense Layer:** 9,000 units with Softmax activation for probability distribution over vocabulary.
- **Optimization & Loss:** Trained using the Adam optimizer and Categorical Crossentropy.

---

## 📥 Getting Started

### Prerequisites

Make sure Python (or Anaconda) is installed. Install dependencies:

```bash
pip install -r requirements.txt
```

### Running the App

#### Windows (Easiest)
Simply double-click the **`Start_Quote_Generator.bat`** file in the project folder.

#### Manual command
Or run the server manually in your terminal:
```bash
streamlit run app.py
```

---

## 📂 Project Structure

- `app.py` - Core Streamlit application & custom UI styling.
- `Start_Quote_Generator.bat` - Automated launcher for Windows.
- `lstm_model.h5` - Pre-trained Keras model.
- `tokenizer.pkl` - Serialized Keras Tokenizer.
- `max_len.pkl` - Serialized sequence padding length.
- `requirements.txt` - Project dependencies.
