# DL-Optimization-Project

Model optimization and compression experiments evaluating **MobileNetV2**, **ResNet50**, and **VGG16** across two image classification datasets: **Cats vs. Dogs** and **Leather**. The repository tracks implementations for pruning, dropout regularization, and post-training quantization (INT8 PTQ), along with supporting documentation and experimental data sheets.

---

## Repository Structure

```text
DL-Optimization-Project/
├── IMPLEMENTATIONS/
│   ├── cats and dogs/        # Cats vs. Dogs classification & optimization scripts
│   └── leather/              # Leather classification & optimization scripts (21 files)
│       ├── MobileNetV2_automation.py
│       ├── ResNet_50_applications.py
│       ├── VGG16Applications.py
│       ├── VGG16_INT8_PTQ.py
│       └── ...
├── DOCUMENTS/                # Project documentation, reports, and data sheets
├── .gitignore
└── README.md
```

---

## Models & Optimization Techniques

- **Architectures:** `MobileNetV2`, `ResNet50`, `VGG16`
- **Datasets:**
  - `cats_vs_dogs` (via TensorFlow Datasets)
  - `leather` (custom dataset scripts)
- **Optimization Methods:**
  - Structured/unstructured pruning
  - Dropout regularization
  - Post-Training Quantization (INT8 PTQ)

---

## Environment & Usage

Most scripts are designed to run in **Google Colab** or a local Python environment with TensorFlow / Keras.

### 1. Clone the repository
```bash
git clone https://github.com/sanjaysr27/DL-Optimization-Project.git
cd DL-Optimization-Project
```

### 2. Install core dependencies
```bash
pip install tensorflow tensorflow-datasets numpy pandas matplotlib
```

### 3. Run an implementation script
Navigate into either dataset folder and execute the script you want to evaluate, for example:

```bash
python "IMPLEMENTATIONS/leather/VGG16_INT8_PTQ.py"
```

> **Note:** Scripts written for Google Colab may include dataset paths or Drive mounts—adjust file paths if running locally.

### 4. Add and push this README from macOS Terminal
Save this file as `README.md` inside `~/Desktop/Projects/DL Optimization Project/`, then run:

```bash
cd ~/Desktop/Projects/"DL Optimization Project"
git add README.md
git commit -m "Add README.md"
git push origin main
```

---

## Documentation & Results

Experimental metrics, spreadsheets, and supporting documents are organized under [`DOCUMENTS/`](DOCUMENTS/).

---

## Notes on Large Files & Licensing

- Large archive backups (`.zip`) are excluded via `.gitignore` to keep the repository lightweight.
- If you redistribute or reference third-party papers/documents included under `DOCUMENTS/`, follow their original licenses and attribution terms.
