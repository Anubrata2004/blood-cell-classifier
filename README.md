#  Blood Cell Type Classifier

A CNN-powered medical imaging tool that classifies 8 types of blood cells from microscope images.

##  Results
- **Test Accuracy:** 95.09% on BloodMNIST test set
- **Dataset:** BloodMNIST (MedMNIST v2) — 17,092 images, 8 classes
- **Architecture:** Custom CNN + Data Augmentation

## 🔬 Classes
| Class | Accuracy |
|---|---|
| Platelet | 99.8% |
| Eosinophil | 99.4% |
| Neutrophil | 96.5% |
| Erythroblast | 94.5% |
| Basophil | 94.3% |
| Lymphocyte | 94.2% |
| Immature Granulocyte | 91.7% |
| Monocyte | 83.5% |

##  Features
- Real-time blood cell classification
- Grad-CAM visualization — shows what the model focuses on
- Auto image quality correction (brightness, contrast, noise)
- Confidence scores per class

##  Setup
```bash
pip install -r requirements.txt
streamlit run app.py
```

##  Model
- Custom CNN: Conv2D (32→64→128) + BatchNorm + Dropout
- Data augmentation: flip, rotation, zoom
- Two-phase training: LR 0.001 → 0.0001
- Trained on Google Colab

##  Project Structure
blood_cell_app/
├── app.py               # Streamlit app
├── class_names.json     # Class labels
├── requirements.txt     # Dependencies
└── README.md