# Iris Species Classification

Final Data Mining project to classify iris species based on four floral measurements.

## Objective
Build a multiclass classification model that predicts the species of an Iris flower using:
- SepalLengthCm
- SepalWidthCm
- PetalLengthCm
- PetalWidthCm

## Methodology
1. Load and clean the dataset.
2. Exploratory data analysis.
3. Train/test split.
4. Train a classification model.
5. Evaluate with Accuracy, Precision, Recall, and F1.
6. Deploy with Streamlit using an interactive dashboard.

## Model
A pipeline was used with:
- `StandardScaler`
- `SVC(kernel="rbf", probability=True)`

## Files
- `Proyect.py`: main Streamlit app.
- `train_model.py`: model training and saving.
- `iris_model.joblib`: trained model.
- `metrics.json`: model metrics.
- `Iris.csv`: original dataset.
- `requirements.txt`: dependencies.
- `README.md`: documentation.

## Local Run
```bash
pip install -r requirements.txt
python train_model.py
streamlit run Proyect.py
```

## Team Member
Ayala Cassiani Orlando José

## StreanLit App
https://47xury4w2ccuxcjbzwqvzm.streamlit.app

## Video
https://1drv.ms/v/c/36cc552fa283c7b1/IQBh1BhlBrUwSJhkPcqS-_23Ad1LNms7QMf-IgfUZ7A9rtU?e=X9ui1p
