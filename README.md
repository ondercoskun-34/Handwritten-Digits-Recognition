# DigitInk · Handwritten Digit Recognition

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://digitink-ondercoskun.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-98.61%25-success)

Draw a digit with your mouse or finger and see the 64 pixels the CNN uses to classify it. The app shows the three most likely digits and their model scores.

![DigitInk prediction screen](app.png)

## Results

The [scikit-learn Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) contains 1,797 grayscale images across ten classes. The notebook and packaged model use the same 80/20 split with random_state=42.

| Model | Correct / 360 | Test accuracy |
|---|---:|---:|
| Gaussian Naive Bayes | 305 | 84.72% |
| CNN · DigitInk | 355 | 98.61% |

The app uses the original model.keras exported by the notebook. The held-out scores describe dataset images. Freehand drawings can differ in stroke width, position and shape. Confidence scores can be high even for incorrect predictions.

## Run locally

Use Python 3.12 on Linux or Windows in a fresh virtual environment.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy

Upload the extracted project contents to GitHub. In Streamlit Community Cloud choose the repository, main branch, app.py and Python 3.12.

## Training

See 16-HandwrittenDigits.ipynb for exploration and evaluation. The notebook also includes the training code. Retraining can change the results.

Project inspiration · [Aman Kharwal, Handwritten Digits](https://amanxai.com/2020/05/09/data-science-project-on-handwritten-digits/)

**Önder Coşkun · Data Scientist**
