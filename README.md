# Graduate Admission Neural Network

This project trains a small neural-network classifier and provides a basic Streamlit form for predicting a derived admission class.

## Dataset

`data/Admission.csv` contains 500 applicants. `Serial_No` is excluded. `Admit_Chance` is converted to a binary target: 1 when the value is at least 0.80 and 0 otherwise.

## Model and preprocessing

`University_Rating` and `Research` are converted to dummy variables, the seven input fields are Min-Max scaled, and an `MLPClassifier` is trained with one hidden layer of three neurons, tanh activation, batch size 50, and 200 iterations.

## Folder structure

```text
app.py
data/Admission.csv
src/data.py
src/preprocessing.py
src/model.py
src/decorators.py
src/utils.py
logs/app.log
requirements.txt
```

## Installation and run

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Prediction workflow

The app loads the dataset, trains and caches the model, applies the same encoding and scaling to the entered profile, and displays the binary class and probability.

## Logging and errors

Important function calls and failures are written to `logs/app.log`. Missing files, missing columns, invalid values, and prediction failures are shown with a friendly Streamlit error.