from flask import Flask, render_template, request
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder

import numpy as np

app = Flask(__name__)
data=pd.read_csv('covid_file.csv')


# Load your trained model
model = pickle.load(open('LogisticRegressionModel.pkl', 'rb'))



@app.route('/')
def home():
    citys=sorted(data['city'].unique())
    
    return render_template('index.html',citys=citys)

@app.route('/predict', methods=['POST'])
def predict():
    try:
       
       age = float(request.form.get('age'))
 
        
       gender = request.form.get('gender')
        
       fever = float(request.form.get('fever'))
       cough = request.form.get('cough')
       city = request.form.get('city')
       

       if cough== "Yes" :
           cough_value=1
       else :
           cough_value=0  




       features = pd.DataFrame([[age,
            gender,  fever, cough_value,city,
        ]], columns=[
            'age','gender', 'fever', 'cough', 'city', 
        ])

        # Ensure everything is numeric
       

        # Make prediction
       prediction = model.predict(features)[0]

        # Convert prediction to readable result
       result = "Yes (Covid  patient)" if prediction == 0 else "No (No Covid detected)"

       return render_template('index.html', prediction=result)

    except Exception as e:
       raise e


if __name__ == '__main__':
    app.run(debug=True)
