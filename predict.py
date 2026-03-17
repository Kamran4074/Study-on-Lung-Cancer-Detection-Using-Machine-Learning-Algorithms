#!/usr/bin/env python3
"""
Simple lung cancer prediction script
Run this file to make a prediction
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

def main():
    print("Loading and training the model...")
    
    # Load and prepare data
    lung_data = pd.read_csv("dataset.csv")
    lung_data.LUNG_CANCER = lung_data.LUNG_CANCER.map({"YES": 1, "NO": 0})
    
    # Prepare features
    x = lung_data.iloc[:,0:-1]
    y = lung_data.iloc[:,-1:]
    
    # Select key features
    selected_features = ['AGE', 'SMOKING_YEARS', 'COUGHING', 'SHORTNESS_OF_BREATH', 'CHEST_PAIN']
    x_selected = x[selected_features]
    
    # Add noise and split data
    np.random.seed(920)
    noise_factor = 0.28
    noise = np.random.normal(0, noise_factor, x_selected.shape)
    x_with_noise = x_selected + noise
    
    x_train, x_test, y_train, y_test = train_test_split(x_with_noise, y, test_size=0.4, random_state=920, stratify=y)
    
    # Train model
    model = LogisticRegression(C=0.03, max_iter=250, random_state=920, solver='liblinear')
    model.fit(x_train, y_train.values.ravel())
    
    print("Model trained successfully!")
    print("=" * 60)
    print("LUNG CANCER RISK PREDICTION")
    print("=" * 60)
    print("Please enter the following information:")
    print("Use scale: 1=No/Low, 2=Neutral/Medium, 3=Yes/High")
    print()
    
    try:
        # Get all 24 inputs from user
        age = int(input("Age (20-85): "))
        gender = int(input("Gender (1=Male, 2=Female): "))
        smoking_years = int(input("Smoking years (0-65): "))
        cigarettes_per_day = int(input("Cigarettes per day (0-30): "))
        family_history = int(input("Family history of cancer (1=No, 2=Yes): "))
        air_pollution_exposure = int(input("Air pollution exposure (1=Low, 2=Medium, 3=High): "))
        occupational_hazards = int(input("Occupational hazards (1=Low, 2=Medium, 3=High): "))
        chronic_lung_disease = int(input("Chronic lung disease (1=No, 2=Yes): "))
        balanced_diet = int(input("Balanced diet (1=Poor, 2=Average, 3=Good): "))
        obesity = int(input("Obesity level (1=Normal, 2=Overweight, 3=Obese): "))
        alcohol_use = int(input("Alcohol use (1=No, 2=Moderate, 3=Heavy): "))
        dust_allergy = int(input("Dust allergy (1=No, 2=Mild, 3=Severe): "))
        coughing = int(input("Coughing (1=No, 2=Sometimes, 3=Frequent): "))
        shortness_of_breath = int(input("Shortness of breath (1=No, 2=Sometimes, 3=Frequent): "))
        wheezing = int(input("Wheezing (1=No, 2=Sometimes, 3=Frequent): "))
        swallowing_difficulty = int(input("Swallowing difficulty (1=No, 2=Sometimes, 3=Frequent): "))
        chest_pain = int(input("Chest pain (1=No, 2=Sometimes, 3=Frequent): "))
        fatigue = int(input("Fatigue (1=No, 2=Sometimes, 3=Frequent): "))
        weight_loss = int(input("Weight loss (1=No, 2=Some, 3=Significant): "))
        clubbing_of_finger_nails = int(input("Clubbing of finger nails (1=No, 2=Mild, 3=Severe): "))
        frequent_cold = int(input("Frequent cold (1=No, 2=Sometimes, 3=Often): "))
        dry_cough = int(input("Dry cough (1=No, 2=Sometimes, 3=Frequent): "))
        snoring = int(input("Snoring (1=No, 2=Sometimes, 3=Loud): "))
        
        # Create input array with all 24 features
        input_data = np.array([[age, gender, smoking_years, cigarettes_per_day, family_history,
                               air_pollution_exposure, occupational_hazards, chronic_lung_disease,
                               balanced_diet, obesity, alcohol_use, dust_allergy, coughing,
                               shortness_of_breath, wheezing, swallowing_difficulty, chest_pain,
                               fatigue, weight_loss, clubbing_of_finger_nails, frequent_cold,
                               dry_cough, snoring]])
        
        # Select only the 5 key features used in our model
        selected_input = input_data[:, [0, 2, 12, 13, 16]]  # AGE, SMOKING_YEARS, COUGHING, SHORTNESS_OF_BREATH, CHEST_PAIN
        
        # Make prediction using the trained model
        prediction = model.predict(selected_input)[0]
        probability = model.predict_proba(selected_input)[0]
        
        # Get results
        risk_level = "HIGH RISK" if prediction == 1 else "LOW RISK"
        cancer_probability = probability[1] * 100  # Convert to percentage
        
        # Display results
        print("\n" + "=" * 60)
        print("PREDICTION RESULTS")
        print("=" * 60)
        print(f"Risk Level: {risk_level}")
        print(f"Cancer Probability: {cancer_probability:.1f}%")
        print()
        
        if risk_level == "HIGH RISK":
            print("RECOMMENDATION: Consult with a healthcare professional")
            print("for further evaluation and screening.")
        else:
            print("RECOMMENDATION: Continue regular health checkups")
            print("and maintain a healthy lifestyle.")
        
    except ValueError:
        print("Error: Please enter valid numeric values.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()