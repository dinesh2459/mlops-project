import mlflow
import numpy as np

# 1. Connect to server
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Inference_Tests") # Create a separate experiment for checks

# 2. Define the input
sample_data = np.array([[6.7, 3.0, 5.2, 2.3]])

# 3. Load Model
model_name = "Iris_logistic_regresssion"
version = 1
model = mlflow.pyfunc.load_model(f"models:/{model_name}/{version}")

# 4. Predict AND Log to MLflow
with mlflow.start_run(run_name="Test_Prediction_1"):
    # Make the prediction
    prediction = model.predict(sample_data)[0]
    
    print(f"Prediction: {prediction}")
    
    # LOG IT TO THE SERVER
    mlflow.log_param("input_data", str(sample_data))
    mlflow.log_param("predicted_class", int(prediction))
    
    print("Logged prediction to MLflow!")