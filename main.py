from src.model import load_data, train_model, evaluate_model, predict_email

# Load data
df = load_data()

# Train model
model, vectorizer, X_test, Y_test = train_model(df)

# Evaluate
accuracy = evaluate_model(model, X_test, Y_test)
print(f"Model Accuracy: {accuracy:.2f}")

# Test email
email = "Hey, are we meeting tomorrow?"
result = predict_email(model, vectorizer, email)

print(f"Email: {email}")
print(f"Prediction: {result}")