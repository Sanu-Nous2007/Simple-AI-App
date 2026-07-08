import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load dataset
data = pd.read_csv("dataset.csv")

# Features
X = data[["Age", "Salary"]]

# Target
y = data["Bought"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build the model
model = Sequential([
    Dense(8, activation="relu", input_shape=(2,)),
    Dense(4, activation="relu"),
    Dense(1, activation="sigmoid")
])

# Compile the model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Train the model
model.fit(X_train, y_train, epochs=100)

# Save the trained model
model.save("model.keras")

print("Model saved successfully!")