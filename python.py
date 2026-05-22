from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# Dataset
emails = [
    "Win a free iPhone now",
    "Your bank account is blocked click here",
    "Congratulations you won lottery",
    "Meeting scheduled tomorrow",
    "Project report attached",
    "Your Amazon order shipped",
    "Verify your password immediately",
    "Claim your free gift card"
]

labels = [
    "Phishing",
    "Phishing",
    "Phishing",
    "Safe",
    "Safe",
    "Safe",
    "Phishing",
    "Phishing"
]

# Convert text into numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.3, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Test custom email
test_email = ["Click here to claim free money"]

test_data = vectorizer.transform(test_email)

prediction = model.predict(test_data)

print("\nTest Email Prediction:", prediction[0])
