from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ==========================================
# 1. Get Documents and Categories
# ==========================================

docs = []
labels = []

n = int(input("Enter number of documents: "))

for i in range(n):
    docs.append(input("Enter document: "))
    labels.append(input("Enter category: "))


# ==========================================
# 2. Rule-Based Classification
# ==========================================

rule_pred = []

for doc in docs:

    doc = doc.lower()

    if "contract" in doc:
        rule_pred.append("contract")

    elif "judgment" in doc:
        rule_pred.append("judgment")

    else:
        rule_pred.append("agreement")


# Calculate Rule-Based Accuracy

rule_acc = accuracy_score(labels, rule_pred)


# ==========================================
# 3. Convert Text into Features
# ==========================================

vectorizer = CountVectorizer()

X = vectorizer.fit_transform(docs)


# ==========================================
# 4. Maximum Entropy Classifier
# ==========================================

model = LogisticRegression(max_iter=1000)

model.fit(X, labels)


# ==========================================
# 5. Make Predictions
# ==========================================

ml_pred = model.predict(X)


# ==========================================
# 6. Calculate ML Accuracy
# ==========================================

ml_acc = accuracy_score(labels, ml_pred)


# ==========================================
# 7. Display Results
# ==========================================

print("\n" + "=" * 50)
print("DOCUMENT CLASSIFICATION")
print("=" * 50)

print("\nRule-Based Predictions:")
for i, prediction in enumerate(rule_pred):
    print(f"Document {i + 1}: {prediction}")

print("\nML Predictions:")
for i, prediction in enumerate(ml_pred):
    print(f"Document {i + 1}: {prediction}")

print("\nRule-Based Accuracy:", round(rule_acc, 3))

print("Maximum Entropy Accuracy:", round(ml_acc, 3))