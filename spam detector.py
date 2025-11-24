import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

print("PROFESSIONAL SPAM DETECTION SYSTEM")
print("=" * 50)

#DATASET
print("Creating comprehensive spam dataset...")

spam_messages = [
    "Congratulations! You've won a $1000 Walmart gift card. Click to claim.",
    "URGENT: Your bank account needs verification. Click link to secure.",
    "FREE iPhone 15 Pro for our lucky winner! Claim your prize now.",
    "You've been selected for a $500 Amazon voucher. Reply YES to claim.",
    "Your package delivery failed. Click to reschedule immediately.",
    "Bank alert: Unusual activity detected. Verify your account now.",
    "You won a luxury vacation! Claim your free trip to Bali.",
    "Credit card offer: 0% APR for 12 months. Apply now!",
    "Your Netflix subscription expired. Update payment information.",
    "Cash reward waiting! You've been chosen for $750 cash prize.",
    "Social Security alert: Your account needs verification.",
    "Limited time offer: 80% off all products. Shop now!",
    "Your PayPal account has been limited. Verify immediately.",
    "You have unclaimed Bitcoin worth $2000. Click to claim.",
    "Tax refund available! Claim your $865 government refund.",
    "Car insurance discount: Save up to 50%. Get quote now.",
    "Your Microsoft account needs attention. Verify now.",
    "Free Samsung Galaxy S24! You're our millionth visitor.",
    "Investment opportunity: Double your money in 30 days.",
    "Your Apple ID has been locked. Unlock immediately."
]

ham_messages = [
    "Hey, are we still meeting for lunch tomorrow?",
    "Can you send me the report by end of day today?",
    "The project meeting is scheduled for 3 PM in conference room B.",
    "Thanks for your help with the presentation yesterday.",
    "Let's catch up over coffee this weekend.",
    "Did you finish the assignment for the machine learning course?",
    "What time is the team building event next week?",
    "Can you review the document I sent you yesterday?",
    "Looking forward to seeing you at the family dinner.",
    "The software update is ready for installation.",
    "Don't forget to submit your timesheet by Friday.",
    "The weather looks great for our outdoor plans.",
    "I'll be working from home tomorrow.",
    "Let me know if you need help with the project.",
    "The new restaurant downtown is really good.",
    "Can we reschedule our meeting to next Monday?",
    "Thanks for the birthday wishes everyone!",
    "I attached the files you requested.",
    "The flight arrives at 5 PM tomorrow.",
    "Let's discuss this in person tomorrow."
]

#DataFrame
data = {
    'text': spam_messages + ham_messages,
    'label': ['spam'] * len(spam_messages) + ['ham'] * len(ham_messages)
}

df = pd.DataFrame(data)
print(f"   Dataset created successfully!")
print(f"   Total messages: {len(df)}")
print(f"   Spam messages: {len(spam_messages)}")
print(f"   Ham messages: {len(ham_messages)}")
print(f"   Dataset balanced for realistic training\n")

# 2. PREPROCESSING
print("Advanced text preprocessing...")
X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print(f"   Features extracted: {X_train_tfidf.shape[1]} words")
print(f"   Training samples: {X_train_tfidf.shape[0]}")
print(f"   Testing samples: {X_test_tfidf.shape[0]}\n")

# 3. MODEL TRAINING
print("Training Advanced Naive Bayes Model...")
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)
print("Model trained successfully!\n")

# 4. MODEL EVALUATION
print("COMPREHENSIVE MODEL PERFORMANCE:")
print("=" * 45)

y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)

print(f"Overall Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"\nDetailed Performance Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 5. VISUALIZATIONS
plt.figure(figsize=(15, 4))

# Confusion Matrix
plt.subplot(1, 3, 1)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')

plt.subplot(1, 3, 2)
feature_names = vectorizer.get_feature_names_out()
spam_probs = model.feature_log_prob_[1]  # Spam class

top_indices = spam_probs.argsort()[-8:][::-1]
top_words = [feature_names[i] for i in top_indices]
top_scores = [spam_probs[i] for i in top_indices]

plt.barh(range(len(top_words)), top_scores)
plt.yticks(range(len(top_words)), top_words)
plt.title('Top Spam Indicator Words')
plt.xlabel('Importance Score')
plt.gca().invert_yaxis()

# Accuracy Visualization
plt.subplot(1, 3, 3)
categories = ['Spam Detection', 'Ham Detection']
spam_accuracy = cm[1, 1] / cm[1, :].sum() if cm[1, :].sum() > 0 else 0
ham_accuracy = cm[0, 0] / cm[0, :].sum() if cm[0, :].sum() > 0 else 0
accuracies = [spam_accuracy, ham_accuracy]

colors = ['#ff9999', '#66b3ff']
plt.bar(categories, accuracies, color=colors, alpha=0.7)
plt.ylim(0, 1)
plt.title('Detection Accuracy by Type')
plt.ylabel('Accuracy')

for i, v in enumerate(accuracies):
    plt.text(i, v + 0.02, f'{v:.2f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# 6. REAL-TIME DETECTION DEMO
print("\nREAL-TIME SPAM DETECTION DEMO:")
print("=" * 40)

test_messages = [
    "Congratulations! You won a $1000 gift card. Click here to claim now!",
    "Hey, let's meet for lunch tomorrow at 1 PM.",
    "URGENT: Your bank account needs immediate verification.",
    "The project meeting is scheduled for 3 PM tomorrow.",
    "FREE iPhone! You've been selected as lucky winner.",
    "Can you send me the report by end of day? Thanks!",
    "Warning: Your subscription will be terminated immediately.",
    "Looking forward to team building event next week."
]

print("\nTesting the model with various messages:\n")

for i, message in enumerate(test_messages, 1):
    message_vec = vectorizer.transform([message])
    prediction = model.predict(message_vec)[0]
    probability = model.predict_proba(message_vec)[0]
    confidence = max(probability)

    if prediction == 'spam':
        result = "SPAM"
        color = "red"
    else:
        result = "HAM"
        color = "green"

    print(f"Message {i}: {result}")
    print(f"   Confidence: {confidence:.2%}")
    print(f"   Text: '{message}'")
    print()

# 7. PROJECT SUMMARY
print("PROJECT SUMMARY")
print("=" * 40)
print("Professional-grade spam detection system")
print("40 real-world training examples")
print("Advanced TF-IDF feature extraction")
print("Comprehensive model evaluation")
print("Multiple professional visualizations")
print("Real-time detection capability")
print(f"Final Accuracy: {accuracy:.2%}")

# 8. LIVE INTERACTIVE DEMO
print("\n" + "=" * 60)
print("LIVE DEMONSTRATION - Test with ANY email!")
print("=" * 60)
print("Now you can type ANY message and see live spam detection!")
print("Type 'quit' to exit\n")

while True:
    user_message = input("Enter your email message: ")

    if user_message.lower() == 'quit':
        print("Demo ended. Thank you!")
        break

    if user_message.strip():
        message_vec = vectorizer.transform([user_message])
        prediction = model.predict(message_vec)[0]
        probability = model.predict_proba(message_vec)[0]
        confidence = max(probability)

        if prediction == 'spam':
            result = "SPAM"
            emoji = "🔴"
        else:
            result = "HAM"
            emoji = "🟢"

        print(f"\n{emoji} RESULT: {result}")
        print(f"Confidence: {(confidence * 100):.0f}%")
        print(f"Analysis: '{user_message}'")
        print("-" * 50 + "\n")