from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)

#real dataset
print("Loading real spam dataset...")
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep='\t', header=None, names=['label', 'text'])

print(f"Loaded {len(df)} real messages!")

# model training
vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
X = vectorizer.fit_transform(df['text'])
y = df['label']

model = MultinomialNB()
model.fit(X, y)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/check_spam', methods=['POST'])
def check_spam():
    data = request.get_json()
    message = data['message']

    # Transform and predict
    message_vec = vectorizer.transform([message])
    prediction = model.predict(message_vec)[0]
    probability = model.predict_proba(message_vec)[0]

    # Get correct probabilities
    if model.classes_[0] == 'ham':
        ham_prob = probability[0] * 100
        spam_prob = probability[1] * 100
    else:
        spam_prob = probability[0] * 100
        ham_prob = probability[1] * 100

    confidence = max(probability) * 100

    return jsonify({
        'prediction': prediction,
        'spam_probability': round(spam_prob, 1),
        'ham_probability': round(ham_prob, 1),
        'confidence': round(confidence, 1),
        'message': message
    })


if __name__ == '__main__':
    app.run(debug=True)
