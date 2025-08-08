from flask import Flask, render_template, request
import pickle

# Load model and vectorizer
model = pickle.load(open('fake_news_model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        input_text = request.form['news']
        transformed_text = vectorizer.transform([input_text])
        result = model.predict(transformed_text)[0]
        prediction = "True News" if result == 1 else "Fake News"  # ✅ Fix: correct label logic
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
