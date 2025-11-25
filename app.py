from flask import Flask, request, jsonify, render_template
from src.chatbot import Chatbot

app = Flask(__name__)
bot = Chatbot()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    text = request.json.get("text", "")
    reply = bot.handle(text)
    return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
