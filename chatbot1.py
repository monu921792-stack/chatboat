from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

training_sentences = [
    "hello",
    "hi",
    "hey",
    "good morning",
    "how are you",
    "what is your name",
    "who are you",
    "bye",
    "good bye",
    "thanks",
    "thank you",
    "help",
    "i need help"
]

training_labels = [
    "greeting",
    "greeting",
    "greeting",
    "greeting",
    "greeting",
    "greeting",
    "name",
    "goodbye",
    "goodbye",
    "thanks",
    "thanks",
    "help",
    "help"
]

responses = {
    "greeting": "hello kaise ho app apki kaise madad karu",
    "name": "my name is goldy , mein sirf ek demo bot hu",
    "goodbye": "bye bye, jane ka time aagaya",
    "thanks": "apka din acha jaye",
    "help": "apke papa ka naukar nhi hu"
}

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(training_sentences)

model = MultinomialNB()
model.fit(X, training_labels)

print("🤖 chatbot chalu hogya h, baat krlo, exit type krna leave krne ke liye.\n")

while True:
    user_input = input("Btech_Select: ")

    if user_input.lower() == "exit":
        print("ChatBot: Goodbye!")
        break

    input_data = vectorizer.transform([user_input])
    prediction = model.predict(input_data)[0]

    print("Chatbot:", responses[prediction], "\n") 