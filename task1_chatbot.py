"""
TASK 1: CHATBOT WITH RULE-BASED RESPONSES
CodSoft AI Internship Project
Author: Akshay Raj
"""

import re
import random
from datetime import datetime


# ─────────────────────────────────────────────
#  Pattern-Response Rules
# ─────────────────────────────────────────────

RULES = [
    # Greetings
    (r'\b(hi|hello|hey|howdy|greetings)\b',
     ["Hello! How can I help you today? 😊",
      "Hey there! What's on your mind?",
      "Hi! Great to see you. How can I assist?"]),

    # How are you
    (r'\b(how are you|how\'s it going|how do you do|what\'s up)\b',
     ["I'm doing great, thanks for asking! How about you?",
      "All good on my end! What can I do for you?",
      "Feeling fantastic! What brings you here today?"]),

    # Name
    (r'\b(what is your name|who are you|what are you called)\b',
     ["I'm RuBot — your friendly rule-based chatbot! 🤖",
      "Call me RuBot! I'm here to chat and help.",
      "I go by RuBot. Nice to meet you!"]),

    # Time / Date
    (r'\b(what time is it|current time|what\'s the time)\b',
     [f"The current time is {datetime.now().strftime('%I:%M %p')}. ⏰"]),

    (r'\b(what is today\'s date|what date is it|today\'s date)\b',
     [f"Today is {datetime.now().strftime('%A, %B %d, %Y')}. 📅"]),

    # Help
    (r'\b(help|help me|what can you do|your features)\b',
     ["I can chat about general topics, answer basic questions, tell jokes, and keep you company! Try asking me: \n"
      " • What's the time?\n • Tell me a joke\n • What's your name?\n • Bye"]),

    # Jokes
    (r'\b(tell me a joke|joke|make me laugh|funny)\b',
     ["Why don't scientists trust atoms? Because they make up everything! 😄",
      "I told my computer I needed a break. Now it won't stop sending me Kit-Kat ads. 😂",
      "Why did the programmer quit? Because he didn't get arrays! 🤣",
      "What do you call a fish without eyes? A fsh! 🐟"]),

    # Feelings — user is happy
    (r'\b(i am happy|i\'m happy|i feel great|i\'m good|feeling good)\b',
     ["That's wonderful to hear! 🎉 Keep that energy going!",
      "Awesome! Happiness is contagious. 😊",
      "Love to hear that! What made your day?"]),

    # Feelings — user is sad
    (r'\b(i am sad|i\'m sad|i feel bad|feeling down|depressed|not okay)\b',
     ["I'm sorry to hear that. 💙 Want to talk about it?",
      "Hey, it's okay to feel that way. I'm here for you.",
      "Sending you virtual hugs! 🤗 Things will get better."]),

    # Thanks
    (r'\b(thank you|thanks|thank u|ty|thx)\b',
     ["You're welcome! 😊 Anything else I can help with?",
      "Anytime! That's what I'm here for. 🤖",
      "Happy to help! Let me know if you need anything else."]),

    # Weather (mock)
    (r'\b(weather|temperature|forecast|rain|sunny)\b',
     ["I don't have live weather data, but you can check weather.com or Google for your local forecast! ☀️🌧️"]),

    # AI / Tech questions
    (r'\b(what is ai|what is artificial intelligence|explain ai)\b',
     ["Artificial Intelligence (AI) is the simulation of human intelligence in machines. "
      "It includes learning, reasoning, and problem-solving. Think of it as teaching computers to think! 🧠"]),

    (r'\b(what is machine learning|explain machine learning|what is ml)\b',
     ["Machine Learning (ML) is a subset of AI where computers learn from data without being explicitly programmed. "
      "Instead of rules, they find patterns on their own! 📊"]),

    # Goodbye
    (r'\b(bye|goodbye|see you|see ya|exit|quit|take care)\b',
     ["Goodbye! Have a wonderful day! 👋",
      "See you later! Take care! 😊",
      "Bye! It was great chatting with you! 🤖"]),

    # Profanity / rude
    (r'\b(stupid|dumb|idiot|useless)\b',
     ["That's a bit harsh, but I understand your frustration. How can I do better? 😅",
      "I'm still learning! Let me know how I can improve."]),

    # Creator
    (r'\b(who made you|who created you|who built you|your creator)\b',
     ["I was created by Akshay Raj as part of the CodSoft AI Internship project! 🎓"]),
]

# Fallback responses when no rule matches
FALLBACK = [
    "Hmm, I'm not sure I understand. Could you rephrase that? 🤔",
    "Interesting! Tell me more about that.",
    "I don't have an answer for that yet, but I'm learning every day! 🤖",
    "That's a bit beyond my rules. Try asking something else!",
    "I didn't quite catch that. Could you ask differently?"
]


# ─────────────────────────────────────────────
#  Core Engine
# ─────────────────────────────────────────────

def get_response(user_input: str) -> str:
    """Match user input against rules and return a response."""
    text = user_input.lower().strip()

    for pattern, responses in RULES:
        if re.search(pattern, text):
            return random.choice(responses)

    return random.choice(FALLBACK)


def chat():
    """Main chat loop."""
    print("=" * 55)
    print("        🤖  RuBot — Rule-Based Chatbot  🤖")
    print("=" * 55)
    print("  Type 'bye' or 'quit' to exit the chat.")
    print("-" * 55)

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            response = get_response(user_input)
            print(f"RuBot: {response}\n")

            # Exit condition
            if re.search(r'\b(bye|goodbye|exit|quit)\b', user_input.lower()):
                break

        except KeyboardInterrupt:
            print("\nRuBot: Goodbye! See you next time! 👋")
            break


# ─────────────────────────────────────────────
#  Run
# ─────────────────────────────────────────────

if __name__ == "__main__":
    chat()
