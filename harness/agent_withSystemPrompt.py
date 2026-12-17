import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # Load environment variables from .env file

MODEL="gpt-4o-mini"

client = OpenAI()

def run():
    """Run the agent's conversation loop untill the user exits."""

    # The conversation history, this is the entire memory of the agent. 
    # Every turn We append to it and send it to the model for context.
    SYSTEM_PROMPT = ""

    with open("notes/system-prompt.txt", "r", encoding="utf-8") as f:
        SYSTEM_PROMPT = f.read().strip()

    conversation_history = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("Welcome to the agent! Type 'exit' to quit.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            print("Exiting the agent. Goodbye!")
            break

        # Append the user's message to the conversation history
        conversation_history.append({"role": "user", "content": user_input})

        # Get the model's response
        response = client.chat.completions.create(
            model=MODEL,
            messages=conversation_history
        )

        # Extract the assistant's message from the response
        assistant_message = response.choices[0].message.content

        # Append the assistant's message to the conversation history
        conversation_history.append({"role": "assistant", "content": assistant_message})

        # Print the assistant's message
        print(f"\nAssistant: {assistant_message}\n")

if __name__ == "__main__":
    run()