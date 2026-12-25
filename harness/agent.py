import os
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from harness.tools import registry

load_dotenv()  # Load environment variables from .env file

MODEL="gpt-4o-mini"

client = OpenAI()
EXTRA_BODY={}
SYSTEM_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent
    / "notes"
    / "system-prompt.txt"
)

SYSTEM_PROMPT = SYSTEM_PROMPT_PATH.read_text(
    encoding="utf-8"
)

def run():
    """Run the agent's conversation loop untill the user exits."""

    # The conversation history, this is the entire memory of the agent. 
    # Every turn We append to it and send it to the model for context.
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
            messages=conversation_history,
            extra_body=EXTRA_BODY,
            tools=registry.get_schemas()
        )

        # Extract the assistant's message from the response
        assistant_message = response.choices[0].message
        # If the model asked for a tool call, handle it before producing
        # the user-facing reply. Minimum-viable dispatch: one round only.
        if assistant_message.tool_calls:
            # Step 1: record the model's tool-call message in history so the
            # upcoming tool-result messages have something to reference.
            conversation_history.append(assistant_message)

            # Step 2: run each requested tool and append its result to history,
            # using the matching tool_call_id so the model can pair them up.
            for call in assistant_message.tool_calls:
                arguments = json.loads(call.function.arguments)
                result = registry.dispatch(call.function.name, arguments)
                conversation_history.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                })

            # Step 3: re-call the model now that the tool results are in
            # context. This second call produces the model's final text reply.
            response = client.chat.completions.create(
                model=MODEL,
                messages=conversation_history,
                tools=registry.get_schemas(),
            )
            assistant_message = response.choices[0].message
        assistant_text = assistant_message.content
        # Append the assistant's message to the conversation history
        conversation_history.append({"role": "assistant", "content": assistant_text})

        # Print the assistant's message
        print(f"\nAssistant: {assistant_text}\n")

if __name__ == "__main__":
    run()