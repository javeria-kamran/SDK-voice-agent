import random
import asyncio
from collections.abc import AsyncIterator
from typing import Callable

from agents import Agent, Runner, function_tool
from agents.extensions.handoff_prompt import prompt_with_handoff_instructions
from agents.voice import VoiceWorkflowBase, VoiceWorkflowHelper


@function_tool
def get_weather(city: str) -> str:
    """Get the weather for a given city."""
    print(f"[debug] get_weather called with city: {city}")
    choices = ["sunny", "cloudy", "rainy", "snowy"]
    return f"The weather in {city} is {random.choice(choices)}."


spanish_agent = Agent(
    name="Spanish",
    handoff_description="A spanish speaking agent.",
    instructions=prompt_with_handoff_instructions(
        "You're speaking to a human, so be polite and concise. Speak in Spanish.",
    ),
    model="gpt-4o-mini",  # Use regular model for now
)

agent = Agent(
    name="Assistant",
    instructions=prompt_with_handoff_instructions(
        "You're speaking to a human, so be polite and concise. "
        "If the user speaks in Spanish, handoff to the spanish agent.",
    ),
    model="gpt-4o-mini",  # Use regular model for now
    handoffs=[spanish_agent],
    tools=[get_weather],
)


class MyWorkflow(VoiceWorkflowBase):
    def __init__(self, secret_word: str, on_start: Callable[[str], None]):
        """
        Args:
            secret_word: The secret word to guess.
            on_start: A callback that is called when the workflow starts. The transcription
                is passed in as an argument.
        """
        self._input_history = []
        self._current_agent = agent
        self._secret_word = secret_word.lower()
        self._on_start = on_start

    async def run(self, transcription: str) -> AsyncIterator[str]:
        print(f"[DEBUG] MyWorkflow.run called with transcription: '{transcription}'")
        self._on_start(transcription)

        # Add the transcription to the input history
        self._input_history.append(
            {
                "role": "user",
                "content": transcription,
            }
        )

        # If the user guessed the secret word, do alternate logic
        if self._secret_word in transcription.lower():
            print("[DEBUG] Secret word detected!")
            yield "You guessed the secret word!"
            self._input_history.append(
                {
                    "role": "assistant",
                    "content": "You guessed the secret word!",
                }
            )
            return

        # Otherwise, run the agent
        print("[DEBUG] Running agent with input:", self._input_history)
        result = Runner.run_streamed(self._current_agent, self._input_history)

        async for chunk in VoiceWorkflowHelper.stream_text_from(result):
            print(f"[DEBUG] Streaming chunk: '{chunk}'")
            yield chunk

        # Update the input history and current agent
        self._input_history = result.to_input_list()
        self._current_agent = result.last_agent
        print("[DEBUG] Updated input history:", self._input_history)


# Simple test function to verify the workflow works
def test_workflow():
    """Test the workflow without audio"""
    async def test_callback(transcription):
        print(f"Callback received: {transcription}")
    
    workflow = MyWorkflow(secret_word="hi", on_start=test_callback)
    
    async def test_run():
        print("Testing workflow with 'hello'")
        async for chunk in workflow.run("hello"):
            print(f"Received: {chunk}")
        
        print("\nTesting workflow with secret word 'hi'")
        async for chunk in workflow.run("hi there"):
            print(f"Received: {chunk}")
    
    asyncio.run(test_run())


if __name__ == "__main__":
    test_workflow()