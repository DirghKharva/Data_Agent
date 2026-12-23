import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "gpt-5-nano"


def pick_llm(level: str = "low"):
    """
    Returns a low-cost OpenAI LLM instance to minimize token usage.

    Uses ``OPENAI_MODEL`` from the environment if set (defaults to
    ``gpt-5-nano``). For GPT-5 models, ``OPENAI_REASONING_EFFORT`` defaults
    to ``minimal`` so reasoning tokens stay minimal. All ``level`` values
    resolve to this configured OpenAI model.
    """
    model_name = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
    reasoning_effort = os.getenv("OPENAI_REASONING_EFFORT", "minimal")

    kwargs = {"model_name": model_name}
    if model_name.startswith("gpt-5"):
        kwargs["reasoning_effort"] = reasoning_effort
    else:
        kwargs["temperature"] = 0

    return ChatOpenAI(**kwargs)


if __name__ == "__main__":
    llm_obj = pick_llm("low")
    print(llm_obj.invoke("What is the capital of France?"))
