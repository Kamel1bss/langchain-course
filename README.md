# A first LangChain prompt

Give the program two sentences about someone and ask for a short summary and two interesting facts. This exercise on `project/hello-world` sends one prompt to a local Ollama model.

## Try a tiny biography

Use Python 3.14, uv and Ollama. From the repository root, install the locked dependencies and make sure the local model is available.

```bash
uv sync --locked
ollama pull llama3.1:8b
```

Start the Ollama desktop app before pulling. For a standalone server, run `ollama serve` in another terminal. Skip the pull if `ollama list` already shows the model.

In a local copy of [main.py](main.py), replace the text inside the triple-quoted `information` string with this example. The program reads that variable directly, so there’s no input prompt.

> Mira built a library kiosk in Cairo. She repairs bicycles on Fridays.

Run `uv run --locked python main.py`. Look for the greeting, a summary and two facts. In a local run, the model also inferred personality traits. Which claims can you actually trace back to the two sentences?

## What goes to the model

`PromptTemplate` substitutes the biography into `{information}`. The `|` operator connects that prompt to `ChatOllama` using `llama3.1:8b` at temperature zero. The script invokes the chain once and prints `response.content`. The Gemini constructor is commented out. The local path needs no cloud API key.
