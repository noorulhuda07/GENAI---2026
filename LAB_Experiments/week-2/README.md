# Week 2: Provider-Agnostic LLM Client

This lab demonstrates one Python client interface that can send a prompt to
either Gemini Cloud API or a locally running Ollama model. Select the provider
when the program starts; both providers implement the same `generate(prompt)`
method.

## Project files

- `llm_client.py` defines the common provider interface and both integrations.
- `main.py` asks which provider to use, reads a prompt, and displays the result.
- `test_client.py` tests the shared client with fake providers without making
  network requests.
- `.env` stores local Gemini configuration and is excluded by `.gitignore`.
- `requirements.txt` lists Python packages used by this lab.

## Architecture

`LLMProvider` is an abstract base class. `GeminiProvider` and `OllamaProvider`
implement its `generate(prompt)` method. `LLMClient` accepts an `LLMProvider`
and delegates each prompt to it.

Because the application uses the same `LLMClient.generate()` call for either
provider, the calling code does not need to change when you switch providers.
The two integrations still handle their own provider-specific API and
connection errors.

## Installation

Open PowerShell and run these commands from the Week 2 folder:

```powershell
Set-Location 'C:\Users\Noor Ul Huda\Downloads\Y25-GenAI\LAB_Experiments\week-2'
..\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The activation command uses the shared virtual environment in the parent
`LAB_Experiments` folder; it does not create another environment. Installing
the requirements makes the provider SDKs, HTTP client, and test runner
available to this lab.

## Environment configuration

Open this project's `.env` file in VS Code and set:

```dotenv
GEMINI_API_KEY=your_Gemini_API_key
GEMINI_MODEL=gemini-3.8-flash
```

Replace the placeholder with your own Gemini API key. Keep the key private:
never paste it into source code, commit it, or print it. The `.env` file is
listed in `.gitignore`. Ollama runs locally and does not need a cloud API key.

## Ollama setup

Install Ollama for Windows from [ollama.com/download](https://ollama.com/download)
if needed. In PowerShell, check its version and download the local model once:

```powershell
ollama --version
ollama pull llama3.2
ollama list
```

Keep the Ollama application/service running while using the local provider.
The client sends a non-streaming request to
`http://localhost:11434/api/generate` using the `llama3.2` model.

## Run the application and switch providers

From the Week 2 folder, activate the shared environment if it is not already
active, then start the application:

```powershell
..\.venv\Scripts\Activate.ps1
python main.py
```

At the provider prompt, enter `ollama` or `gemini`, then type your prompt.
Run `python main.py` again to choose a different provider. The common
`LLMClient` interface stays the same for both choices.

For a step-by-step classroom walkthrough, see [DEMO_GUIDE.md](./DEMO_GUIDE.md).

## Tests

Run the offline unit tests from the Week 2 folder:

```powershell
python -m pytest -v
```

The fake-provider tests verify that `LLMClient` forwards prompts, returns
provider responses, and can be used with a switched provider without an API
key or internet access.

## Verification status and known limitation

- Ollama: a real `llama3.2` response was generated through the application.
- Offline tests: both tests passed.
- Gemini: configured with `gemini-3.8-flash`, but a live request returned HTTP
  503 (`UNAVAILABLE`) because the model service reported high demand. No
  repeated request was made. Gemini generation remains unverified; try again
  later when the service is available.

A successful Ollama request and passing offline tests do not establish that
the Gemini service is currently available.
