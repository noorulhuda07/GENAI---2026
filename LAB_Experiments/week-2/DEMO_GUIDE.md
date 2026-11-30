# Week 2 Practical Demonstration

This guide walks through selecting Ollama or Gemini in the same interactive
application. The `.env` file and Python source contain no value that you need
to paste into a command.

## 1. Open PowerShell in Week 2

```powershell
Set-Location 'C:\Users\Noor Ul Huda\Downloads\Y25-GenAI\LAB_Experiments\week-2'
Get-Location
```

`Set-Location` changes the current folder. `Get-Location` confirms that
PowerShell is now in the Week 2 project.

## 2. Activate the shared virtual environment

```powershell
..\.venv\Scripts\Activate.ps1
```

The `..` means “the parent folder,” so this activates the existing
`LAB_Experiments\.venv`. It does not create another environment. You can check
the selected Python executable with:

```powershell
Get-Command python
```

Its path should point into `LAB_Experiments\.venv\Scripts`.

## 3. Run the application with Ollama

Make sure Ollama is running and `llama3.2` is installed. Then start the app:

```powershell
python main.py
```

At `Choose a provider (gemini/ollama):`, enter:

```text
ollama
```

At the prompt, enter:

```text
Explain Artificial Intelligence in simple words.
```

The application sends the prompt through `LLMClient` to Ollama's local
`/api/generate` endpoint and displays the generated answer.

## 4. Run the application with Gemini

Start a new run:

```powershell
python main.py
```

At the provider prompt, enter:

```text
gemini
```

Then enter a prompt, for example:

```text
Explain Generative AI with two real-world examples.
```

The app loads `GEMINI_API_KEY` and `GEMINI_MODEL` from this project's `.env`.
The configured model is `gemini-3.8-flash`. Never paste the API key into a
PowerShell command, source file, screenshot, or chat message.

Gemini previously returned HTTP 503 (`UNAVAILABLE`) due to high demand. This
guide does not automatically retry requests. If a new manual run returns 503,
stop and try again later; that error does not prove the integration is broken,
but a successful live response is required to mark Gemini verified.

## 5. Understand provider switching

`GeminiProvider` and `OllamaProvider` both implement
`LLMProvider.generate(prompt)`. `main.py` selects one provider and passes it to
`LLMClient`; the call remains `client.generate(prompt)` for either provider.
The model service changes, but the common client interface does not.

The fake providers in `test_client.py` demonstrate forwarding and switching
without making a network request or needing an API key.

## 6. Run the offline tests

From the Week 2 folder with the shared environment active, run:

```powershell
python -m pytest -v
```

The tests should report two passing cases. They verify the common client
behavior; they do not contact Gemini or Ollama.
