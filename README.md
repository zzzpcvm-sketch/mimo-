# MiMo PDF Assistant — single-model RAG

This project uses **only `mimo-v2.6` as its AI model** through local Ollama.
It does not download or call a separate embedding model.

## Simple architecture

PDF upload -> PyPDF text extraction -> overlapping text chunks -> TF-IDF retrieval -> relevant passages -> `mimo-v2.6` -> answer with PDF filename/page references.

TF-IDF is a traditional local text-retrieval method, not an AI model. This is still a RAG pipeline: it retrieves relevant document passages and supplies them as context to the generator. Compared with embedding-based retrieval, keyword/TF-IDF retrieval may be less effective for paraphrases and semantic matches.

## 1. Install Ollama

Install Ollama for Windows: https://ollama.com/download/windows

In PowerShell:

```powershell
ollama pull mimo-v2.6
ollama list
```

Test the model:

```powershell
ollama run mimo-v2.6
```

Type a test question, then exit with `/bye`.

Ollama normally runs in the background. If it is already running, do not start a second `ollama serve` process. If needed:

```powershell
ollama serve
```

The Ollama library identifies `mimo-v2.6` as MiMo-V2.6-Distill-Qwen-9B. See https://ollama.com/library/mimo-v2.6

## 2. Set up Python

Extract the ZIP and open the folder in VS Code. In the terminal:

```powershell
py -3 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Start the application

```powershell
python -m streamlit run app.py
```

Open the local address shown in the terminal, usually:

http://localhost:8501

## 4. Use it

1. Upload one or more text-based PDFs in the sidebar.
2. Click **Index PDFs**.
3. Ask questions in the chat box.
4. Expand **Retrieved PDF passages** to inspect the passages and page numbers used.

## Notes

- Only `mimo-v2.6` is used for AI response generation. TF-IDF retrieval is local Python code and does not use another model.
- Scanned/image-only PDFs need OCR; OCR is not included in this starter project.
- This starter app keeps the indexed document collection in Streamlit session memory. Re-index PDFs after restarting the app.
- Verify important answers against the original PDF pages. RAG can retrieve incomplete or irrelevant passages.
- Do not expose this local app to an untrusted network; authentication is not included.
