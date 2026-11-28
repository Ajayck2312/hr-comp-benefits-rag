# HR Compensation & Benefits RAG Chatbot

A Streamlit-based Retrieval-Augmented Generation (RAG) chatbot for **HR — Compensation & Benefits**, grounded strictly in a hardcoded 3-page **ApexNova Technologies 2026 Compensation & Benefits Handbook**.

## Tech Stack
- **UI**: Streamlit
- **Embeddings**: OpenAI `text-embedding-3-small`
- **Vector Store**: FAISS (`faiss-cpu`)
- **LLM**: DeepSeek `deepseek-chat`
- **Orchestration**: LangChain

## Run Locally
From the `mission5` folder (using the existing `.venv`):
```powershell
.venv\Scripts\python.exe -m streamlit run comp_benefits_rag\app.py
```
It automatically reads `OPENAI_API_KEY` and `DEEPSEEK_API_KEY` from `mission5\.env` (or `comp_benefits_rag\.streamlit\secrets.toml`).

## Deploy to Streamlit Community Cloud
1. Push the `comp_benefits_rag` folder as a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **Create app**.
3. Select your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Open **Advanced settings → Secrets** and add:
   ```toml
   OPENAI_API_KEY = "sk-..."
   DEEPSEEK_API_KEY = "sk-..."
   ```
5. Click **Deploy**.
