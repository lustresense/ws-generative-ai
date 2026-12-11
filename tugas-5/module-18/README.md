# Module 18 - Building AI Apps with Streamlit

Source count: 9 main apps (+ 5 multipage pages in `pages/`)

- `18_2_minimal_chat.py` | ui/api | Streaming chat app with Anthropic & OpenAI SDK controls and session history.
- `18_3_rag_chat_upload.py` | ui/api | RAG chat app with TXT/MD file upload, Gemini embeddings, ChromaDB storage, and citations.
- `18_4_multipage_app.py` | ui | Multipage Streamlit entry point with sibling `src/pages/` routing.
- `18_5_performance_patterns.py` | ui | `@st.cache_resource` & `@st.cache_data` caching patterns and progress UI.
- `18_6_deploy_config.py` | ui | Local Streamlit deployment config inspection and secret-masking demo.
- `18_7_exercise_01_two_model_comparison.py` | ui/api | Exercise 1: Concurrent OpenAI vs Anthropic side-by-side response comparison.
- `18_7_exercise_02_conversation_download.py` | ui | Exercise 2: Exporting chat session history to JSON, Markdown, and CSV via `st.download_button`.
- `18_7_exercise_03_image_qa.py` | ui/api | Exercise 3: Image upload (PNG/JPG) Q&A using base64 Anthropic Vision streaming.
- `18_7_exercise_04_analytics.py` | ui/api | Exercise 4: RAG chat with live sidebar `st.metric` tracking and Plotly breakdown.

Each app has a UI screenshot (`<stem>.png`) and terminal launch screenshot (`<stem>_terminal.png`) in `output/`.
