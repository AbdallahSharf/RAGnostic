---
title: RAG Nostic - Cardiovascular Clinical AI Assistant
emoji: 🫀
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
short_description: Evidence-based clinical AI assistant for cardiovascular guidelines.
---

# 🫀 RAGnostic - Evidence-Based Clinical RAG Assistant

RAGnostic is an evidence-based clinical AI assistant designed specifically for physicians and healthcare providers working with cardiovascular guidelines.

## 🚀 Key Features
- **Strict Grounding**: Uses vector retrieval (ChromaDB + `BAAI/bge-small-en-v1.5`) over official cardiovascular guidelines.
- **Evidence Verification**: Returns direct verbatim quotes and source page citations for clinical trust.
- **Gemini Powered**: Employs Google Gemini models for structured JSON output and strict boundary enforcement.
- **Responsive UI**: Custom dark/light clinical UI interface.

## 🔐 Environment Variables
Make sure to set the following secret in your Hugging Face Space settings:
- `GOOGLE_API_KEY`: Your Gemini API key from [Google AI Studio](https://aistudio.google.com/).
