import streamlit as st
from transformers import pipeline
import requests
from bs4 import BeautifulSoup
from PyPDF2 import PdfReader
import io
import re
from functools import lru_cache

st.set_page_config(page_title="Tiny AI Text Summarizer", layout="centered")

# -------------------------
# Utilities
# -------------------------
def extract_text_from_url(url):
    """Simple heuristic extraction: prefers <article>, otherwise collects <p> text."""
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
    except Exception as e:
        return None, f"Error fetching URL: {e}"
    soup = BeautifulSoup(resp.text, "html.parser")
    article = soup.find("article")
    paragraphs = []
    if article:
        paragraphs = [p.get_text(strip=True) for p in article.find_all("p")]
    if not paragraphs:
        paragraphs = [p.get_text(strip=True) for p in soup.find_all("p")]
    text = "\n\n".join([p for p in paragraphs if p])
    if not text.strip():
        return None, "Couldn't extract meaningful text from that URL."
    return text, None

def extract_text_from_pdf(uploaded_file):
    try:
        reader = PdfReader(uploaded_file)
        pages = []
        for pg in reader.pages:
            pages.append(pg.extract_text() or "")
        return "\n\n".join(pages)
    except Exception as e:
        return None

def chunk_text(text, max_chars=1000):
    """Naive chunker (keeps whole paragraphs together)."""
    paras = [p for p in re.split(r'\n{1,}', text) if p.strip()]
    chunks = []
    current = ""
    for p in paras:
        if len(current) + len(p) + 1 <= max_chars:
            current = current + "\n\n" + p if current else p
        else:
            if current:
                chunks.append(current)
            current = p
    if current:
        chunks.append(current)
    return chunks

@lru_cache(maxsize=3)
def load_summarizer(model_name):
    """Load and cache a transformers summarization pipeline for model_name."""
    return pipeline("summarization", model=model_name, device=-1)

def summarize_text(text, summarizer, max_chunk_chars=1000):
    chunks = chunk_text(text, max_chunk_chars)
    partial_summaries = []
    for c in chunks:
        # the pipeline returns a list of dicts
        out = summarizer(c, max_length=130, min_length=25, do_sample=False)
        partial_summaries.append(out[0]['summary_text'])
    if len(partial_summaries) == 1:
        final = partial_summaries[0]
    else:
        # combine partial summaries and summarize again to get a coherent final summary
        combined = " ".join(partial_summaries)
        out = summarizer(combined, max_length=150, min_length=40, do_sample=False)
        final = out[0]['summary_text']
    # keep only first 3 sentences (heuristic)
    sentences = re.split(r'(?<=[.!?])\s+', final.strip())
    summary3 = " ".join(sentences[:3]).strip()
    return summary3

# -------------------------
# UI
# -------------------------
st.title("✂️ Tiny AI Text Summarizer")
st.markdown("Paste text, enter a URL, or upload a PDF/TXT. The app returns a **3-sentence** summary.")

with st.sidebar:
    st.header("Options & Tips")
    st.markdown("""
- Use **'Paste text'** for copy-pasted articles.
- For URLs, the extractor is heuristic (best for news/blog pages).
- If model download is slow, choose the default compact model.
""")
    st.write("---")
    st.caption("Model: small → faster, stable on free deployments")

# Model selector
model_choice = st.selectbox("Choose summarization model (default is fast & small):",
    ("sshleifer/distilbart-cnn-12-6", "facebook/bart-large-cnn"))

# Input mode
mode = st.radio("Input type", ["Paste text", "URL", "Upload PDF/TXT"])

input_text = ""
error = None
uploaded_file = None

if mode == "Paste text":
    input_text = st.text_area("Paste article or text here", height=300, placeholder="Paste a long article or blog post...")
elif mode == "URL":
    url = st.text_input("Article URL")
    if st.button("Fetch article text"):
        if not url:
            st.warning("Enter a URL first.")
        else:
            with st.spinner("Fetching and extracting text..."):
                extracted, err = extract_text_from_url(url)
                if err:
                    st.error(err)
                else:
                    input_text = st.text_area("Extracted text (you can edit it)", value=extracted, height=300)
elif mode == "Upload PDF/TXT":
    uploaded_file = st.file_uploader("Upload PDF or TXT file", type=["pdf", "txt"])
    if uploaded_file is not None:
        if uploaded_file.type == "application/pdf" or uploaded_file.name.lower().endswith(".pdf"):
            with st.spinner("Extracting text from PDF..."):
                t = extract_text_from_pdf(uploaded_file)
                if not t:
                    st.error("Couldn't read PDF text.")
                else:
                    input_text = st.text_area("Extracted text (you can edit it)", value=t, height=300)
        else:
            raw = uploaded_file.getvalue().decode("utf-8", errors="ignore")
            input_text = st.text_area("File contents (you can edit it)", value=raw, height=300)

# Example filler
if st.button("Load example article"):
    example = (
        "OpenAI recently released new tools for developers to integrate summarization "
        "capabilities into their apps. These tools leverage state-of-the-art transformers "
        "and make it simpler to summarize long pieces of text into short, actionable "
        "bullets or sentences. This example is small and meant to show a quick demo."
    )
    input_text = st.text_area("Paste article or text here", value=example, height=300)

# Summarize
if st.button("Summarize"):
    # pick text either from textarea (Paste) or previously extracted
    if mode == "Paste text":
        # read the latest text field
        input_text = st.session_state.get("textarea", input_text) or input_text
    if not input_text or not input_text.strip():
        st.warning("Please provide text to summarize.")
    else:
        with st.spinner("Loading model (cached) and summarizing — this may take a moment..."):
            try:
                summarizer = load_summarizer(model_choice)
            except Exception as e:
                st.error(f"Failed to load summarizer: {e}")
                st.stop()
            try:
                summary = summarize_text(input_text, summarizer, max_chunk_chars=800)
            except Exception as e:
                st.error(f"Summarization failed: {e}")
                st.stop()
        st.subheader("✅ 3-sentence summary")
        st.write(summary)
        st.download_button("Download summary (.txt)", summary, file_name="summary.txt")
        st.balloons()
