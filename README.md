# ✂️ Tiny AI Text Summarizer

> A simple, interactive **Streamlit app** that turns long articles into **3-sentence summaries** using Hugging Face transformers.

![App Demo](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit)  
![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)  
![Transformers](https://img.shields.io/badge/Transformers-HuggingFace-yellow?logo=huggingface)

---

## 🚀 Features
- 📝 **Multiple Input Modes**: Paste text, enter a URL, or upload a PDF/TXT file.  
- ⚡ **Compact Summarization Models**: Fast & lightweight (`sshleifer/distilbart-cnn-12-6`).  
- 📑 **Chunking for Long Docs**: Handles big text intelligently.  
- 💾 **Download Option**: Save your summary as a `.txt` file.  
- 🎉 **Interactive UI**: Built with Streamlit, easy to use.  

---

## 🖼️ Demo
📸 *Screenshot of the app in action*  
(Add a screenshot or GIF here after you run the app)

---

## ⚙️ Installation & Usage

Clone this repo and run locally:

```bash
# Clone repo
git clone https://github.com/<your-username>/tiny-summarizer.git
cd tiny-summarizer

# Create virtual environment
python -m venv venv
# Activate
.\venv\Scripts\activate   # Windows
source venv/bin/activate  # Mac/Linux

# Install requirements
pip install -r requirements.txt

# Run app
streamlit run app.py
