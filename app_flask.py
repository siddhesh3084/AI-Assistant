from dotenv import load_dotenv
load_dotenv()

import os

# -------------------------------
# Hugging Face Cache Configuration
# -------------------------------
# Hugging Face Cache Configuration

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HF_CACHE = os.path.join(BASE_DIR, "hf_cache")

os.makedirs(HF_CACHE, exist_ok=True)

os.environ["HF_HOME"] = HF_CACHE
os.environ["TRANSFORMERS_CACHE"] = HF_CACHE
os.environ["SENTENCE_TRANSFORMERS_HOME"] = HF_CACHE

import tempfile
import traceback

from flask import Flask, render_template, request
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.vectorstore.chroma_manager import ChromaVectorStore
from src.rag.rag_chain import RAGChain

app = Flask(__name__)

# Disable ChromaDB telemetry
os.environ["ANONYMIZED_TELEMETRY"] = "False"


@app.route("/", methods=["GET", "POST"])
def index():

    print("\n==============================")
    print("Inside index()")
    print("Request Method:", request.method)

    answer = None
    error = None

    if request.method == "POST":

        print("POST Request Received")

        if "file" not in request.files:
            print("No file uploaded")
            return render_template(
                "index.html",
                error="No file uploaded"
            )

        file = request.files["file"]

        print("Uploaded File:", file.filename)

        if file.filename == "":
            print("No file selected")
            return render_template(
                "index.html",
                error="No file selected"
            )

        try:

            print("Saving PDF...")

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                file.save(temp_file.name)
                temp_path = temp_file.name

            print("PDF Saved:", temp_path)

            print("Loading PDF...")

            loader = PyPDFLoader(temp_path)
            docs = loader.load()

            print("Pages Loaded:", len(docs))

            print("Splitting PDF...")

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            chunks = splitter.split_documents(docs)

            print("Chunks Created:", len(chunks))

            print("Creating Vector Store...")

            vectorstore_manager = ChromaVectorStore()
            vectorstore = vectorstore_manager.create_store(chunks)

            print("Vector Store Created Successfully")

            query = request.form.get(
                "query",
                "Summarize this document."
            )

            print("Query:", query)

            print("Creating RAG Chain...")

            rag_chain = RAGChain(vectorstore)

            print("RAG Chain Created")

            print("Generating Answer...")

            # answer = rag_chain.ask(query)
            result = rag_chain.ask(query)
            answer = rag_chain.ask(query)
            answer = str(answer)

            # If result is a dictionary
            if isinstance(result, dict):
                answer = result.get("answer", str(result))
            else:
                answer = str(result)

            print("Final Answer:", answer)

            print("\n==============================")
            print("ANSWER")
            print(answer)
            print("==============================\n")

        except Exception as e:

            print("\n========== ERROR ==========")
            traceback.print_exc()
            print("===========================\n")

            error = str(e)

        finally:

            if "temp_path" in locals():
                if os.path.exists(temp_path):
                    os.remove(temp_path)

    return render_template(
        "index.html",
        answer=answer,
        error=error
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=10000
    )