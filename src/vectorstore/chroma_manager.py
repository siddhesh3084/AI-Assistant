import os
import tempfile

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# -------------------------------
# Hugging Face Cache Directory
# -------------------------------

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

CACHE_DIR = os.path.join(BASE_DIR, "hf_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


class ChromaVectorStore:

    def __init__(self):

        # Create a unique temporary database for every upload
        self.persist_directory = tempfile.mkdtemp()

        self.embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            cache_folder=CACHE_DIR,
            model_kwargs={"device": "cpu"}
        )

        self.vector_store = None

    def get_vector_store(self):
        return self.vector_store

    def create_store(self, documents):

        self.vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embedding_model,
            persist_directory=self.persist_directory
        )

        return self.vector_store