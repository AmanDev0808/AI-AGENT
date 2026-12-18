import os
import numpy
import json 
from openai import OpenAI 
from dotenv import load_dotenv

load_dotenv() 

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)


EMBED_MODEL = os.getenv("EMBEDDING_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE")


# Get embedding for a given text
def get_embedding(text):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=[str(text)]
    )

    return response.data[0].embedding


# Get the cosine similarity between two vectors
def cosine_similarity(A, B):
    dot_prod = numpy.dot(A, B)
    norm_a = numpy.linalg.norm(A)
    norm_b = numpy.linalg.norm(B)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_prod / (norm_a * norm_b)


# Load the document
def load_document(folder=KB_FOLDER):
    if not folder or not os.path.isdir(folder):
        raise FileNotFoundError(f"Knowledge base folder not found: {folder}")

    documents = []

    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(folder, filename)

        with open(path, "r", encoding="utf-8") as f:
            documents.append(
                {
                    "source": filename,
                    "text": f.read()
                }
            )

    return documents


# Add embedding in the chunks
def add_embeddings(chunks):
    for chunk in chunks:
        vector = get_embedding(chunk["text"])
        chunk["vector"] = vector

    return chunks


# Search method to search the top_K chunks based on a user_query
def search(chunks, user_query, top_k=3):

    query_vector = get_embedding(user_query)

    results = []

    for chunk in chunks:
        score = cosine_similarity(
            query_vector,
            chunk["vector"]
        )

        results.append(
            {
                "score": float(score),
                "source": chunk["source"],
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "size": len(chunk["text"])
            }
        )

    results.sort(key=lambda x: x["score"], reverse=True)

    return results[:top_k]


# Takes one file and creates multiple chunks from it
# One Section = One chunk
def chunk_document(document):
    chunks = []

    for part in document["text"].split("\n\n"):
        part = part.strip()

        if part:
            chunks.append(
                {
                    "source": document["source"],
                    "chunk_id": len(chunks),
                    "text": part,
                }
            )

    return chunks


def create_chunks():
    documents = load_document()
    chunks = []

    for document in documents:
        chunks.extend(chunk_document(document))

    return chunks


# Testing methods
def test(user_query, chunks, top_k=3):
    print(f"\nUser Query: {user_query}\n")

    results = search(chunks, user_query, top_k)

    for r in results:
        print(
            f"{r['score']:.2f} - {r['source']} - "
            f"{len(r['text'])} characters"
        )

        print(f"  {r['text']}\n")


# Save vector store
def save_vector_store(chunks):
    folder = os.path.dirname(VECTOR_STORE_FILE)

    if folder:
        os.makedirs(folder, exist_ok=True)

    with open(VECTOR_STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)


# Load vector store
def load_vector_store():
    with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


# Let's start testing
if not VECTOR_STORE_FILE:
    raise ValueError("VECTOR_STORE_FILE is missing from .env")

chunks = []

if os.path.exists(VECTOR_STORE_FILE):
    try:
        chunks = load_vector_store()
        print(
            f"Loaded {len(chunks)} chunks from "
            f"the vector store file {VECTOR_STORE_FILE}"
        )

    except (json.JSONDecodeError, OSError):
        print("Vector store is invalid. Creating a new vector store.")

        chunks = create_chunks()
        chunks = add_embeddings(chunks)
        save_vector_store(chunks)

else:
    chunks = create_chunks()
    chunks = add_embeddings(chunks)
    save_vector_store(chunks)

    print(
        f"Created and embedded {len(chunks)} chunks "
        f"and saved to {VECTOR_STORE_FILE}"
    )


print(f"\nWe have {len(chunks)} chunks from our KB")

user_query = "What are the benefit of maternity leave?"

test(user_query, chunks, 3)
