
import os
import numpy
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL = os.getenv("EMBEDDING_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")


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
    return dot_prod / (norm_a * norm_b)


# Load the document
def load_document(folder=KB_FOLDER):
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


# Add embedding in the documents
def add_embeddings(documents):
    for document in documents:
        vector = get_embedding(document["text"])
        document["embedding"] = vector

    return documents


# Search method to search the top_K documents based on a user_query
def search(documents, user_query, top_k=3):

    query_vector = get_embedding(user_query)

    results = []

    for document in documents:
        score = cosine_similarity(
            query_vector,
            document["embedding"]
        )

        results.append(
            {
                "score": float(score),
                "source": document["source"],
                "text": document["text"],
                "size": len(document["text"])
            }
        )

    results.sort(key=lambda x: x["score"], reverse=True)

    return results[:top_k]


# Testing methods
def test(user_query, documents, top_k=3):
    print(f"\nUser Query: {user_query}\n")

    results = search(documents, user_query, top_k)

    for r in results:
        print(
            f"{r['score']:.2f} - {r['source']} - "
            f"{len(r['text'])} characters"
        )


# Let's start testing

documents = load_document()
print(documents[0])
# documents = add_embeddings(documents)

# print(f"We have embedded {len(documents)} documents")

# user_query = "How many days I will get for maternity leave ?"

# test(user_query, documents, 3)
