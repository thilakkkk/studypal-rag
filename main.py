import os
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq

load_dotenv()
openai_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
# Initialize OpenAI client


print("Loading documents...")
with open("data/document.txt", "r") as f:
    document_text = f.read()
print(f"Document loaded. Total characters: {len(document_text)}")


def chunk_text(text, chunk_size=200, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    return chunks


chunks = chunk_text(document_text)
print(f"Created {len(chunks)} chunks")

print("Generating embeddings... loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embeddings chunks")
vectors = model.encode(chunks).tolist()
print(f"Created {len(vectors)} vectors")

print("Storing in CHromaDB...")
chroma_client = chromadb.Client()
collection = chroma_client.create_collection("studypal")

ids = [f"chunk_{i}" for i in range(len(chunks))]
collection.add(ids=ids, embeddings=vectors, documents=chunks)
print("Data stored in CHromaDB")


def ask_question(question):
    print(f"\nProcessing question: {question}")
    question_vector = model.encode([question]).tolist()
    results = collection.query(query_embeddings=question_vector, n_results=3)
    retrieved_chunks = results["documents"][0]
    context = "\n".join(retrieved_chunks)
    print(f"\nRetrieved chunks:")
    for i, chunk in enumerate(retrieved_chunks):
        print(f"Chunk {i+1}: {chunk[:80]}...")

    prompt = f"""Answer the question based on the following context below.
    if the answer is not present in the context, say you don't know.'
    Context: {context}
    Question: {question}
    Answer:
    """

    response = openai_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
    )
    answer = response.choices[0].message.content
    print(f"\nAnswer: {answer}")
    return answer


print("\n" + "=" * 50)
print("Welcome to StudyPal! Ask any question related to the document.")
print("=" * 50)

ask_question("What is the maternity leave policy?")
ask_question("How many days can i work from home?")
ask_question("when are salaries credited?")

# Print first 80 characters of each chunk
