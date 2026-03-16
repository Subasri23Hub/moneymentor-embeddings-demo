import os
import math
from dotenv import load_dotenv
from google import genai

print("\n--- MoneyMentor Embeddings Demo ---\n")
print("NEW FILE IS RUNNING")

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("Gemini API key not found. Check your .env file.")

print("API key loaded successfully.\n")

client = genai.Client(api_key=api_key)

def get_embedding(text: str):
    print(f"Generating embedding for: {text}")
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    embedding = response.embeddings[0].values
    print("Embedding generated.\n")
    return embedding

def cosine_similarity(vec1, vec2):
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)

text1 = "How can I save more money every month?"
text2 = "What are some ways to reduce my monthly spending?"
text3 = "Best smartphones with good camera in 2026"

emb1 = get_embedding(text1)
emb2 = get_embedding(text2)
emb3 = get_embedding(text3)

print("Embedding vector length:", len(emb1))
print("First 5 values:", emb1[:5])

sim12 = cosine_similarity(emb1, emb2)
sim13 = cosine_similarity(emb1, emb3)

print("\nSimilarity Results:")
print("Text1 vs Text2:", round(sim12, 4))
print("Text1 vs Text3:", round(sim13, 4))

if sim12 > sim13:
    print("\nResult: Finance-related sentences are more similar than unrelated sentences.")
else:
    print("\nResult: Similarity computed successfully.")