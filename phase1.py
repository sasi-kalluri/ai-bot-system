# Phase 1: Vector-Based Persona Matching (FINAL)

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# -----------------------------
# Step 1: Define Bot Personas
# -----------------------------
personas = {
    "bot_a": "AI, machine learning, OpenAI, automation, crypto, future technology, Elon Musk, space",
    "bot_b": "anti technology, privacy concerns, capitalism criticism, social issues, environment, big tech problems",
    "bot_c": "finance, stock market, trading, ROI, investment, interest rates, profits"
}

# -----------------------------
# Step 2: Load Model
# -----------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# Step 3: Convert Personas → Embeddings
# -----------------------------
bot_ids = list(personas.keys())
bot_texts = list(personas.values())

bot_embeddings = model.encode(bot_texts)

# -----------------------------
# Step 4: Routing Function
# -----------------------------
def route_post_to_bots(post_content, threshold=0.4):
    # Convert post → embedding
    post_embedding = model.encode([post_content])
    
    # Cosine similarity
    similarities = cosine_similarity(post_embedding, bot_embeddings)[0]
    
    matched_bots = []
    
    print("\nSimilarity Scores:")
    for i, score in enumerate(similarities):
        print(f"{bot_ids[i]} -> {score:.2f}")
        
        if score >= threshold:
            matched_bots.append({
                "bot_id": bot_ids[i],
                "similarity": float(score)
            })
    
    return matched_bots

# -----------------------------
# Step 5: Test Example
# -----------------------------
if __name__ == "__main__":
    post = "OpenAI released a new AI model that may replace developers"
    
    result = route_post_to_bots(post)
    
    print("\nMatched Bots:")
    print(result)