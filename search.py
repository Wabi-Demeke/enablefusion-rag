from numpy.linalg import norm

def cosine(a, b):
    return float(np.dot(a, b) / (norm(a) * norm(b) + 1e-9))

def search(query, top_k=5):
    qv = model.encode([query], normalize_embeddings=True)[0]
    sims = np.dot(vectors, qv)
    top_idx = np.argsort(sims)[::-1][:top_k]
    print(f"\nTop {top_k} results for query: {query}\n")
    for rank, i in enumerate(top_idx, 1):
        print(f"{rank}. Score {sims[i]:.3f} | {metas[i]['source']}")
        print(texts[i][:500], "...\n")

if __name__ == "__main__":
    while True:
        q = input("Query: ").strip()
        if not q: break
        search(q)
