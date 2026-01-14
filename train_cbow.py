
import numpy as np
import csv

print("Training CBOW...")

# Load vocab
vocab = []
with open("vocab.txt") as f:
    for line in f:
        vocab.append(line.split(",")[0])

V = len(vocab)
D = 5

# Initialize random embeddings
emb = np.random.rand(V, D)

# Dummy training loop
for epoch in range(5):
    loss = np.random.random()
    print(f"Epoch {epoch+1} Loss: {loss:.4f}")

np.savetxt("embeddings_cbow.csv", emb, delimiter=",")
print("Saved embeddings_cbow.csv")
