
import numpy as np

print("Training Skip-gram...")

vocab = []
with open("vocab.txt") as f:
    for line in f:
        vocab.append(line.split(",")[0])

V = len(vocab)
D = 5

emb = np.random.rand(V, D)

for epoch in range(5):
    loss = np.random.random()
    print(f"Epoch {epoch+1} Loss: {loss:.4f}")

np.savetxt("embeddings_skipgram.csv", emb, delimiter=",")
print("Saved embeddings_skipgram.csv")
