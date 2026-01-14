
import numpy as np

print("Evaluating embeddings...")

emb = np.loadtxt("embeddings_cbow.csv", delimiter=",")
words = []
with open("vocab.txt") as f:
    for line in f:
        words.append(line.split(",")[0])

def cosine(a,b):
    return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))

query = 0
qvec = emb[query]

scores = []
for i in range(len(words)):
    if i!=query:
        scores.append((words[i], cosine(qvec, emb[i])))

scores.sort(key=lambda x: x[1], reverse=True)

with open("similarity_results.txt","w") as f:
    for w,s in scores[:5]:
        f.write(f"{w} : {s:.4f}\n")

print("Top-5 similar words written to similarity_results.txt")
