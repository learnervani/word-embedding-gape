
import re, csv
from collections import Counter

print("Building dataset...")

corpus = [
    "A course plan maps learning outcomes to weekly topics and lab sessions.",
    "Continuous assessment includes quizzes and assignments for evaluation.",
    "Faculty track attendance and provide remediation for slow learners.",
    "Accreditation documentation links rubrics and attainment analysis."
]

W = 2

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text

text = " ".join(corpus)
tokens = preprocess(text).split()

print("Tokens:", tokens)

freq = Counter(tokens)
vocab = sorted(freq.keys())
word2id = {w:i for i,w in enumerate(vocab)}

with open("vocab.txt","w") as f:
    for w in vocab:
        f.write(f"{w},{word2id[w]},{freq[w]}\n")

# CBOW
cbow = []
for i in range(W, len(tokens)-W):
    context = tokens[i-W:i] + tokens[i+1:i+W+1]
    target = tokens[i]
    cbow.append(([word2id[w] for w in context], word2id[target]))

with open("cbow_dataset.csv","w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["context_ids","target_id"])
    for c,t in cbow:
        writer.writerow([" ".join(map(str,c)), t])

# Skipgram
skip = []
for i in range(W, len(tokens)-W):
    target = tokens[i]
    context = tokens[i-W:i] + tokens[i+1:i+W+1]
    for w in context:
        skip.append((word2id[target], word2id[w]))

with open("skipgram_dataset.csv","w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["input_id","output_id"])
    for i,o in skip:
        writer.writerow([i,o])

print("Files created: vocab.txt, cbow_dataset.csv, skipgram_dataset.csv")
