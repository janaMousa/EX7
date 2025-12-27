import os
import re
import math
from collections import Counter, defaultdict


BASE_DIR = "asr_phoneme_assignment_v2"
os.makedirs(BASE_DIR, exist_ok=True)

docs = {
    "doc_text_1.txt": "fast train arrives",
    "doc_text_2.txt": "late train today",


    "doc_asr_1.txt": "vast trane a rives",     # fast->vast, train->trane, arrives->a rives (split)
    "doc_asr_2.txt": "fast train a rrives todey"  # arrives split+spelling, today->todey
}

for fn, content in docs.items():
    with open(os.path.join(BASE_DIR, fn), "w", encoding="utf-8") as f:
        f.write(content + "\n")

# Query (NO errors) with 3-4 words
QUERY = "fast train arrives today"



def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z\s]", " ", s)   # keep only letters/spaces (English toy example)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def word_to_pseudo_phonemes(w: str) -> list[str]:
    """
    Very small, rule-based pseudo-G2P mapper.
    This is NOT real phonetics, but it behaves like a phonetic normalization layer:
    - Collapses common digraphs
    - Normalizes vowel groups
    - Converts letters into a small symbol inventory
    """
    w = w.lower()

    # collapse some common patterns (very rough)
    w = w.replace("ph", "f")
    w = w.replace("ck", "k")
    w = w.replace("qu", "kw")
    w = w.replace("sh", "S")
    w = w.replace("ch", "C")
    w = w.replace("th", "T")
    w = w.replace("ng", "N")

    # normalize vowel groups to a single symbol 'V'
    w = re.sub(r"[aeiouy]+", "V", w)

    # map remaining consonants to themselves (but keep only a-z and our special caps)

    cleaned = []
    for c in w:
        if c.isalpha() or c in {"V", "S", "C", "T", "N"}:
            cleaned.append(c)
    w = "".join(cleaned)

    # break into symbols (each char is a "phoneme")
    # We'll keep: 'V' is vowel-class; consonants are lowercase letters; special ones are caps.
    return list(w) if w else ["_"]  # '_' for empty


def text_to_pseudo_phonemes(text: str) -> list[str]:
    """
    Converts text -> list of pseudo-phoneme symbols with word boundaries.
    """
    text = normalize_text(text)
    phon = ["#"]
    for w in text.split():
        phon.extend(word_to_pseudo_phonemes(w))
        phon.append("#")
    return phon

def phoneme_3grams(phon: list[str]) -> list[tuple[str, str, str]]:
    return [tuple(phon[i:i+3]) for i in range(len(phon) - 2)]

def doc_3gram_counts(text: str) -> Counter:
    phon = text_to_pseudo_phonemes(text)
    grams = phoneme_3grams(phon)
    return Counter(grams)

def cosine_dense(a: dict, b: dict) -> float:
    # dot
    dot = 0.0
    for k, av in a.items():
        dot += av * b.get(k, 0.0)
    na = math.sqrt(sum(v*v for v in a.values()))
    nb = math.sqrt(sum(v*v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)

def tfidf_vectors(doc_counts: dict[str, Counter]):
    """
    Build TF-IDF vectors from 3-gram counts.
    TF: raw count
    IDF: log((N+1)/(df+1)) + 1
    Returns dict: name -> dict(gram -> weight)
    """
    N = len(doc_counts)
    df = Counter()
    for counts in doc_counts.values():
        for gram in counts:
            df[gram] += 1

    idf = {}
    for gram, dfi in df.items():
        idf[gram] = math.log((N + 1) / (dfi + 1)) + 1.0

    vectors = {}
    for name, counts in doc_counts.items():
        vec = {}
        for gram, tf in counts.items():
            vec[gram] = tf * idf[gram]
        vectors[name] = vec

    return vectors


doc_texts = {}
for fn in docs:
    with open(os.path.join(BASE_DIR, fn), "r", encoding="utf-8") as f:
        doc_texts[fn] = f.read().strip()

doc_counts = {fn: doc_3gram_counts(txt) for fn, txt in doc_texts.items()}
doc_vecs = tfidf_vectors(doc_counts)

N = len(doc_counts)
df = Counter()
for counts in doc_counts.values():
    for gram in counts:
        df[gram] += 1
idf = {gram: (math.log((N + 1) / (dfi + 1)) + 1.0) for gram, dfi in df.items()}

q_counts = doc_3gram_counts(QUERY)
q_vec = {gram: tf * idf.get(gram, math.log((N + 1) / 1) + 1.0) for gram, tf in q_counts.items()}


q_ph = text_to_pseudo_phonemes(QUERY)
q_grams = phoneme_3grams(q_ph)

print("Query:", QUERY)
print("Query pseudo-phonemes:", q_ph)
print("Query phoneme-3grams:", q_grams)
print()


scores = []
for fn, vec in doc_vecs.items():
    score = cosine_dense(q_vec, vec)
    scores.append((fn, score))

scores.sort(key=lambda x: x[1], reverse=True)

print("Results (TF-IDF cosine similarity):")
for rank, (fn, score) in enumerate(scores, start=1):
    print(f"{rank}. {fn:14s}  score={score:.4f}  text='{doc_texts[fn]}'")

out_path = os.path.join(BASE_DIR, "results.txt")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(f"Query: {QUERY}\n\n")
    for rank, (fn, score) in enumerate(scores, start=1):
        f.write(f"{rank}. {fn}  score={score:.4f}  text='{doc_texts[fn]}'\n")

print(f"\nCreated files in: {BASE_DIR}")
print(f"Saved ranking to: {out_path}")
