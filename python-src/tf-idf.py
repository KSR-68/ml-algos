import numpy as np
import pandas as pd
document = [
    "the quick brown fox jumped over the lazy dog",
    "The lazy dog sleeps all day",
    "The quick brown fox hunts in the forest",
    "A lazy afternoon in the forest"
]

def tokenize(document):
    return [docs.lower().split() for docs in document]

def build_corpus(token_doc):
    word_set = set()
    for _ in token_doc:
        for word in _:
            word_set.add(word)
    
    res = {}
    for i, word in enumerate(list(word_set)):
        res[word] = i

    return res

def normalize(vec):
    norm_const = np.sqrt(sum([v**2 for v in vec]))
    for i in range(len(vec)):
        vec[i] /= norm_const
    return vec

#TF Implementation
def get_tf(token_doc, corpus):
    res = []
    for _ in token_doc:
        freq = [0] * len(corpus)
        for word in _:
            freq[corpus[word]] += 1
        
        total_count = sum(freq)
        for i in range(len(freq)):
            freq[i] /= total_count
        res.append(freq)
    return res

def count(token_doc, corpus):
    res = {}
    for word in corpus.keys():
        count = 0
        for doc in token_doc:
            if word in doc:
                count += 1
        res[word] = count
    return res

#IDF Implementation
def get_idf(count_dict):
    N = len(document)
    idf = {}
    for word, count in count_dict.items():
        idf[word] = 1 + np.log(N + 1 / (count + 1))
    return idf

#TF-IDF Implementation
def get_tfidf(token_doc, corpus):
    tf = get_tf(token_doc, corpus)
    idf = get_idf(count(token_doc, corpus), corpus)

    tfidf = []
    for doc in token_doc:
        doc_tfidf = [0] * len(corpus)
        for word in doc:
            doc_tfidf[corpus[word]] = tf[token_doc.index(doc)][corpus[word]] * idf[word]
        
        tfidf.append(normalize(doc_tfidf))
    return tfidf
        
tokenized_document = tokenize(document)
corpus = build_corpus(tokenized_document)
tfidf = get_tfidf(tokenized_document, corpus)

# Create a sorted list of corpus words for column order
corpus_words = sorted(corpus.keys(), key=lambda x: corpus[x])

# Create DataFrame
df = pd.DataFrame(tfidf, columns=corpus_words, index=[f'Doc {i+1}' for i in range(len(document))])

print("TF-IDF Matrix:")
print(df)

"""
Debug
"""
# for word, count in idf_dict.items():
#     print(f'{word} : {count}')

# for doc in get_tf(tokenized_document, corpus):
#     print(f'doc: {doc}\n')

# for key, value in corpus.items():
#     print(f'{key} : {value}')

# for doc in tokenized_document:
#     print(doc)

# for word, count in count_dict.items():
#     print(f'{word} : {count}')