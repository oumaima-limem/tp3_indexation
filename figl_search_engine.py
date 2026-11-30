
import math
import re

# Chargement des documents
documents = {}

with open("documents.tsv", "r", encoding="utf-8") as fichier:
    for ligne in fichier:
        ligne = ligne.strip()
        if ligne:
            doc_id, texte = ligne.split(maxsplit=1)
            documents[doc_id] = texte

N = len(documents)

# Prétraitement
stop_words = {
    "the", "is", "are", "a", "an", "and", "or",
    "of", "in", "on", "to", "for", "with",
    "use", "using", "as", "by", "this", "that"
}

def preprocess(text):
    text = text.lower()
    tokens = re.findall(r"\b[a-z0-9]+\b", text)
    return [word for word in tokens if word not in stop_words]


# Construction de l'index inversé
def construire_index(documents):
    index = {}

    for doc_id, texte in documents.items():
        terms = preprocess(texte)

        for term in terms:
            if term not in index:
                index[term] = {"df": 0, "postings": {}}

            if doc_id not in index[term]["postings"]:
                index[term]["df"] += 1
                index[term]["postings"][doc_id] = 0

            index[term]["postings"][doc_id] += 1

    return index


index_inverse = construire_index(documents)
vocabulary = sorted(index_inverse.keys())


# Calcul IDF et TF-IDF
def calculer_idf(term):
    df = index_inverse[term]["df"]
    return math.log10(N / df)


def poids_tfidf(term, doc_id):
    if term not in index_inverse:
        return 0

    postings = index_inverse[term]["postings"]

    if doc_id not in postings:
        return 0

    tf = postings[doc_id]
    return (1 + math.log10(tf)) * calculer_idf(term)


# Vecteur d'un document
def document_vector(doc_id):
    return [poids_tfidf(term, doc_id) for term in vocabulary]


# Vecteur de la requête
def query_vector(query):
    query_terms = preprocess(query)
    query_tf = {}

    for term in query_terms:
        query_tf[term] = query_tf.get(term, 0) + 1

    vector = []

    for term in vocabulary:
        if term in query_tf:
            tf = query_tf[term]
            poids = (1 + math.log10(tf)) * calculer_idf(term)
        else:
            poids = 0

        vector.append(poids)

    return vector


# Calcul de la similarité cosinus
def cosine_similarity(v1, v2):
    produit = sum(a * b for a, b in zip(v1, v2))
    norme1 = math.sqrt(sum(a ** 2 for a in v1))
    norme2 = math.sqrt(sum(b ** 2 for b in v2))

    if norme1 == 0 or norme2 == 0:
        return 0

    return produit / (norme1 * norme2)


# Préparation des vecteurs des documents
document_vectors = {}

for doc_id in documents:
    document_vectors[doc_id] = document_vector(doc_id)


# Recherche des documents
def search_engine(query, k):
    vector_q = query_vector(query)
    results = []

    for doc_id, vector_d in document_vectors.items():
        score = cosine_similarity(vector_q, vector_d)

        if score > 0:
            results.append((doc_id, score))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:k]


# Interface du moteur
print("\n========================================")
print("          FIGL SEARCH ENGINE V2")
print("========================================")
print("Documents indexed :", N)
print("Vocabulary size   :", len(vocabulary))

while True:
    query = input("\nQuery > ").strip()

    if query.lower() == "exit":
        print("Fermeture du moteur.")
        break

    if not query:
        print("Veuillez saisir une requête.")
        continue

    print("\n1. Top-3")
    print("2. Top-5")
    print("3. Top-10")

    choix = input("Votre choix > ").strip()

    if choix == "1":
        k = 3
    elif choix == "2":
        k = 5
    elif choix == "3":
        k = 10
    else:
        print("Choix invalide, Top-5 utilisé.")
        k = 5

    results = search_engine(query, k)

    print("\nRésultats pour :", query)
    print("----------------------------------------")

    if not results:
        print("Aucun document pertinent trouvé.")
    else:
        for i, (doc_id, score) in enumerate(results, start=1):
            print(f"\n{i}. {doc_id} | Score = {score:.4f}")
            print(documents[doc_id])

    print("----------------------------------------")
