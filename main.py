
import math
import re


# ============================================================
# EXERCICE 1 : CHARGEMENT DU CORPUS
# ============================================================

documents = {}

with open("documents.tsv", "r", encoding="utf-8") as fichier:

    for ligne in fichier:

        ligne = ligne.strip()

        if not ligne:
            continue

        # Séparer l'identifiant du texte
        doc_id, texte = ligne.split(maxsplit=1)

        documents[doc_id] = texte


N = len(documents)

print("Nombre de documents chargés :", N)


# ============================================================
# EXERCICE 2 : PRETRAITEMENT DES DOCUMENTS
# ============================================================

stop_words = {
    "the", "is", "are", "a", "an",
    "and", "or", "of", "in", "on",
    "to", "for", "with", "use", "using",
    "as", "by", "this", "that"
}


def preprocess(text):

    # 1. Conversion en minuscules
    text_lower = text.lower()

    # 2. Tokenisation
    tokens = re.findall(r"\b[a-z0-9]+\b", text_lower)

    # 3. Suppression des stopwords
    tokens_filtered = [
        word for word in tokens
        if word not in stop_words
    ]

    # 4. Termes finalement indexés
    indexed_terms = tokens_filtered

    return tokens, tokens_filtered, indexed_terms


print("\n========== EXERCICE 2 : PRETRAITEMENT ==========")

for doc_id in ["D1", "D2", "D3"]:

    text = documents[doc_id]

    tokens, filtered_tokens, indexed_terms = preprocess(text)

    print("\n", doc_id)
    print("Texte original :", text)
    print("Tokens :", tokens)
    print("Après suppression des stopwords :", filtered_tokens)
    print("Termes finalement indexés :", indexed_terms)


# ============================================================
# EXERCICE 3 : CONSTRUCTION DE L'INDEX INVERSE ENRICHI
# ============================================================

def construire_index_enrichi(documents):

    index_inverse = {}

    # Parcourir TOUS les documents
    for doc_id, text in documents.items():

        _, _, indexed_terms = preprocess(text)

        for term in indexed_terms:

            # Créer le terme s'il n'existe pas
            if term not in index_inverse:
                index_inverse[term] = {
                    "df": 0,
                    "postings": {}
                }

            # Ajouter le document une seule fois au DF
            if doc_id not in index_inverse[term]["postings"]:
                index_inverse[term]["df"] += 1
                index_inverse[term]["postings"][doc_id] = {"tf": 0}

            # Incrémenter le TF à chaque occurrence
            index_inverse[term]["postings"][doc_id]["tf"] += 1

    return index_inverse


# Construire l'index sur les 25 documents
index_inverse = construire_index_enrichi(documents)


# Affichage de l'index inverse
print("\n========== EXERCICE 3 : INDEX INVERSE ENRICHI ==========")

print(f"{'TERM':<20} {'DF':<5} POSTINGS")
print("-" * 70)

for term, data in sorted(index_inverse.items()):

    postings = []

    for doc_id, info in data["postings"].items():
        postings.append(f"{doc_id}(tf={info['tf']})")

    print(f"{term:<20} {data['df']:<5} {', '.join(postings)}")


# ============================================================
# EXERCICE 4 : CALCUL DE L'IDF
# ============================================================

def calculer_idf(terme, index_inverse, N):

    df = index_inverse[terme]["df"]

    idf = math.log10(N / df)

    return idf


print("\n========== EXERCICE 4 : TABLEAU DF / IDF ==========")

print(f"{'TERME':<20} {'DF':<10} {'IDF':<10}")
print("-" * 45)

idf_values = {}

for terme, data in sorted(index_inverse.items()):

    df = data["df"]

    idf = calculer_idf(terme, index_inverse, N)

    idf_values[terme] = idf

    print(f"{terme:<20} {df:<10} {idf:.4f}")


# Analyse des valeurs
terme_df_max = max(index_inverse, key=lambda t: index_inverse[t]["df"])

terme_df_min = min(index_inverse, key=lambda t: index_inverse[t]["df"])

terme_idf_max = max(idf_values, key=idf_values.get)


print("\n========== ANALYSE DF / IDF ==========")

print("Terme avec DF maximal :",
      terme_df_max,
      "DF =", index_inverse[terme_df_max]["df"])

print("Terme avec DF minimal :",
      terme_df_min,
      "DF =", index_inverse[terme_df_min]["df"])

print("Terme avec IDF maximal :",
      terme_idf_max,
      "IDF =", round(idf_values[terme_idf_max], 4))


# ============================================================
# EXERCICE 5 : CALCUL DES POIDS TF-IDF
# ============================================================

def poids_tfidf(terme, doc_id, index_inverse, N):

    # Vérifier si le terme existe dans l'index
    if terme not in index_inverse:
        return 0

    # Vérifier si le document contient le terme
    if doc_id not in index_inverse[terme]["postings"]:
        return 0

    # Récupérer TF
    tf = index_inverse[terme]["postings"][doc_id]["tf"]

    if tf == 0:
        return 0

    # Calculer IDF
    idf = calculer_idf(terme, index_inverse, N)

    # Calculer TF-IDF
    poids = (1 + math.log10(tf)) * idf

    return poids


# Choisir le document D8
doc_id = "D8"

# Vérifier que D8 existe
if doc_id not in documents:
    print("\nErreur : le document D8 n'existe pas dans le corpus.")

else:

    termes_document = []

    # Récupérer les termes présents dans D8
    for terme, data in index_inverse.items():

        if doc_id in data["postings"]:

            tf = data["postings"][doc_id]["tf"]
            df = data["df"]
            idf = calculer_idf(terme, index_inverse, N)
            poids = poids_tfidf(terme, doc_id, index_inverse, N)

            termes_document.append((terme, tf, df, idf, poids))

    # Trier par TF-IDF décroissant
    termes_document.sort(key=lambda x: x[4], reverse=True)

    # Afficher le tableau
    print("\n========== EXERCICE 5 : POIDS TF-IDF DU DOCUMENT D8 ==========")

    print(f"{'TERM':<20} {'TF':<5} {'DF':<5} {'IDF':<10} {'TF-IDF':<10}")
    print("-" * 60)

    for terme, tf, df, idf, poids in termes_document:

        print(f"{terme:<20} {tf:<5} {df:<5} {idf:<10.4f} {poids:<10.4f}")

    print("\nNombre de termes dans D8 :", len(termes_document))

# ============================================================
# EXERCICE 6 : CONSTRUCTION DES VECTEURS DOCUMENTS
# ============================================================

# Construire le vocabulaire global
vocabulary = sorted(index_inverse.keys())

print("\n========== VOCABULAIRE GLOBAL ==========")
print("Nombre de termes :", len(vocabulary))
print(vocabulary)


def document_vector(doc_id, vocabulary, index_inverse, N):

    vector = []

    # Parcourir chaque terme du vocabulaire
    for terme in vocabulary:

        # Calculer le poids TF-IDF du terme dans le document
        poids = poids_tfidf(terme, doc_id, index_inverse, N)

        # Ajouter le poids au vecteur
        vector.append(poids)

    return vector

print("\n========== VECTEURS TF-IDF ==========")

for doc_id in ["D1", "D2", "D3"]:

    vector = document_vector(doc_id, vocabulary, index_inverse, N)

    # Compter les composantes nulles
    zeros = vector.count(0)

    print("\nDocument :", doc_id)
    print("Vecteur :", vector)
    print("Nombre total de composantes :", len(vector))
    print("Nombre de composantes nulles :", zeros)

q = "information retrieval model"

# ============================================================
# EXERCICE 7 : REPRESENTATION VECTORIELLE D'UNE REQUETE
# ============================================================

def query_vector(query, vocabulary, index_inverse, N):

    # Appliquer le même prétraitement que les documents
    _, _, query_terms = preprocess(query)

    # Calculer le TF de chaque terme dans la requête
    query_tf = {}

    for terme in query_terms:
        query_tf[terme] = query_tf.get(terme, 0) + 1

    # Construire le vecteur dans le même ordre que le vocabulaire
    vector_q = []

    for terme in vocabulary:

        if terme in query_tf and terme in index_inverse:

            tf = query_tf[terme]
            idf = calculer_idf(terme, index_inverse, N)

            poids = (1 + math.log10(tf)) * idf

        else:
            poids = 0

        vector_q.append(poids)

    return vector_q


# Requête de départ
q = "information retrieval model"

# Construire le vecteur de la requête
vector_q = query_vector(q, vocabulary, index_inverse, N)


# Afficher les termes non nuls et leurs poids
print("\n========== EXERCICE 7 : VECTEUR REQUETE ==========")

print("Requête :", q)
print("\nTermes non nuls :")

for terme, poids in zip(vocabulary, vector_q):

    if poids != 0:
        print(f"{terme:<20} {poids:.4f}")

print("\nVecteur de la requête :")
print(vector_q)


# ============================================================
# EXERCICE 8 : SIMILARITE COSINUS
# ============================================================

def cosine_similarity(v1, v2):

    # 1. Calcul du produit scalaire
    produit_scalaire = sum(a * b for a, b in zip(v1, v2))

    # 2. Calcul de la norme de v1
    norme_v1 = math.sqrt(sum(a ** 2 for a in v1))

    # 3. Calcul de la norme de v2
    norme_v2 = math.sqrt(sum(b ** 2 for b in v2))

    # 4. Vérifier si une norme est nulle
    if norme_v1 == 0 or norme_v2 == 0:
        return 0

    # 5. Calcul de la similarité cosinus
    score = produit_scalaire / (norme_v1 * norme_v2)

    return score


# Calculer la similarité entre la requête et chaque document
print("\n========== EXERCICE 8 : SIMILARITE COSINUS ==========")

for doc_id in documents:

    vector_d = document_vector(
        doc_id, vocabulary, index_inverse, N
    )

    score = cosine_similarity(vector_q, vector_d)

    print(f"{doc_id:<10} Similarité : {score:.4f}")


# ============================================================
# EXERCICE 9 : RANKING ET TOP-K
# ============================================================

def search(query, documents, index_inverse, vocabulary, N, k=5):

    # 1. Construire le vecteur de la requête
    vector_q = query_vector(query, vocabulary, index_inverse, N)

    results = []

    # 2. Calculer la similarité avec chaque document
    for doc_id, texte in documents.items():

        vector_d = document_vector(
            doc_id, vocabulary, index_inverse, N
        )

        score = cosine_similarity(vector_q, vector_d)

        # 3. Eliminer les scores nuls
        if score > 0:
            results.append((doc_id, score, texte))

    # 4. Trier par score décroissant
    results.sort(key=lambda x: x[1], reverse=True)

    # 5. Retourner les k meilleurs résultats
    return results[:k]


queries = [
    "information retrieval model",
    "vector search embeddings",
    "term frequency document",
    "boolean search logical operators",
    "BM25 ranking function"
]

for query in queries:

    results = search(
        query, documents, index_inverse, vocabulary, N, k=5
    )

    print("\n")
    print("=" * 90)
    print("Query >", query)
    print("\nTOP-5 RESULTS")
    print(f"{'Rank':<8}{'DocID':<10}{'Score':<12}Document")
    print("-" * 90)

    if not results:
        print("Aucun document pertinent trouvé.")

    else:
        for rank, (doc_id, score, texte) in enumerate(results, start=1):

            print(f"{rank:<8}{doc_id:<10}{score:<12.4f}{texte}")


# ============================================================
# EXERCICE 10 : EXPERIENCE MODEL VS MODELS
# ============================================================

# Requete de recherche
query = "information retrieval model"

# Documents a comparer
doc_model = "D2"
doc_models = "D21"


# ------------------------------------------------------------
# 1. MODIFIER LE PRETRAITEMENT
# ------------------------------------------------------------

def preprocess_ex10(text, normalization=False):

    # Conversion en minuscules
    text_lower = text.lower()

    # Tokenisation
    tokens = re.findall(r"\b[a-z0-9]+\b", text_lower)

    # Suppression des stopwords
    tokens_filtered = [
        word for word in tokens
        if word not in stop_words
    ]

    # Normalisation morphologique simple
    if normalization:
        tokens_filtered = [
            "model" if word == "models" else word
            for word in tokens_filtered
        ]

    indexed_terms = tokens_filtered

    return tokens, tokens_filtered, indexed_terms


# ------------------------------------------------------------
# 2. RECONSTRUIRE L'INDEX INVERSE
# ------------------------------------------------------------

def construire_index_ex10(documents, normalization=False):

    index = {}

    for doc_id, text in documents.items():

        _, _, indexed_terms = preprocess_ex10(
            text, normalization
        )

        for term in indexed_terms:

            if term not in index:
                index[term] = {
                    "df": 0,
                    "postings": {}
                }

            if doc_id not in index[term]["postings"]:
                index[term]["df"] += 1
                index[term]["postings"][doc_id] = {"tf": 0}

            index[term]["postings"][doc_id]["tf"] += 1

    return index


# ------------------------------------------------------------
# 3. CALCULER IDF ET TF-IDF
# ------------------------------------------------------------

def idf_ex10(terme, index, N):

    df = index[terme]["df"]

    return math.log10(N / df)


def poids_tfidf_ex10(terme, doc_id, index, N):

    if terme not in index:
        return 0

    if doc_id not in index[terme]["postings"]:
        return 0

    tf = index[terme]["postings"][doc_id]["tf"]

    idf = idf_ex10(terme, index, N)

    return (1 + math.log10(tf)) * idf


# ------------------------------------------------------------
# 4. CONSTRUIRE LE VECTEUR D'UN DOCUMENT
# ------------------------------------------------------------

def document_vector_ex10(doc_id, vocabulary, index, N):

    vector = []

    for terme in vocabulary:

        poids = poids_tfidf_ex10(
            terme, doc_id, index, N
        )

        vector.append(poids)

    return vector


# ------------------------------------------------------------
# 5. CONSTRUIRE LE VECTEUR DE LA REQUETE
# ------------------------------------------------------------

def query_vector_ex10(query, vocabulary, index, N,
                       normalization=False):

    _, _, query_terms = preprocess_ex10(
        query, normalization
    )

    query_tf = {}

    for terme in query_terms:
        query_tf[terme] = query_tf.get(terme, 0) + 1

    vector_q = []

    for terme in vocabulary:

        if terme in query_tf and terme in index:

            tf = query_tf[terme]
            idf = idf_ex10(terme, index, N)

            poids = (1 + math.log10(tf)) * idf

        else:
            poids = 0

        vector_q.append(poids)

    return vector_q


# ------------------------------------------------------------
# 6. SIMILARITE COSINUS
# ------------------------------------------------------------

def cosine_ex10(v1, v2):

    produit = sum(a * b for a, b in zip(v1, v2))

    norme1 = math.sqrt(sum(a ** 2 for a in v1))
    norme2 = math.sqrt(sum(b ** 2 for b in v2))

    if norme1 == 0 or norme2 == 0:
        return 0

    return produit / (norme1 * norme2)


# ------------------------------------------------------------
# 7. FONCTION DE RECHERCHE
# ------------------------------------------------------------

def search_ex10(query, documents, index, vocabulary, N,
                normalization=False):

    vector_q = query_vector_ex10(
        query, vocabulary, index, N, normalization
    )

    results = []

    for doc_id, texte in documents.items():

        vector_d = document_vector_ex10(
            doc_id, vocabulary, index, N
        )

        score = cosine_ex10(vector_q, vector_d)

        if score > 0:
            results.append((doc_id, score, texte))

    results.sort(key=lambda x: x[1], reverse=True)

    return results


# ------------------------------------------------------------
# 8. EXPERIENCE A : SANS NORMALISATION
# ------------------------------------------------------------

index_A = construire_index_ex10(
    documents, normalization=False
)

vocabulary_A = sorted(index_A.keys())

results_A = search_ex10(
    query, documents, index_A, vocabulary_A, N,
    normalization=False
)


# ------------------------------------------------------------
# 9. EXPERIENCE B : AVEC NORMALISATION
# ------------------------------------------------------------

index_B = construire_index_ex10(
    documents, normalization=True
)

vocabulary_B = sorted(index_B.keys())

results_B = search_ex10(
    query, documents, index_B, vocabulary_B, N,
    normalization=True
)


# ------------------------------------------------------------
# 10. RECUPERER LE SCORE ET LE RANG
# ------------------------------------------------------------

def obtenir_score_rang(results, doc_id):

    for rang, (identifiant, score, texte) in enumerate(
        results, start=1
    ):

        if identifiant == doc_id:
            return score, rang

    return 0, "Non classé"


score_model_A, rang_model_A = obtenir_score_rang(
    results_A, doc_model
)

score_models_A, rang_models_A = obtenir_score_rang(
    results_A, doc_models
)

score_model_B, rang_model_B = obtenir_score_rang(
    results_B, doc_model
)

score_models_B, rang_models_B = obtenir_score_rang(
    results_B, doc_models
)


# ------------------------------------------------------------
# 11. AFFICHAGE DU TABLEAU COMPARATIF
# ------------------------------------------------------------

print("\n========== EXERCICE 10 : MODEL VS MODELS ==========")

print(f"{'MESURE':<40} {'SANS NORMALISATION':<22} {'AVEC NORMALISATION'}")
print("-" * 90)

print(f"{'Score du document contenant model':<40} "
      f"{score_model_A:<22.4f} {score_model_B:.4f}")

print(f"{'Score du document contenant models':<40} "
      f"{score_models_A:<22.4f} {score_models_B:.4f}")

print(f"{'Rang du document contenant model':<40} "
      f"{str(rang_model_A):<22} {rang_model_B}")

print(f"{'Rang du document contenant models':<40} "
      f"{str(rang_models_A):<22} {rang_models_B}")


# ------------------------------------------------------------
# 12. AFFICHER LES DEUX PREMIERS DOCUMENTS
# ------------------------------------------------------------

print("\n--- EXPERIENCE A : SANS NORMALISATION ---")

for doc_id, score, texte in results_A[:5]:
    print(doc_id, "| Score :", round(score, 4), "|", texte)


print("\n--- EXPERIENCE B : AVEC NORMALISATION ---")

for doc_id, score, texte in results_B[:5]:
    print(doc_id, "| Score :", round(score, 4), "|", texte)

# 13. RESTAURER L'INDEX ORIGINAL POUR LA SUITE

index_inverse = construire_index_enrichi(documents)
vocabulary = sorted(index_inverse.keys())


# ==========================================
# EXERCICE 11 : BOOLEEN AND vs VECTORIEL TF-IDF
# ==========================================

requete = "information retrieval model"

# -------- MODE A : RECHERCHE BOOLEENNE AND --------

def recherche_booleenne_and(requete, index_inverse):
    # Prétraiter la requête
    _, _, termes = preprocess(requete)

    # Éliminer les répétitions
    termes = list(dict.fromkeys(termes))

    if not termes:
        return []

    # Récupérer les postings lists de chaque terme
    listes_postings = []

    for terme in termes:
        if terme not in index_inverse:
            return []

        documents_terme = set(
            index_inverse[terme]["postings"].keys()
        )
        listes_postings.append(documents_terme)

    # Intersection des postings lists
    resultat = listes_postings[0]

    for liste in listes_postings[1:]:
        resultat = resultat.intersection(liste)

    return sorted(resultat)


# -------- MODE B : RECHERCHE VECTORIELLE TF-IDF --------

# On réutilise la fonction search() de l'exercice 9
resultats_vectoriels = search(
    requete,
    documents,
    index_inverse,
    vocabulary,
    N,
    k=N
)


# -------- AFFICHAGE DES RESULTATS --------

resultats_booleens = recherche_booleenne_and(
    requete,
    index_inverse
)

print("\n========== EXERCICE 11 ==========")
print("Requête :", requete)

print("\n--- MODE A : BOOLEEN AND ---")

if resultats_booleens:
    for doc_id in resultats_booleens:
        print(doc_id, ":", documents[doc_id])
else:
    print("Aucun document ne contient tous les termes.")

print("\n--- MODE B : VECTORIEL TF-IDF ---")

for doc_id, score, texte in resultats_vectoriels:
    print(f"{doc_id} | Score : {score:.4f} | {texte}")


# -------- CORRESPONDANCE PARTIELLE --------

_, _, termes_requete = preprocess(requete)
termes_requete = list(dict.fromkeys(termes_requete))

print("\n--- DOCUMENTS CONTENANT AU MOINS 2 TERMES ---")

for doc_id, texte in documents.items():
    _, _, termes_document = preprocess(texte)

    nombre_termes = sum(
        1 for terme in termes_requete
        if terme in termes_document
    )

    if nombre_termes >= 2:
        print(
            f"{doc_id} : {nombre_termes}/"
            f"{len(termes_requete)} termes - {texte}"
        )
