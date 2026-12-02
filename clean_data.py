
import pandas as pd
import re

# Charger le dataset
df = pd.read_csv(
    "dataset_tendances_parfums_tiktok_facebook_demo.csv"
)

print("Dataset initial :", df.shape)

# Conserver une copie du texte original
df["texte_original"] = df[
    "texte_publication_ou_commentaire"
]

# Nettoyage du texte
def nettoyer_texte(texte):
    texte = str(texte)

    # Supprimer les URLs
    texte = re.sub(
        r"https?://\S+|www\.\S+", "", texte
    )

    # Normaliser les espaces
    texte = re.sub(r"\s+", " ", texte)

    return texte.strip()

df["texte_nettoye"] = df[
    "texte_publication_ou_commentaire"
].apply(nettoyer_texte)

# Normaliser les catégories
colonnes = [
    "platform",
    "marque",
    "parfum",
    "famille_olfactive",
    "theme_tendance",
    "langue"
]

for col in colonnes:
    df[col] = df[col].astype(str).str.strip()

# Convertir les dates
df["date_publication"] = pd.to_datetime(
    df["date_publication"], errors="coerce"
)

# Vérifier les valeurs numériques
for col in ["likes", "commentaires", "partages"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Supprimer les lignes sans texte
df = df[df["texte_nettoye"] != ""]

# Supprimer les identifiants manquants
df = df.dropna(subset=["post_id"])

# Supprimer les doublons d'identifiants
df = df.drop_duplicates(subset=["post_id"])

# Signaler les textes identiques sans supprimer
df["texte_duplique"] = df[
    "texte_nettoye"
].duplicated(keep=False)

# Créer une colonne mensuelle
df["mois"] = df["date_publication"].dt.to_period("M").astype(str)

# Exporter
df.to_csv(
    "avis_nettoyes.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Dataset nettoyé :", df.shape)
print("Fichier avis_nettoyes.csv créé")

