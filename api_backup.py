
"""API Scent Intelligence v3 : chiffres calculés par le code, texte par le RAG.

Lancement : python api.py
Swagger : http://127.0.0.1:8000/docs

Fichiers requis à côté : config.py, rag.py, saveurs.json
Optionnels : api_saveurs.py, api_donnees.py, api_dataset.py, dashboard.html
"""

import json
import os
import re
import unicodedata
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field

import config
import rag


BASE_DIR = Path(__file__).resolve().parent
SAVEURS_PATH = Path(os.getenv("SAVEURS_PATH", BASE_DIR / "saveurs.json"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.30"))
AVERTISSEMENT = (
    "Données fictives de démonstration ; durées et indices = hypothèses."
)

SYSTEM_PROMPT = """Tu es un analyste de tendances saveurs et parfums (projet Scent Intelligence).
Règles :
- Réponds UNIQUEMENT à partir des extraits fournis. N'invente aucun chiffre.
- Si la réponse n'est pas dans les extraits, dis que le document ne le précise pas.
- Commence par la réponse directe, puis donne les chiffres clés présents dans les extraits.
- Précise en une phrase que ce sont des données fictives et des hypothèses.
- Réponds en français, en 3 à 4 phrases maximum."""


app = FastAPI(
    title="Scent Intelligence API",
    description=(
        "Tendances saveurs et parfums (données fictives). "
        "Chiffres exacts via /classement, /tendance et /comparer ; "
        "questions libres via /ask (règles + RAG + Ollama)."
    ),
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Modules optionnels
for _module in ("api_saveurs", "api_donnees", "api_dataset"):
    try:
        app.include_router(__import__(_module).router)
    except ImportError:
        pass


# ---------- DONNÉES ----------

def norm(s: str) -> str:
    s = "".join(
        c
        for c in unicodedata.normalize("NFKD", s.lower())
        if not unicodedata.combining(c)
    )
    return re.sub(r"[^a-z0-9 ]+", " ", s)


def charger() -> list[dict]:
    if not SAVEURS_PATH.exists():
        raise HTTPException(
            500,
            f"saveurs.json introuvable : {SAVEURS_PATH}"
        )

    return json.loads(SAVEURS_PATH.read_text(encoding="utf-8"))


def trouver(nom: str) -> dict:
    n = norm(nom).strip()

    for s in charger():
        if norm(s["nom"]).strip() == n:
            return s

    raise HTTPException(
        404,
        {
            "erreur": f"'{nom}' introuvable",
            "disponibles": [s["nom"] for s in charger()],
        },
    )


CRITERES = {
    "indice": ("indice_potentiel_ca", "indice de chiffre d'affaires"),
    "croissance": ("croissance_3m_pct", "croissance sur 3 mois"),
    "tds": ("tds", "score de durabilité"),
    "note": ("note_moyenne", "note moyenne"),
}


def classer(famille: str | None, critere: str) -> list[dict]:
    champ = CRITERES[critere][0]

    items = [
        s
        for s in charger()
        if s.get(champ) is not None
        and (not famille or s["famille"] == famille)
    ]

    return sorted(
        items,
        key=lambda s: s[champ],
        reverse=True,
    )


def phrase(s: dict) -> str:
    tds = (
        f", durabilité {s['tds']:.0f}/100 ({s['classe_tds']})"
        if s.get("tds") is not None
        else ""
    )

    horizon = f" ({s['horizon']})" if s.get("horizon") else ""

    return (
        f"{s['nom']} ({s['famille']}) : {s['statut']}, "
        f"croissance {s['croissance_3m_pct']:+.0f} % sur 3 mois, "
        f"note {s['note_moyenne']}/5{tds}, "
        f"durée {s['duree_estimee']}{horizon}, "
        f"indice de chiffre d'affaires "
        f"{s['indice_potentiel_ca']}/100, "
        f"verdict : {s['verdict']}."
    )


# ---------- MODÈLES ----------

class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        examples=["Quelle est la meilleure saveur ?"],
    )

    top_k: int = Field(
        config.TOP_K,
        ge=1,
        le=20,
        description="Nombre de passages (mode RAG)",
    )


class Source(BaseModel):
    chapter: str
    text: str
    score: float = Field(
        description="Similarité cosinus (1 = identique)"
    )


class AskResponse(BaseModel):
    question: str
    answer: str

    mode: str = Field(
        description="donnees (calcul exact), rag (LLM) ou hors_perimetre"
    )

    model: str
    sources: list[Source]
    donnees: list[dict] = []


# ---------- ROUTES EXACTES ----------

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    page = BASE_DIR / "dashboard.html"

    if not page.exists():
        raise HTTPException(
            404,
            "dashboard.html introuvable à côté de api.py."
        )

    return FileResponse(page)


@app.get("/classement", tags=["analyse"])
def classement(
    critere: str = "indice",
    famille: str | None = None,
    limit: int = 10,
):
    """Classement exact. critere : indice, croissance, tds, note.
    famille : gout ou parfum.
    """

    if critere not in CRITERES:
        raise HTTPException(
            400,
            f"critere = {', '.join(CRITERES)}"
        )

    if famille not in (None, "gout", "parfum"):
        raise HTTPException(
            400,
            "famille = gout ou parfum"
        )

    r = classer(famille, critere)[:limit]
    champ = CRITERES[critere][0]

    return {
        "critere": CRITERES[critere][1],
        "avertissement": AVERTISSEMENT,
        "classement": [
            {
                "rang": i + 1,
                "nom": s["nom"],
                "famille": s["famille"],
                champ: s[champ],
                "duree_estimee": s.get("duree_estimee"),
            }
            for i, s in enumerate(r)
        ],
    }


@app.get("/tendance/{nom}", tags=["analyse"])
def tendance(nom: str):
    """Fiche exacte d'une saveur ou d'un parfum."""

    s = trouver(nom)

    return {
        **s,
        "synthese": phrase(s),
    }


@app.get("/comparer", tags=["analyse"])
def comparer(a: str, b: str):
    """Compare deux ingrédients critère par critère."""

    sa = trouver(a)
    sb = trouver(b)

    champs = {
        c: (sa.get(f), sb.get(f))
        for c, (f, _) in CRITERES.items()
    }

    gagnant = (
        sa["nom"]
        if sa["indice_potentiel_ca"] >= sb["indice_potentiel_ca"]
        else sb["nom"]
    )

    return {
        "a": sa["nom"],
        "b": sb["nom"],
        "criteres": champs,
        "meilleur_potentiel_ca": gagnant,
        "avertissement": AVERTISSEMENT,
    }


# ---------- RAG ----------

def retrieve(question: str, top_k: int) -> list[Source]:
    collection = rag.get_collection()

    if collection.count() == 0:
        raise HTTPException(
            503,
            "La base est vide : lance d'abord `python ingest.py`."
        )

    try:
        emb = rag.embed_query(question)
    except Exception as exc:
        raise HTTPException(
            502,
            f"Erreur Ollama (embeddings) : {exc}"
        ) from exc

    res = collection.query(
        query_embeddings=[emb],
        n_results=min(top_k, collection.count()),
    )

    return [
        Source(
            chapter=m["chapter"],
            text=d,
            score=round(1 - dist, 4),
        )
        for d, m, dist in zip(
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
        )
    ]


@app.get("/health", tags=["système"])
def health():
    return {
        "chunks": rag.get_collection().count(),
        "llm_model": config.LLM_MODEL,
        "embed_model": config.EMBED_MODEL,
        "saveurs": len(charger()),
        "min_score": MIN_SCORE,
    }


@app.post("/search", response_model=list[Source], tags=["tendances"])
def search(req: AskRequest):
    """Passages retrouvés seulement (sans LLM), pour déboguer."""

    return retrieve(req.question, req.top_k)


# ---------- AIGUILLAGE ----------

def repondre_par_regles(question: str) -> AskResponse | None:
    q = " " + norm(question) + " "

    noms = [
        s
        for s in charger()
        if f" {norm(s['nom']).strip()} " in q
    ]

    def rep(texte, items):
        return AskResponse(
            question=question,
            answer=f"{texte} {AVERTISSEMENT}",
            mode="donnees",
            model="règles (sans LLM)",
            sources=[],
            donnees=items,
        )

    if len(noms) == 2:
        a, b = noms

        mieux = (
            a
            if a["indice_potentiel_ca"] >= b["indice_potentiel_ca"]
            else b
        )

        return rep(
            f"{phrase(a)} {phrase(b)} "
            f"Meilleur potentiel de chiffre d'affaires : {mieux['nom']}.",
            [a, b],
        )

    if len(noms) == 1 and not re.search(
        r" (meilleur|meilleure|classement|plus) ",
        q,
    ):
        return rep(phrase(noms[0]), [noms[0]])

    famille = (
        "parfum"
        if " parfum" in q
        else "gout"
        if re.search(r" (saveur|gout|aliment)", q)
        else None
    )

    if re.search(r" (note|avis|apprecie|aime) ", q):
        critere = "note"
        quoi = "ayant la meilleure note"

    elif re.search(r" (durable|dure|durer|durabilite|longtemps) ", q):
        critere = "tds"
        quoi = "la plus durable (score de durabilité)"

    elif re.search(r" (vite|rapide|croit|croissance|monte|progresse) ", q):
        critere = "croissance"
        quoi = "à la plus forte croissance sur 3 mois"

    elif re.search(
        r" (meilleur|meilleure|priorite|prioriser|plus de chiffre|rapporte|rentable) ",
        q,
    ):
        if famille == "parfum":
            critere = "tds"
            quoi = "à privilégier (score de durabilité le plus élevé)"
        else:
            critere = "indice"
            quoi = "au plus fort potentiel de chiffre d'affaires"

    else:
        return None

    r = classer(famille, critere)

    if not r:
        return None

    mot = {
        "parfum": "Le parfum",
        "gout": "La saveur",
    }.get(famille, "L'ingrédient")

    top = r[:3]

    texte = (
        f"{mot} {quoi} : {top[0]['nom']}. "
        f"{phrase(top[0])} "
        f"Suivent : "
        + ", ".join(s["nom"] for s in top[1:])
        + "."
    )

    return rep(texte, top)


@app.post("/ask", response_model=AskResponse, tags=["tendances"])
def ask(req: AskRequest):
    """Question libre : règles exactes, puis RAG + LLM."""

    direct = repondre_par_regles(req.question)

    if direct:
        return direct

    sources = retrieve(req.question, req.top_k)

    if not sources or sources[0].score < MIN_SCORE:
        return AskResponse(
            question=req.question,
            mode="hors_perimetre",
            model=config.LLM_MODEL,
            sources=sources,
            answer=(
                "Je ne trouve pas de réponse dans les données "
                "de tendances saveurs et parfums."
            ),
        )

    context = "\n\n---\n\n".join(
        f"[{s.chapter}]\n{s.text}"
        for s in sources
    )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": (
                f"Extraits du document :\n\n{context}\n\n"
                f"Question : {req.question}"
            ),
        },
    ]

    try:
        answer = rag.chat(messages)
    except Exception as exc:
        raise HTTPException(
            502,
            f"Erreur Ollama : {exc}"
        ) from exc

    return AskResponse(
        question=req.question,
        answer=answer.strip(),
        mode="rag",
        model=config.LLM_MODEL,
        sources=sources,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
