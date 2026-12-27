"""Fase 3 de Moodline: que temas disparan que emociones en una persona.

Clustering de los mensajes de un usuario con embeddings multilingues
(el mismo modelo de Quien dice que), KMeans, y cruce de cada tema con
la distribucion emocional promedio de sus mensajes.

Uso:
    python src/temas.py data/GallowBoob.emociones.jsonl
    python src/temas.py data/GallowBoob.emociones.jsonl --k 8

Escribe data/<usuario>.temas.csv y lo imprime en consola.
"""
import argparse
import json
import re
from collections import Counter

EMOCIONES = ["alegría", "enojo", "tristeza", "miedo", "neutral"]
PALABRAS_VACIAS = set("""
the a an and or of to in is it i you he she we they my your his her our
this that with for on at as be are was were have has had do does did
but not so if then than too very can will just don should now im ive
id youre thats whats dont cant wont isnt arent wasnt werent havent
hasnt hadnt doesnt didnt wouldnt shouldnt couldnt let lets get got
one two also back out up down over under again more most other some
any no nor only own same s t don should now ll re ve m d ma ain
""".split())


def palabras_clave(textos, n=6):
    conteo = Counter()
    for t in textos:
        for w in re.findall(r"[a-záéíóúñ']{3,}", t.lower()):
            if w not in PALABRAS_VACIAS:
                conteo[w] += 1
    return [w for w, _ in conteo.most_common(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("entrada", help="JSONL de clasificar.py")
    ap.add_argument("--k", type=int, default=6)
    args = ap.parse_args()

    mensajes = []
    with open(args.entrada, encoding="utf-8") as f:
        for linea in f:
            if linea.strip():
                mensajes.append(json.loads(linea))
    mensajes = [m for m in mensajes if m.get("emociones") and len(m["texto"]) > 15]
    usuario = mensajes[0]["usuario"]
    print(f"{len(mensajes)} mensajes de {usuario}, k={args.k}")

    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    modelo = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    vectores = modelo.encode([m["texto"] for m in mensajes],
                             show_progress_bar=True, normalize_embeddings=True)
    km = KMeans(n_clusters=args.k, n_init=10, random_state=42)
    etiquetas = km.fit_predict(vectores)
    if len(set(etiquetas)) > 1:
        print(f"silhouette: {silhouette_score(vectores, etiquetas):.3f}")

    filas = []
    for tema in range(args.k):
        ms = [m for m, e in zip(mensajes, etiquetas) if e == tema]
        if not ms:
            continue
        fila = {"tema": tema, "n": len(ms),
                "palabras": " ".join(palabras_clave([m["texto"] for m in ms]))}
        for e in EMOCIONES:
            fila[e] = sum(m["emociones"][e] for m in ms) / len(ms)
        fila["dominante"] = max(EMOCIONES, key=lambda e: fila[e])
        # mensaje representativo: el de mayor probabilidad de la dominante
        fila["ejemplo"] = max(ms, key=lambda m: m["emociones"][fila["dominante"]])["texto"][:120]
        filas.append(fila)

    filas.sort(key=lambda f: -f["n"])
    base = args.entrada.replace(".emociones.jsonl", "")
    salida = f"{base}.temas.csv"
    with open(salida, "w", encoding="utf-8") as f:
        f.write("tema,n,palabras," + ",".join(EMOCIONES) + ",dominante,ejemplo\n")
        for fila in filas:
            ejemplo = fila["ejemplo"].replace('"', "'").replace("\n", " ")
            f.write(f"{fila['tema']},{fila['n']},{fila['palabras']},"
                    + ",".join(f"{fila[e]:.4f}" for e in EMOCIONES)
                    + f",{fila['dominante']},\"{ejemplo}\"\n")
    print(f"-> {salida}\n")
    for fila in filas:
        print(f"Tema {fila['tema']} (n={fila['n']}, {fila['dominante']}): "
              f"{fila['palabras']}")
        print(f"  " + "  ".join(f"{e} {fila[e]:.2f}" for e in EMOCIONES))
        print(f"  ej: {fila['ejemplo']}")


if __name__ == "__main__":
    main()
