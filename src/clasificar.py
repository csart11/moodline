"""Fase 2 de Moodline: emociones por mensaje con el BERT de Cesar.

Lee un JSONL de recolector (bluesky o pullpush) y escribe otro con
la distribucion de 5 emociones agregada a cada mensaje.

Uso:
    python src/clasificar.py data/bsky.app.jsonl --modelo best_model.pt
    python src/clasificar.py data/kn0thing.jsonl --modelo best_model.pt

Salida: data/bsky.app.emociones.jsonl (mismo formato + "emociones"
con probabilidades y "emocion" con la clase ganadora).
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emociones import DetectorEmociones


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("entrada", help="JSONL del recolector")
    ap.add_argument("--modelo", default="best_model.pt",
                    help="ruta a best_model.pt")
    ap.add_argument("--lote", type=int, default=64)
    args = ap.parse_args()

    mensajes = []
    with open(args.entrada, encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if linea:
                mensajes.append(json.loads(linea))
    print(f"{len(mensajes)} mensajes de {args.entrada}")

    detector = DetectorEmociones(args.modelo)
    textos = [m["texto"] for m in mensajes]
    resultados = detector.clasificar_lote(textos, tam_lote=args.lote, progreso=True) \
        if hasattr(detector, "clasificar_lote") else \
        [detector.clasificar(t) for t in textos]

    salida = args.entrada.replace(".jsonl", ".emociones.jsonl")
    conteo = Counter()
    with open(salida, "w", encoding="utf-8") as f:
        for m, r in zip(mensajes, resultados):
            m = dict(m)
            m["emocion"] = r["emocion"]
            m["emociones"] = r["probabilidades"]
            conteo[r["emocion"]] += 1
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    print(f"-> {salida}")
    for emocion, n in conteo.most_common():
        print(f"  {emocion}: {n} ({n / len(mensajes):.1%})")


if __name__ == "__main__":
    main()
