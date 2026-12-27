"""Fase 3 de Moodline: trayectoria emocional por ventana de tiempo.

Lee un JSONL de clasificar.py (*.emociones.jsonl), agrega las
probabilidades por semana o mes, detecta rachas y genera la figura.

Uso:
    python src/trayectoria.py data/GallowBoob.emociones.jsonl
    python src/trayectoria.py data/GallowBoob.emociones.jsonl --ventana mes

Escribe data/<usuario>.trayectoria.csv y data/<usuario>.trayectoria.png
"""
import argparse
import json
import os
from collections import defaultdict
from datetime import datetime

EMOCIONES = ["alegría", "enojo", "tristeza", "miedo", "neutral"]


def clave_ventana(fecha_iso: str, ventana: str) -> str:
    f = datetime.fromisoformat(fecha_iso.replace("Z", "+00:00"))
    if ventana == "mes":
        return f.strftime("%Y-%m")
    iso = f.isocalendar()
    return f"{iso[0]}-S{iso[1]:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("entrada", help="JSONL de clasificar.py")
    ap.add_argument("--ventana", choices=["semana", "mes"], default="semana")
    args = ap.parse_args()

    mensajes = []
    with open(args.entrada, encoding="utf-8") as f:
        for linea in f:
            if linea.strip():
                mensajes.append(json.loads(linea))
    mensajes = [m for m in mensajes if m.get("fecha") and m.get("emociones")]
    mensajes.sort(key=lambda m: m["fecha"])
    usuario = mensajes[0]["usuario"]
    print(f"{len(mensajes)} mensajes de {usuario} "
          f"({mensajes[0]['fecha'][:10]} a {mensajes[-1]['fecha'][:10]})")

    grupos = defaultdict(list)
    for m in mensajes:
        grupos[clave_ventana(m["fecha"], args.ventana)].append(m)

    filas = []
    for clave in sorted(grupos):
        ms = grupos[clave]
        fila = {"ventana": clave, "n": len(ms)}
        for e in EMOCIONES:
            fila[e] = sum(m["emociones"][e] for m in ms) / len(ms)
        fila["dominante"] = max(EMOCIONES, key=lambda e: fila[e])
        filas.append(fila)

    base = args.entrada.replace(".emociones.jsonl", "")
    salida_csv = f"{base}.trayectoria.csv"
    with open(salida_csv, "w", encoding="utf-8") as f:
        f.write("ventana,n," + ",".join(EMOCIONES) + ",dominante\n")
        for fila in filas:
            f.write(f"{fila['ventana']},{fila['n']},"
                    + ",".join(f"{fila[e]:.4f}" for e in EMOCIONES)
                    + f",{fila['dominante']}\n")
    print(f"-> {salida_csv} ({len(filas)} ventanas)")

    # Rachas: ventanas seguidas con la misma emocion dominante
    rachas = []
    actual = [filas[0]]
    for fila in filas[1:]:
        if fila["dominante"] == actual[-1]["dominante"]:
            actual.append(fila)
        else:
            rachas.append(actual)
            actual = [fila]
    rachas.append(actual)
    for r in rachas:
        if len(r) >= 3:
            print(f"  racha {r[0]['dominante']}: {r[0]['ventana']} a "
                  f"{r[-1]['ventana']} ({len(r)} ventanas)")

    # Figura
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [f["ventana"] for f in filas]
    fig, ax = plt.subplots(figsize=(12, 5))
    for e in EMOCIONES:
        ax.plot(x, [f[e] for f in filas], marker="o", ms=3, label=e)
    ax.set_title(f"Trayectoria emocional de {usuario} "
                 f"(promedio de probabilidades por {args.ventana})")
    ax.set_ylabel("probabilidad promedio")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
    fig.tight_layout()
    salida_png = f"{base}.trayectoria.png"
    fig.savefig(salida_png, dpi=150)
    print(f"-> {salida_png}")


if __name__ == "__main__":
    main()
