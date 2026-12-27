"""Recolector de historial de un usuario de Reddit via PullPush (archivo).

Reddit cerro su API publica (sin solicitudes nuevas desde el 31-oct-2026,
cierre total marzo 2027) y los endpoints .json sin autenticacion.
PullPush es el archivo historico que heredo a Pushshift: responde sin
llave para uso moderado, pero va atrasado (~74 dias a dic-2026) y
limita por IP. Si responde 429, espera y reintenta con pausa mayor.

Uso:
    python src/recolector_pullpush.py spez
    python src/recolector_pullpush.py spez --maximo 500

Escribe data/<usuario>.jsonl en el mismo formato que el de Bluesky.
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

import requests

BASE = "https://api.pullpush.io/reddit/search/comment/"


def recolectar(usuario: str, maximo: int) -> list[dict]:
    mensajes = []
    antes = None  # epoch: paginar hacia atras en el tiempo
    while len(mensajes) < maximo:
        params = {"author": usuario, "size": 100, "sort": "desc",
                  "sort_type": "created_utc"}
        if antes:
            params["before"] = antes
        try:
            r = requests.get(BASE, params=params, timeout=60,
                             headers={"User-Agent": "moodline/0.1 (proyecto personal)"})
        except requests.exceptions.RequestException as e:
            # PullPush se cuelga seguido: reintentar la misma pagina.
            print(f"  error de red ({type(e).__name__}), reintentando en 10 s...")
            time.sleep(10)
            continue
        if r.status_code == 429:
            print("  429: limite de PullPush, esperando 30 s...")
            time.sleep(30)
            continue
        r.raise_for_status()
        datos = r.json().get("data", [])
        if not datos:
            break
        for c in datos:
            texto = (c.get("body") or "").strip()
            if not texto or texto in ("[deleted]", "[removed]"):
                continue
            fecha = datetime.fromtimestamp(
                c["created_utc"], tz=timezone.utc).isoformat()
            mensajes.append({
                "fuente": "reddit",
                "usuario": usuario,
                "fecha": fecha,
                "texto": texto,
                "id": c.get("id"),
                "subreddit": c.get("subreddit"),
            })
        antes = datos[-1]["created_utc"]
        print(f"  {len(mensajes)} mensajes...")
        time.sleep(2)
    return mensajes[:maximo]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("usuario", help="usuario de Reddit, sin u/")
    ap.add_argument("--maximo", type=int, default=1000)
    args = ap.parse_args()

    mensajes = recolectar(args.usuario, args.maximo)
    os.makedirs("data", exist_ok=True)
    salida = f"data/{args.usuario}.jsonl"
    with open(salida, "w", encoding="utf-8") as f:
        for m in mensajes:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    if mensajes:
        fechas = sorted(m["fecha"] for m in mensajes)
        print(f"{len(mensajes)} mensajes de {args.usuario} "
              f"({fechas[0][:10]} a {fechas[-1][:10]}) -> {salida}")
    else:
        print("Sin mensajes. Revisa el usuario o el limite de PullPush.")


if __name__ == "__main__":
    main()
