"""Recolector de historial de un usuario de Bluesky (API publica, sin llave).

Uso:
    python src/recolector_bluesky.py pfrazee.com
    python src/recolector_bluesky.py pfrazee.com --maximo 500

Escribe data/<handle>.jsonl con un mensaje por linea:
    {"fuente": "bluesky", "usuario": ..., "fecha": ISO, "texto": ..., "id": ...}
El mismo formato que recolector_pullpush.py, para que el analisis
no sepa ni le importe de que red vino cada mensaje.
"""
import argparse
import json
import os
import time

import requests

BASE = "https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed"


def recolectar(handle: str, maximo: int) -> list[dict]:
    mensajes = []
    cursor = None
    while len(mensajes) < maximo:
        params = {"actor": handle, "limit": 100, "filter": "posts_no_replies"}
        if cursor:
            params["cursor"] = cursor
        r = requests.get(BASE, params=params, timeout=30)
        r.raise_for_status()
        datos = r.json()
        feed = datos.get("feed", [])
        if not feed:
            break
        for item in feed:
            post = item["post"]
            # El feed trae reposts de otros: solo mensajes propios.
            if post["author"]["handle"] != handle:
                continue
            record = post.get("record", {})
            texto = record.get("text", "").strip()
            if not texto:
                continue
            mensajes.append({
                "fuente": "bluesky",
                "usuario": handle,
                "fecha": record.get("createdAt"),
                "texto": texto,
                "id": post["uri"],
            })
        cursor = datos.get("cursor")
        print(f"  {len(mensajes)} mensajes...")
        if not cursor:
            break
        time.sleep(0.5)
    return mensajes[:maximo]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("handle", help="handle de Bluesky, ej. pfrazee.com")
    ap.add_argument("--maximo", type=int, default=1000)
    args = ap.parse_args()

    mensajes = recolectar(args.handle, args.maximo)
    os.makedirs("data", exist_ok=True)
    salida = f"data/{args.handle}.jsonl"
    with open(salida, "w", encoding="utf-8") as f:
        for m in mensajes:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    if mensajes:
        fechas = sorted(m["fecha"] for m in mensajes if m["fecha"])
        print(f"{len(mensajes)} mensajes de {args.handle} "
              f"({fechas[0][:10]} a {fechas[-1][:10]}) -> {salida}")
    else:
        print("Sin mensajes. Revisa el handle.")


if __name__ == "__main__":
    main()
