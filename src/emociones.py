"""Detector de emociones en texto con el BERT fine-tuned de César.

Módulo importable y reutilizable, en el mismo espíritu que ``reconocedor.py``
del proyecto de reconocimiento facial: una clase, métodos claros y una CLI.

La arquitectura es EXACTAMENTE la de ``model.py`` del repo
``emotions-in-a-chat`` (``bert-base-cased`` + Dropout(0.3) + Linear(hidden, 5),
``pooler_output``, MAX_LEN=32), para que ``best_model.pt`` cargue tal cual.

A diferencia del ``classify_sentiment`` original, que devolvía solo
``(índice, confianza)`` con la etiqueta comentada, aquí cada clasificación
devuelve la etiqueta y las probabilidades completas de las 5 clases. Eso es
lo que permite construir distribuciones por persona (el bloque de emociones
del perfil en el proyecto Twitch por persona).

Ejemplos de uso
---------------
>>> from emociones import DetectorEmociones
>>> detector = DetectorEmociones("best_model.pt")
>>> detector.clasificar("this is the best stream ever, lets gooo")
{'emocion': 'alegría', 'indice': 0, 'confianza': 0.87,
 'probabilidades': {'alegría': 0.87, 'enojo': 0.02, 'tristeza': 0.03,
                    'miedo': 0.01, 'neutral': 0.07}}

>>> detector.distribucion(["lol gg", "this game is trash", "ok"])
{'proporciones': {'alegría': ..., 'enojo': ..., ...},
 'conteos': {'alegría': 1, 'enojo': 1, ...}, 'n': 3}

>>> por_persona = detector.distribucion_por_persona("chat_xqc.jsonl",
...                                                 min_mensajes=20)
>>> por_persona["not_hawks"]["emocion_dominante"]
'neutral'

Desde la terminal::

    python emociones.py "i love this so much"
    python emociones.py --chat chat_xqc.jsonl --min-mensajes 20

Requisitos: torch y transformers (solo se importan cuando de verdad se carga
el modelo, así que el módulo se puede importar y probar sin ellos).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

# ---------------------------------------------------------------------------
# Constantes: idénticas a model.py del repo emotions-in-a-chat
# ---------------------------------------------------------------------------

N_CLASSES = 5
MAX_LEN = 32
MODELO_BASE = "bert-base-cased"

# Índice -> etiqueta, tal como estaba definido en el código original.
ETIQUETAS = {
    0: "alegría",
    1: "enojo",
    2: "tristeza",
    3: "miedo",
    4: "neutral",
}


def _crear_arquitectura():
    """Construye la arquitectura exacta de model.py (requiere torch).

    Se define aquí dentro, y no a nivel de módulo, para que ``import
    emociones`` funcione aunque torch no esté instalado; torch solo se
    necesita al cargar el modelo de verdad.
    """
    import torch.nn as nn
    from transformers import BertModel

    class BERTSentimentClassifier(nn.Module):
        """Misma arquitectura que en emotions-in-a-chat/model.py.

        BertModel(bert-base-cased) -> pooler_output -> Dropout(0.3)
        -> Linear(hidden, 5). No cambiar nombres ni orden: best_model.pt
        se carga por nombre de parámetro.
        """

        def __init__(self, n_classes=N_CLASSES):
            super().__init__()
            self.bert = BertModel.from_pretrained(MODELO_BASE)
            self.drop = nn.Dropout(p=0.3)
            self.linear = nn.Linear(self.bert.config.hidden_size, n_classes)

        def forward(self, input_ids, attention_mask):
            salida = self.bert(input_ids=input_ids,
                               attention_mask=attention_mask)
            pooled = salida.pooler_output
            return self.linear(self.drop(pooled))

    return BERTSentimentClassifier


class DetectorEmociones:
    """Clasifica emociones con el BERT fine-tuned (5 clases).

    Parámetros
    ----------
    ruta_pesos : str
        Ruta a ``best_model.pt`` (el state_dict entrenado).
    device : str, opcional
        ``"cuda"`` o ``"cpu"``. Si es None se usa cuda cuando hay GPU.
    modelo, tokenizer : opcional
        Inyección para pruebas: si se pasan, no se carga nada de disco.
        ``modelo`` puede ser el nn.Module ya cargado (con su tokenizer) o
        cualquier objeto con ``predict_proba(textos)`` que devuelva una
        lista de listas de probabilidades, una por texto.
    etiquetas : dict, opcional
        Mapa índice -> etiqueta. Por defecto, el del repo original.
    max_len : int
        Longitud máxima de tokenización (32 en el entrenamiento original).

    La carga del modelo es perezosa: ocurre en la primera clasificación,
    no al construir el objeto. Así crear el detector es barato y el error
    de "no encuentro los pesos" aparece donde se usa.
    """

    def __init__(self, ruta_pesos="best_model.pt", device=None,
                 modelo=None, tokenizer=None, etiquetas=None,
                 max_len=MAX_LEN):
        self.ruta_pesos = ruta_pesos
        self.device = device
        self.modelo = modelo
        self.tokenizer = tokenizer
        self.etiquetas = dict(etiquetas) if etiquetas else dict(ETIQUETAS)
        self.max_len = max_len
        self._torch = None

    # ------------------------------------------------------------------
    # Carga del modelo
    # ------------------------------------------------------------------

    def _asegurar_modelo(self):
        """Carga modelo y tokenizer si aún no están cargados."""
        if self.modelo is not None:
            return
        try:
            import torch
            from transformers import BertTokenizer
        except ImportError as e:  # pragma: no cover - depende del entorno
            raise ImportError(
                "Se necesitan torch y transformers para cargar el modelo: "
                "pip install torch transformers"
            ) from e

        if not os.path.exists(self.ruta_pesos):
            raise FileNotFoundError(
                f"No encuentro los pesos en {self.ruta_pesos!r}. "
                "Pasa la ruta correcta: DetectorEmociones('ruta/best_model.pt')"
            )

        self._torch = torch
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        arquitectura = _crear_arquitectura()
        modelo = arquitectura(n_classes=len(self.etiquetas))

        estado = torch.load(self.ruta_pesos, map_location=self.device)
        # Por si el .pt guarda un dict envolvente en vez del state_dict puro.
        if isinstance(estado, dict):
            for clave in ("state_dict", "model_state_dict", "modelo"):
                if clave in estado and isinstance(estado[clave], dict):
                    estado = estado[clave]
                    break

        # strict=False a propósito: al guardar/cargar pueden aparecer claves
        # cls.* (las cabezas de preentrenamiento de BERT, cls.predictions y
        # cls.seq_relationship) que este clasificador no usa. Son las que
        # PyTorch marca como UNEXPECTED y son inofensivas. Lo que sí sería
        # un problema es que falten pesos del clasificador (missing), así
        # que eso se reporta en voz alta.
        resultado = modelo.load_state_dict(estado, strict=False)
        faltantes = [k for k in resultado.missing_keys
                     if not k.startswith("cls.")]
        if faltantes:
            raise RuntimeError(
                "A best_model.pt le faltan pesos del clasificador: "
                + ", ".join(faltantes)
                + ". Revisa que sea el archivo correcto."
            )

        modelo.to(self.device)
        modelo.eval()
        self.modelo = modelo
        if self.tokenizer is None:
            self.tokenizer = BertTokenizer.from_pretrained(MODELO_BASE)

    # ------------------------------------------------------------------
    # Inferencia
    # ------------------------------------------------------------------

    def _probabilidades_lote(self, textos):
        """Devuelve lista de listas de probabilidades, una por texto."""
        self._asegurar_modelo()

        # Ruta de prueba / modelo inyectado con interfaz simple.
        if hasattr(self.modelo, "predict_proba"):
            return [list(map(float, fila))
                    for fila in self.modelo.predict_proba(textos)]

        torch = self._torch
        if torch is None:  # modelo inyectado ya cargado, sin pasar por disco
            import torch as _t
            torch = _t
            self._torch = torch
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.tokenizer is None:
            from transformers import BertTokenizer
            self.tokenizer = BertTokenizer.from_pretrained(MODELO_BASE)

        codificado = self.tokenizer(
            list(textos),
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        input_ids = codificado["input_ids"].to(self.device)
        attention_mask = codificado["attention_mask"].to(self.device)
        with torch.no_grad():
            logits = self.modelo(input_ids=input_ids,
                                 attention_mask=attention_mask)
            probs = torch.softmax(logits, dim=1)
        return probs.cpu().tolist()

    def _a_dict(self, probabilidades):
        indice = max(range(len(probabilidades)),
                     key=lambda i: probabilidades[i])
        return {
            "emocion": self.etiquetas[indice],
            "indice": indice,
            "confianza": float(probabilidades[indice]),
            "probabilidades": {
                self.etiquetas[i]: float(p)
                for i, p in enumerate(probabilidades)
            },
        }

    def clasificar(self, texto):
        """Clasifica un solo texto.

        Devuelve dict con ``emocion`` (etiqueta), ``indice``, ``confianza``
        (probabilidad de la clase ganadora) y ``probabilidades`` completas
        por etiqueta.
        """
        return self._a_dict(self._probabilidades_lote([texto])[0])

    def clasificar_lote(self, textos, tam_lote=256, progreso=False):
        """Clasifica muchos textos por lotes (eficiente en GPU).

        ``progreso`` puede ser True (imprime avance por lote) o una función
        que recibe (procesados, total). Con 43k mensajes y tam_lote=256 son
        unos 170 lotes; sin progreso esa etapa parece detenida, que es justo
        lo que pasó en la primera corrida del pipeline Twitch.
        """
        textos = list(textos)
        resultados = []
        for inicio in range(0, len(textos), tam_lote):
            lote = textos[inicio:inicio + tam_lote]
            for probs in self._probabilidades_lote(lote):
                resultados.append(self._a_dict(probs))
            hechos = inicio + len(lote)
            if callable(progreso):
                progreso(hechos, len(textos))
            elif progreso:
                print(f"\rEmociones: {hechos}/{len(textos)} mensajes",
                      end="", flush=True)
        if progreso and not callable(progreso):
            print()
        return resultados

    # ------------------------------------------------------------------
    # Distribuciones
    # ------------------------------------------------------------------

    def _resumen(self, resultados):
        """Proporciones medias + conteos a partir de clasificaciones."""
        n = len(resultados)
        proporciones = {etiqueta: 0.0 for etiqueta in self.etiquetas.values()}
        conteos = Counter()
        for r in resultados:
            for etiqueta, p in r["probabilidades"].items():
                proporciones[etiqueta] += p
            conteos[r["emocion"]] += 1
        if n:
            proporciones = {e: p / n for e, p in proporciones.items()}
        return {
            "proporciones": proporciones,
            "conteos": {e: conteos.get(e, 0)
                        for e in self.etiquetas.values()},
            "n": n,
            "emocion_dominante": (max(proporciones, key=proporciones.get)
                                  if n else None),
        }

    def distribucion(self, textos, tam_lote=256, progreso=False):
        """Distribución de emociones de una lista de textos.

        Devuelve ``proporciones`` (promedio de probabilidades por etiqueta;
        es la versión suave, la que sirve como bloque del perfil),
        ``conteos`` por clase dominante, ``n`` y ``emocion_dominante``.
        """
        resultados = self.clasificar_lote(textos, tam_lote=tam_lote,
                                          progreso=progreso)
        return self._resumen(resultados)

    def emocion_dominante(self, textos):
        """Atajo: la emoción dominante (por probabilidad media) de los textos."""
        return self.distribucion(textos)["emocion_dominante"]

    def distribucion_por_persona(self, registros, min_mensajes=1,
                                 tam_lote=256, progreso=False):
        """Distribución de emociones por persona.

        ``registros`` puede ser:
        - una lista de dicts con campos ``usuario`` y ``texto``
          (también acepta ``user``/``persona`` y ``text``/``mensaje``), o
        - la ruta a un archivo .jsonl con un dict así por línea
          (el formato de chat_xqc.jsonl: usuario/texto/ts).

        Devuelve dict ``usuario -> {n_mensajes, proporciones, conteos,
        emocion_dominante}``, solo para personas con al menos
        ``min_mensajes`` mensajes. Los nombres van tal cual, sin anonimizar:
        el punto del proyecto es identificar qué usuario tiene qué perfil.
        """
        if isinstance(registros, (str, os.PathLike)):
            with open(registros, encoding="utf-8") as f:
                registros = [json.loads(linea) for linea in f if linea.strip()]

        textos_por_persona = defaultdict(list)
        for registro in registros:
            usuario = (registro.get("usuario") or registro.get("user")
                       or registro.get("persona"))
            texto = (registro.get("texto") or registro.get("text")
                     or registro.get("mensaje") or "")
            if usuario is None:
                continue
            textos_por_persona[usuario].append(texto)

        personas = {u: t for u, t in textos_por_persona.items()
                    if len(t) >= min_mensajes}

        # Clasificar todo junto por lotes es mucho más rápido en GPU que
        # persona por persona; luego se reparte por usuario.
        todos = []
        duenos = []
        for usuario, textos in personas.items():
            todos.extend(textos)
            duenos.extend([usuario] * len(textos))
        resultados = self.clasificar_lote(todos, tam_lote=tam_lote,
                                          progreso=progreso)

        por_persona = defaultdict(list)
        for usuario, resultado in zip(duenos, resultados):
            por_persona[usuario].append(resultado)

        salida = {}
        for usuario, resultados_persona in por_persona.items():
            resumen = self._resumen(resultados_persona)
            salida[usuario] = {
                "n_mensajes": resumen["n"],
                "proporciones": resumen["proporciones"],
                "conteos": resumen["conteos"],
                "emocion_dominante": resumen["emocion_dominante"],
            }
        return salida


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _main(argv=None):
    parser = argparse.ArgumentParser(
        description="Clasifica emociones con el BERT de emotions-in-a-chat.")
    parser.add_argument("texto", nargs="*",
                        help="Texto a clasificar (entre comillas).")
    parser.add_argument("--pesos", default="best_model.pt",
                        help="Ruta a best_model.pt (default: best_model.pt).")
    parser.add_argument("--device", default=None,
                        help="'cuda' o 'cpu' (default: automático).")
    parser.add_argument("--chat", default=None,
                        help="Ruta a un .jsonl con usuario/texto por línea.")
    parser.add_argument("--min-mensajes", type=int, default=20,
                        help="Mínimo de mensajes por persona con --chat.")
    parser.add_argument("--tam-lote", type=int, default=256,
                        help="Tamaño de lote para inferencia.")
    args = parser.parse_args(argv)

    detector = DetectorEmociones(args.pesos, device=args.device)

    if args.chat:
        por_persona = detector.distribucion_por_persona(
            args.chat, min_mensajes=args.min_mensajes,
            tam_lote=args.tam_lote, progreso=True)
        etiquetas = list(ETIQUETAS.values())
        print(f"\n{'persona':<28} {'msgs':>6}  " +
              "  ".join(f"{e:>9}" for e in etiquetas) + "  dominante")
        for usuario, datos in sorted(por_persona.items(),
                                     key=lambda kv: -kv[1]["n_mensajes"]):
            props = datos["proporciones"]
            print(f"{usuario:<28} {datos['n_mensajes']:>6}  " +
                  "  ".join(f"{props[e]:>9.1%}" for e in etiquetas) +
                  f"  {datos['emocion_dominante']}")
        return 0

    if not args.texto:
        parser.error("pasa un texto entre comillas o usa --chat archivo.jsonl")

    resultado = detector.clasificar(" ".join(args.texto))
    print(f"{resultado['emocion']}  (confianza {resultado['confianza']:.1%})")
    for etiqueta, p in sorted(resultado["probabilidades"].items(),
                              key=lambda kv: -kv[1]):
        print(f"  {etiqueta:<10} {p:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
