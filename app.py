"""Dashboard de Moodline: busca un usuario y ve su trayectoria emocional.

Sin comparacion: una persona a la vez. Escribes el usuario, la red y
cuantos mensajes bajar; la app recolecta, clasifica con el BERT de
Cesar y grafica la trayectoria por mes.

Uso local:
    pip install gradio matplotlib requests torch transformers
    python app.py          (best_model.pt en la raiz)

En Hugging Face Spaces (ZeroGPU): subir app.py, src/, best_model.pt
y requirements.txt. El decorador @spaces.GPU solo existe alla; en
local se ignora.
"""
import os
import sys
from collections import defaultdict
from datetime import datetime

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from recolector_bluesky import recolectar as recolectar_bluesky
from recolector_pullpush import recolectar as recolectar_pullpush
from emociones import DetectorEmociones

try:
    import spaces
    gpu = spaces.GPU(duration=120)
except ImportError:
    def gpu(fn):
        return fn

EMOCIONES = ["alegría", "enojo", "tristeza", "miedo", "neutral"]
COLORES = {"alegría": "#f2c14e", "enojo": "#d64545", "tristeza": "#4a7fb5",
           "miedo": "#8e6cc8", "neutral": "#9a9a9a"}

_detector = None


def detector():
    global _detector
    if _detector is None:
        _detector = DetectorEmociones("best_model.pt")
    return _detector


@gpu
def analizar(usuario, red, cantidad):
    usuario = (usuario or "").strip().lstrip("@")
    if not usuario:
        return None, "Escribe un usuario."
    cantidad = int(cantidad)
    try:
        if red == "Bluesky":
            mensajes = recolectar_bluesky(usuario, cantidad)
        else:
            mensajes = recolectar_pullpush(usuario, cantidad)
    except Exception as e:
        return None, f"No pude recolectar de {red}: {e}"
    mensajes = [m for m in mensajes if m.get("fecha") and m.get("texto")]
    if not mensajes:
        return None, (f"Sin mensajes para {usuario} en {red}. "
                      "Revisa el nombre exacto.")
    mensajes.sort(key=lambda m: m["fecha"])

    resultados = detector().clasificar_lote(
        [m["texto"] for m in mensajes], tam_lote=64)
    for m, r in zip(mensajes, resultados):
        m["emociones"] = r["probabilidades"]

    grupos = defaultdict(list)
    for m in mensajes:
        f = datetime.fromisoformat(m["fecha"].replace("Z", "+00:00"))
        grupos[f.strftime("%Y-%m")].append(m)
    meses = sorted(grupos)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for e in EMOCIONES:
        valores = [sum(m["emociones"][e] for m in grupos[mes]) / len(grupos[mes])
                   for mes in meses]
        ax.plot(meses, valores, marker="o", ms=3, color=COLORES[e], label=e)
    ax.set_ylabel("probabilidad promedio")
    ax.set_title(f"Trayectoria emocional de {usuario} en {red}")
    ax.legend(ncol=5, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.22))
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
    fig.tight_layout()

    lineas = [f"**{usuario}** en {red} · {len(mensajes)} mensajes · "
              f"{mensajes[0]['fecha'][:10]} a {mensajes[-1]['fecha'][:10]}", ""]
    for e in EMOCIONES:
        prom = sum(m["emociones"][e] for m in mensajes) / len(mensajes)
        lineas.append(f"- {e}: {prom:.1%}")
    if red == "Reddit (PullPush)":
        lineas.append("\n_PullPush es archivo histórico: va atrasado y la "
                      "cobertura reciente es irregular._")
    return fig, "\n".join(lineas)


with gr.Blocks(title="Moodline", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Moodline\nBusca una persona y mira su trayectoria "
                "emocional en redes sociales, con un BERT fine-tuned "
                "(5 emociones). Perfil de texto público, no diagnóstico.")
    with gr.Row():
        usuario = gr.Textbox(label="Usuario",
                             placeholder="pfrazee.com o GallowBoob")
        red = gr.Radio(["Bluesky", "Reddit (PullPush)"], value="Bluesky",
                       label="Red")
        cantidad = gr.Slider(100, 2000, value=500, step=100,
                             label="Mensajes a bajar")
        boton = gr.Button("Analizar", variant="primary")
    grafica = gr.Plot(label="Trayectoria")
    texto = gr.Markdown()
    boton.click(analizar, inputs=[usuario, red, cantidad],
                outputs=[grafica, texto])
    usuario.submit(analizar, inputs=[usuario, red, cantidad],
                   outputs=[grafica, texto])

if __name__ == "__main__":
    demo.launch()
