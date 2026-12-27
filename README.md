# Moodline

Trayectoria emocional de una persona en redes sociales: se recolecta el
historial público de un usuario, un BERT fine-tuned clasifica la emoción
de cada mensaje y el dashboard muestra cómo cambia su distribución
emocional en el tiempo.

Proyecto hermano de
[Emotions in a Chat](https://github.com/csart11/emotions-in-a-chat)
(el clasificador) y de
[personalidades-twitch](https://github.com/csart11/personalidades-twitch)
(perfiles por persona). Ahí se agrupaban personas; aquí se sigue a una
sola persona en el tiempo.

## Cómo funciona

```
recolector (Bluesky / Reddit) → JSONL común → clasificar.py (BERT)
    → trayectoria.py (agregación mensual, rachas, figura)
    → temas.py (qué temas disparan qué emoción)
    → app.py (dashboard Gradio con buscador de usuario)
```

1. **Recolección multi-fuente.** Un recolector por red, mismo formato de
   salida (`fuente, usuario, fecha, texto, id`), para que el análisis no
   dependa de la red:
   - `src/recolector_bluesky.py` — API pública de Bluesky, sin llave,
     historial completo con paginación por cursor.
   - `src/recolector_pullpush.py` — Reddit vía
     [PullPush](https://pullpush.io), el archivo histórico que heredó a
     Pushshift. Reddit cerró su API pública (sin solicitudes nuevas
     desde el 31-oct-2026, cierre total en marzo de 2027), así que el
     archivo es la ruta viable para historiales largos. Va atrasado
     (~74 días a dic-2026) y limita por IP; el recolector reintenta ante
     timeouts y 429.
2. **Emociones por mensaje.** `src/clasificar.py` pasa el BERT
   fine-tuned de Emotions in a Chat (5 clases: alegría, enojo,
   tristeza, miedo, neutral; accuracy 0.705, F1 macro 0.696 en su test)
   y guarda la **distribución completa** de probabilidades por mensaje,
   no solo la clase ganadora. Agregar distribuciones es más honesto que
   agregar votos duros de un clasificador imperfecto.
3. **Trayectoria.** `src/trayectoria.py` agrega por semana o mes,
   detecta rachas de emoción dominante y genera la figura.
4. **Temas por emoción.** `src/temas.py` agrupa los mensajes de la
   persona con embeddings multilingües (MiniLM) + KMeans y cruza cada
   tema con su distribución emocional promedio: no solo "en marzo estaba
   triste", sino "cuando habla de X, enojo".
5. **Dashboard.** `app.py` (Gradio): escribes el usuario, eliges red y
   cantidad de mensajes, y recolecta, clasifica y grafica en vivo.

## Uso

```bash
pip install requests torch transformers gradio matplotlib \
    sentence-transformers scikit-learn

# Recolectar
python src/recolector_bluesky.py pfrazee.com --maximo 500
python src/recolector_pullpush.py GallowBoob --maximo 500

# Clasificar (best_model.pt de Emotions in a Chat en la raíz)
python src/clasificar.py data/GallowBoob.jsonl --modelo best_model.pt

# Trayectoria y temas
python src/trayectoria.py data/GallowBoob.emociones.jsonl --ventana mes
python src/temas.py data/GallowBoob.emociones.jsonl --k 6

# Dashboard
python app.py
```

Los datos recolectados viven en `data/` y no se versionan: son
historiales de personas, aunque públicas. Los pesos del modelo
(`*.pt`) tampoco.

## Lo que se ve en los ejemplos

- **bsky.app** (cuenta oficial): 60.5 % neutral, 35.5 % alegría, casi
  nada de enojo/tristeza/miedo. Una institución, no una persona.
- **GallowBoob** (Reddit): neutral 46 %, alegría 26 %, enojo 18 %.
  Su tema de agradecimientos es el único con alegría dominante
  (0.50); el de enlaces es el más neutral (0.43).
- **Poem_for_your_sprog** (Reddit, poemas en comentarios): trayectoria
  2021-2026 con neutral y alegría arriba y enojo abajo, pero el
  clustering de temas no separa contenido — todo es poesía con el mismo
  estilo — y el clasificador, entrenado en chat corto, sale parejo.
  Es el límite de dominio del proyecto, medido y dicho.
- **aoc.bsky.social** (Bluesky): rango emocional amplio, con el enojo
  subiendo de forma sostenida de 2025-07 a 2026-01.

## Limitaciones honestas

- El clasificador es de chat corto en inglés (accuracy 0.705 en su
  dominio). En poesía, texto largo o español, la señal se aplana.
  Usuarios en español quedan fuera hasta una versión con BETO.
- Ventanas con pocos mensajes producen picos extremos que son muestra
  chica, no cambios emocionales. La agregación mensual y mirar el `n`
  por ventana es parte de la lectura.
- PullPush es archivo no oficial: atrasado, cobertura irregular,
  límites por IP. Si muere, se reemplaza el recolector, no el proyecto.
- Esto es perfil de texto público, **no diagnóstico** de salud mental.

## Estado

Fases 1-4 funcionando en local (recolección, emociones, trayectoria +
temas, dashboard). Pendiente: demo pública en Hugging Face Spaces y
muestra manual de validación de dominio por red.
