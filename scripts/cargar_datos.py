# Carga de los datos en la tabla fragmentos_data
# lee los fragmentos y sus vectores (modelo intfloat/multilingual-e5-small)
# y los guarda en postgres
#
# antes hay que crear la tabla con crear_base.sql
# para correrlo: python scripts/cargar_datos.py
# despues: python scripts/consultar.py

import os
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from pgvector.psycopg import register_vector

carpeta = Path(__file__).resolve().parent.parent
datos = carpeta / "datos"

modelo = "intfloat/multilingual-e5-small"
vectores_fragmentos = datos / "embeddings_fragmentos_e5.npy"
vectores_preguntas = datos / "embeddings_consultas_e5.npy"

# por defecto se conecta al contenedor del proyecto (puerto 5433)
# en docker se cambia con las variables PGHOST, PGPORT, etc.
conexion = (f"host={os.getenv('PGHOST', 'localhost')} port={os.getenv('PGPORT', '5433')} "
            f"dbname={os.getenv('PGDATABASE', 'vectordb')} user={os.getenv('PGUSER', 'admin')} "
            f"password={os.getenv('PGPASSWORD', 'admin')}")

tabla = "fragmentos_data"


def cargar_vectores(fragmentos, preguntas):
    # si ya estan generados los uso, si no los genero con el modelo
    if vectores_fragmentos.exists() and vectores_preguntas.exists():
        return np.load(vectores_fragmentos)

    from sentence_transformers import SentenceTransformer
    print("generando vectores con", modelo, "...")
    m = SentenceTransformer(modelo)
    # los modelos e5 piden "passage: " delante de cada texto y "query: " delante de cada pregunta
    textos = ["passage: " + t for t in fragmentos["contenido"]]
    v = m.encode(textos, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
    vp = m.encode(["query: " + q for q in preguntas["pregunta"]],
                  normalize_embeddings=True).astype(np.float32)
    np.save(vectores_fragmentos, v)
    np.save(vectores_preguntas, vp)   # los usa consultar.py
    return v


fragmentos = pd.read_csv(datos / "fragmentos.csv", encoding="utf-8-sig")
preguntas = pd.read_csv(datos / "consultas.csv", encoding="utf-8-sig")
vectores = cargar_vectores(fragmentos, preguntas)

con = psycopg.connect(conexion, autocommit=True)
register_vector(con)

existe = con.execute("SELECT to_regclass(%s)", (tabla,)).fetchone()[0]
if existe is None:
    raise SystemExit("no existe la tabla " + tabla + ", primero corre crear_base.sql")

# se vacia por si ya tenia datos de antes
con.execute(f"TRUNCATE {tabla}")

with con.cursor() as cur:
    with cur.copy(f"COPY {tabla} (id, vector, contenido, documento, categoria, fuente, pagina) "
                  "FROM STDIN WITH (FORMAT BINARY)") as copia:
        copia.set_types(["int8", "vector", "text", "text", "text", "text", "int4"])
        for f, v in zip(fragmentos.itertuples(), vectores):
            copia.write_row([int(f.id), v, f.contenido, f.documento, f.categoria,
                             f.fuente, int(f.pagina)])

con.execute(f"ANALYZE {tabla}")
total = con.execute(f"SELECT COUNT(*) FROM {tabla}").fetchone()[0]
print("se cargaron", total, "fragmentos en", tabla)

con.close()
print("listo, ahora se puede correr consultar.py")
