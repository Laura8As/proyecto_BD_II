# Consultas sobre la base final
# corre las preguntas de prueba con k = 3, 5 y 10


import os
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from pgvector.psycopg import register_vector

carpeta = Path(__file__).resolve().parent.parent
datos = carpeta / "datos"
resultados = carpeta / "resultados"
resultados.mkdir(exist_ok=True)

conexion = (f"host={os.getenv('PGHOST', 'localhost')} port={os.getenv('PGPORT', '5433')} "
            f"dbname={os.getenv('PGDATABASE', 'vectordb')} user={os.getenv('PGUSER', 'admin')} "
            f"password={os.getenv('PGPASSWORD', 'admin')}")

tabla = "fragmentos_data"

# Arreglo preguntas de datos/consultas.csv 
usar = [11]

preguntas = pd.read_csv(datos / "consultas.csv", encoding="utf-8-sig")
archivo = datos / "embeddings_consultas_e5.npy"
if not archivo.exists():
    raise SystemExit("no estan los vectores de las preguntas")
vectores_q = np.load(archivo)

# preguntas elegidas
filas_usar = [n - 1 for n in usar]
preguntas = preguntas.iloc[filas_usar].reset_index(drop=True)
vectores_q = vectores_q[filas_usar]

con = psycopg.connect(conexion, autocommit=True)
register_vector(con)
con.execute("SET hnsw.ef_search = 100")

consulta = (f"SELECT 1 - (vector <=> %(q)s), documento, pagina, contenido "
            f"FROM {tabla} ORDER BY vector <=> %(q)s LIMIT %(k)s")

total = con.execute(f"SELECT COUNT(*) FROM {tabla}").fetchone()[0]
print(f"\nbase con {total} fragmentos, probando {len(preguntas)} preguntas\n")

guardar = []

for i, p in preguntas.iterrows():
    print(f"{i + 1}. {p.pregunta}")
    for k in [3, 5, 10]:
        filas = con.execute(consulta, {"q": vectores_q[i], "k": k}).fetchall()
        if k == 3:
            for sim, doc, pag, txt in filas:
                # el texto completo, partido en lineas para que se lea bien
                print(textwrap.fill(txt, width=110, initial_indent=f"   {sim:.4f}  ",
                                    subsequent_indent=" " * 11))
                print()
        if k == 10:
            for pos, (sim, doc, pag, txt) in enumerate(filas, 1):
                guardar.append({"pregunta": p.pregunta, "posicion": pos, "similitud": round(sim, 4),
                                "documento": doc, "pagina": pag, "contenido": txt})

pd.DataFrame(guardar).to_csv(resultados / "consultas_resultados.csv", index=False, encoding="utf-8-sig")

con.close()
