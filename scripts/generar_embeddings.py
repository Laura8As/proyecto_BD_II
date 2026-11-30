"""
ACTIVIDAD 3 - Generación de embeddings  (Paso 2)

1. Lee datos/fragmentos.csv
2. Genera un vector por fragmento con all-MiniLM-L6-v2 (384 dimensiones)
3. Genera los vectores de las preguntas de prueba
4. Guarda los vectores en .npy (los usarán pgvector, Chroma y Qdrant)
5. Muestra ejemplos de embeddings (dimensión, primeros valores, norma)
6. Búsqueda EXACTA por coseno (método del notebook) = línea base de
   relevancia y de tiempo para comparar contra las bases de datos.

Salidas:
    datos/embeddings_fragmentos.npy
    datos/embeddings_consultas.npy
    datos/consultas.csv
    resultados/linea_base_resultados.csv   (top-10 exacto por pregunta)
    resultados/linea_base_resumen.csv      (relevancia y tiempos)
    resultados/log_embeddings.txt

Ejecutar:  python scripts/generar_embeddings.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "datos"
RESULTADOS = RAIZ / "resultados"
RESULTADOS.mkdir(exist_ok=True)

MODELO = "all-MiniLM-L6-v2"
VALORES_K = [3, 5, 10]
REPETICIONES = 10

# Preguntas de prueba y el documento del que debería salir la respuesta
NORMAS = "Normas Académicas de la UNAH"
CONSULTAS = [
    ("¿Qué pasa si repruebo una asignatura varias veces?", NORMAS),
    ("¿Cómo se calcula el índice académico?", NORMAS),
    ("¿Cómo solicito equivalencias de clases que cursé en otra universidad?", NORMAS),
    ("¿Qué requisitos necesito para graduarme?", NORMAS),
    ("¿Qué diferencia hay entre educación formal y educación no formal?",
     "Normas Académicas de la Educación Superior"),
    ("¿El voto en las elecciones estudiantiles es obligatorio y secreto?",
     "Reglamento Electoral Estudiantil de la UNAH"),
    ("¿Cómo presento una queja por acoso sexual?",
     "Reglamento contra el Acoso Sexual en la UNAH"),
    ("¿Qué sanciones recibe quien comete acoso sexual?",
     "Reglamento contra el Acoso Sexual en la UNAH"),
    ("¿Cuándo se le condona la deuda a un docente que recibió crédito educativo?",
     "Reglamento de Crédito Educativo"),
    ("¿Qué becas de investigación pueden obtener los estudiantes?",
     "Reglamento de Becas de Investigación de la UNAH"),
    ("¿Qué funciones tienen los institutos de investigación científica?",
     "Reglamento del Sistema de Investigación Científica y Tecnológica de la UNAH"),
    ("¿Qué servicios de orientación y bienestar ofrece la universidad a los estudiantes?",
     "Reglamento General de la Vicerrectoría de Orientación y Asuntos Estudiantiles"),
    ("¿Cuáles son las atribuciones del Consejo Universitario?",
     "Reglamento General de la Ley Orgánica de la UNAH"),
]


class Log:
    """Escribe en consola y en archivo a la vez."""
    def __init__(self, ruta):
        self.archivo = open(ruta, "w", encoding="utf-8")
        self.consola = sys.stdout

    def write(self, texto):
        self.consola.write(texto)
        self.archivo.write(texto)

    def flush(self):
        self.consola.flush()
        self.archivo.flush()


def titulo(t):
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def buscar_exacto(emb_consulta, emb_docs, k):
    """Búsqueda exacta por coseno contra TODOS los fragmentos (fuerza bruta).

    Igual que buscar_documentos_similares() del notebook. Como los vectores
    están normalizados (norma = 1), coseno = producto punto.
    """
    similitudes = emb_docs @ emb_consulta
    indices = np.argsort(similitudes)[::-1][:k]
    return indices, similitudes[indices]


def main():
    sys.stdout = Log(RESULTADOS / "log_embeddings.txt")

    # 1. Fragmentos ------------------------------------------------------
    titulo("1. Fragmentos")
    df = pd.read_csv(DATOS / "fragmentos.csv", encoding="utf-8-sig")
    print(f"Fragmentos leídos: {len(df)}")

    # 2. Modelo ----------------------------------------------------------
    titulo("2. Modelo de embeddings")
    t0 = time.perf_counter()
    modelo = SentenceTransformer(MODELO)
    print(f"Modelo: {MODELO}")
    dim = (modelo.get_embedding_dimension() if hasattr(modelo, "get_embedding_dimension")
           else modelo.get_sentence_embedding_dimension())
    print(f"Dimensión: {dim}")
    print(f"Longitud máxima de entrada: {modelo.max_seq_length} tokens")
    print(f"Tiempo de carga: {time.perf_counter() - t0:.2f} s")

    # 3. Embeddings de fragmentos ---------------------------------------
    titulo("3. Embeddings de fragmentos")
    t0 = time.perf_counter()
    emb = modelo.encode(df["contenido"].tolist(), batch_size=64,
                        show_progress_bar=True, normalize_embeddings=True)
    seg = time.perf_counter() - t0
    emb = emb.astype(np.float32)
    print(f"Forma de la matriz: {emb.shape}  (fragmentos x dimensiones)")
    print(f"Tipo de dato: {emb.dtype}  ({emb.itemsize} bytes por valor)")
    print(f"Tamaño en memoria: {emb.nbytes / 1024 / 1024:.2f} MB")
    print(f"Tiempo total: {seg:.2f} s  ({seg / len(df) * 1000:.2f} ms por fragmento)")

    # Fragmentos más largos que lo que el modelo lee
    tokens = [len(modelo.tokenizer.tokenize(t)) for t in df["contenido"]]
    truncados = sum(t > modelo.max_seq_length for t in tokens)
    print(f"Tokens por fragmento: mín {min(tokens)}, promedio {np.mean(tokens):.0f}, "
          f"máx {max(tokens)}")
    print(f"Fragmentos que superan {modelo.max_seq_length} tokens (se truncan): "
          f"{truncados} ({truncados / len(df) * 100:.1f}%)")

    # 4. Ejemplos ---------------------------------------------------------
    titulo("4. Ejemplos de embeddings")
    for i in [0, len(df) // 2, len(df) - 1]:
        v = emb[i]
        print(f"\nFragmento id={df.id[i]}  [{df.documento[i]}, pág. {df.pagina[i]}]")
        print(f"  Texto: {df.contenido[i][:120]}...")
        print(f"  Vector (primeros 8 de {len(v)}): {[round(float(x), 4) for x in v[:8]]}")
        print(f"  Mín {v.min():.4f}  Máx {v.max():.4f}  Norma {np.linalg.norm(v):.4f}")
    normas = np.linalg.norm(emb, axis=1)
    print(f"\nNorma de todos los vectores: mín {normas.min():.4f}, máx {normas.max():.4f}"
          f"  -> normalizados: {np.allclose(normas, 1, atol=1e-3)}")

    # 5. Embeddings de las preguntas -------------------------------------
    titulo("5. Embeddings de las preguntas de prueba")
    preguntas = [p for p, _ in CONSULTAS]
    emb_q = modelo.encode(preguntas, normalize_embeddings=True).astype(np.float32)
    print(f"Forma: {emb_q.shape}")
    cons = pd.DataFrame({"consulta_id": range(1, len(CONSULTAS) + 1),
                         "pregunta": preguntas,
                         "documento_esperado": [d for _, d in CONSULTAS]})
    cat_de_doc = dict(zip(df.documento, df.categoria))
    cons["categoria_esperada"] = cons.documento_esperado.map(cat_de_doc)

    # 6. Guardar ---------------------------------------------------------
    titulo("6. Archivos guardados")
    np.save(DATOS / "embeddings_fragmentos.npy", emb)
    np.save(DATOS / "embeddings_consultas.npy", emb_q)
    cons.to_csv(DATOS / "consultas.csv", index=False, encoding="utf-8-sig")
    for f in ["embeddings_fragmentos.npy", "embeddings_consultas.npy", "consultas.csv"]:
        print(f"  datos/{f}")

    # 7. Línea base: búsqueda exacta -------------------------------------
    titulo("7. Línea base: búsqueda exacta por coseno (sin base de datos)")
    filas, resumen = [], []
    for k in VALORES_K:
        tiempos, top1, prec = [], [], []
        for qi, (pregunta, esperado) in enumerate(CONSULTAS):
            for _ in range(REPETICIONES):
                t0 = time.perf_counter()
                idx, sims = buscar_exacto(emb_q[qi], emb, k)
                tiempos.append((time.perf_counter() - t0) * 1000)
            docs = df.documento.values[idx]
            top1.append(docs[0] == esperado)
            prec.append(np.mean(docs == esperado))
            if k == max(VALORES_K):
                for rank, (j, s) in enumerate(zip(idx, sims), 1):
                    filas.append({"consulta_id": qi + 1, "pregunta": pregunta,
                                  "documento_esperado": esperado, "rank": rank,
                                  "id": int(df.id[j]), "similitud": round(float(s), 4),
                                  "documento": df.documento[j],
                                  "correcto": df.documento[j] == esperado,
                                  "contenido": df.contenido[j][:200]})
        t = np.array(tiempos)
        resumen.append({"k": k, "mediciones": len(t),
                        "min_ms": round(t.min(), 4), "max_ms": round(t.max(), 4),
                        "promedio_ms": round(t.mean(), 4),
                        "acierto_top1": round(np.mean(top1), 3),
                        "precision_at_k": round(np.mean(prec), 3)})
        r = resumen[-1]
        print(f"K={k:<2} | {r['mediciones']} mediciones | mín {r['min_ms']:.4f} ms  "
              f"máx {r['max_ms']:.4f} ms  prom {r['promedio_ms']:.4f} ms | "
              f"top-1 {r['acierto_top1']:.2f}  precisión@{k} {r['precision_at_k']:.2f}")

    pd.DataFrame(filas).to_csv(RESULTADOS / "linea_base_resultados.csv",
                               index=False, encoding="utf-8-sig")
    pd.DataFrame(resumen).to_csv(RESULTADOS / "linea_base_resumen.csv",
                                 index=False, encoding="utf-8-sig")

    # Detalle por pregunta (top-3)
    print("\nDetalle por pregunta (top-3):")
    det = pd.DataFrame(filas)
    for qi, (pregunta, esperado) in enumerate(CONSULTAS, 1):
        print(f"\n[{qi}] {pregunta}")
        print(f"     {'Similitud':<10} Fragmento")
        for r in det[(det.consulta_id == qi) & (det["rank"] <= 3)].itertuples():
            print(f"     {r.similitud:<10.4f} {r.contenido[:150]}...")

    print("\nGuardado: resultados/linea_base_resultados.csv, "
          "resultados/linea_base_resumen.csv, resultados/log_embeddings.txt")


if __name__ == "__main__":
    main()
