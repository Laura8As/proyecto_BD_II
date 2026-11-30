"""
Código compartido por las pruebas de pgvector, Chroma y Qdrant.

Cada script de prueba solo define CÓMO se hace cada operación en su base
(crear, insertar, indexar, buscar). Las pruebas, las mediciones y los
archivos de salida son los mismos para las tres, para que sean comparables.

Entradas (generadas en los Pasos 1 y 2):
    datos/fragmentos.csv, datos/embeddings_fragmentos.npy
    datos/consultas.csv,  datos/embeddings_consultas.npy

Salidas (por tecnología):
    resultados/<tecnologia>_resumen.csv      resultados finales de todas las pruebas
    resultados/<tecnologia>_mediciones.csv   cada medición individual (respaldo)
    resultados/<tecnologia>_log.txt          copia de la consola
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "datos"
RESULTADOS = RAIZ / "resultados"
RESULTADOS.mkdir(exist_ok=True)

DIMENSION = 384
VALORES_K = [3, 5, 10]
REPETICIONES = 10                         # por pregunta (13 x 10 = 130 mediciones)
NIVELES = [5000, 10000, 25000]            # además del nivel base (fragmentos reales)
METRICAS = ["coseno", "euclidiana", "producto_punto"]

# Parámetros HNSW iguales en las tres tecnologías
HNSW_M = 16
HNSW_EF_CONSTRUCCION = 100
HNSW_EF_BUSQUEDA = 100

SEMILLA = 42
CATEGORIAS = ["Académico", "Vida estudiantil", "Gobierno universitario",
              "Becas y financiamiento", "Investigación", "Convivencia y disciplina"]


# ------------------------------------------------------------------ log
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
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


# ---------------------------------------------------------------- datos
def cargar_datos():
    df = pd.read_csv(DATOS / "fragmentos.csv", encoding="utf-8-sig")
    emb = np.load(DATOS / "embeddings_fragmentos.npy")
    cons = pd.read_csv(DATOS / "consultas.csv", encoding="utf-8-sig")
    emb_q = np.load(DATOS / "embeddings_consultas.npy")
    if len(df) != len(emb):
        raise SystemExit("fragmentos.csv y embeddings_fragmentos.npy no coinciden. "
                         "Vuelve a ejecutar generar_embeddings.py")
    registros = [{"id": int(r.id), "contenido": r.contenido, "documento": r.documento,
                  "categoria": r.categoria, "fuente": r.fuente, "pagina": int(r.pagina)}
                 for r in df.itertuples()]
    return registros, emb, cons, emb_q


def sinteticos(emb_base, desde, hasta):
    """Registros sintéticos [desde, hasta): vector real + ruido, normalizado.

    Solo sirven para medir rendimiento con volumen, no relevancia.
    """
    n = hasta - desde
    rng = np.random.default_rng(SEMILLA + desde)
    base = emb_base[rng.integers(0, len(emb_base), n)]
    vec = base + rng.normal(0, 0.15, base.shape)
    vec = (vec / np.linalg.norm(vec, axis=1, keepdims=True)).astype(np.float32)
    cats = rng.choice(CATEGORIAS, n)
    registros = [{"id": 1_000_000 + desde + i, "contenido": f"Registro sintético {desde + i}",
                  "documento": "Sintético", "categoria": str(cats[i]),
                  "fuente": "Generado para prueba de volumen", "pagina": 0}
                 for i in range(n)]
    return registros, vec


# ------------------------------------------------------------- medición
def medir(funcion, *args, **kwargs):
    """Devuelve (resultado, milisegundos)."""
    t0 = time.perf_counter()
    r = funcion(*args, **kwargs)
    return r, (time.perf_counter() - t0) * 1000


def estadisticas(ms):
    a = np.asarray(ms)
    return {"mediciones": len(a), "min_ms": round(a.min(), 3), "max_ms": round(a.max(), 3),
            "promedio_ms": round(a.mean(), 3)}


def txt_tamano(valor):
    return f"{valor} MB" if isinstance(valor, (int, float)) else str(valor)


def exacto(vectores, ids, q, k):
    """Top-k exacto por coseno (fuerza bruta en memoria) = respuesta de referencia."""
    sims = vectores @ q
    return ids[np.argsort(-sims)[:k]].tolist()


# ---------------------------------------------------------- las pruebas
class Pruebas:
    """Batería de pruebas.

    con_indice=True  -> todas las consultas usan el índice HNSW de la base.
    con_indice=False -> no se crea índice; cada consulta recorre todos los
                        registros (búsqueda exacta).

    `bd` es el adaptador de cada tecnología y debe tener:
        nombre, soporta_exacta, conectar(), crear_estructura(metrica),
        insertar(registros, vectores), crear_indice(metrica), borrar_indice(),
        contar(), tamano_mb(), detalle(vector, exacta),
        buscar(vector, k, categoria=None, exacta=False)
            -> [(id, similitud, documento, categoria), ...]
    """

    def __init__(self, bd, con_indice=True):
        if not con_indice and not bd.soporta_exacta:
            raise SystemExit(f"{bd.nombre} no permite buscar sin índice.")
        self.bd = bd
        self.con_indice = con_indice
        self.exacta = not con_indice
        self.modo = "con_indice" if con_indice else "sin_indice"
        self.nombre = f"{bd.nombre.lower()}_{self.modo}"
        sys.stdout = Log(RESULTADOS / f"{self.nombre}_log.txt")
        self.resumen, self.mediciones = [], []
        self.regs, self.emb, self.cons, self.emb_q = cargar_datos()
        self.ids = np.array([r["id"] for r in self.regs])

    # ---- registro de resultados
    def anotar(self, prueba, metrica, valor, k=None, registros=None):
        self.resumen.append({"tecnologia": self.bd.nombre, "modo": self.modo,
                             "prueba": prueba, "k": k, "registros": registros,
                             "metrica": metrica, "valor": valor})

    def anotar_stats(self, prueba, ms, k=None, registros=None):
        for m, v in estadisticas(ms).items():
            self.anotar(prueba, m, v, k, registros)

    def consultas_repetidas(self, prueba, k, categoria_por_q=None, registros=None):
        """Ejecuta las 13 preguntas x REPETICIONES. Devuelve (tiempos, resultados)."""
        self.bd.buscar(self.emb_q[0], k, exacta=self.exacta)      # calentamiento
        tiempos, resultados = [], []
        for qi, q in enumerate(self.emb_q):
            cat = categoria_por_q[qi] if categoria_por_q else None
            for rep in range(REPETICIONES):
                res, ms = medir(self.bd.buscar, q, k, categoria=cat, exacta=self.exacta)
                tiempos.append(ms)
                self.mediciones.append({"tecnologia": self.bd.nombre, "modo": self.modo,
                                        "prueba": prueba, "k": k, "registros": registros,
                                        "consulta_id": qi + 1, "repeticion": rep + 1,
                                        "ms": round(ms, 4)})
            resultados.append(res)
        return tiempos, resultados

    def relevancia(self, resultados, k):
        esperados = self.cons.documento_esperado.tolist()
        top1 = np.mean([r[0][2] == e for r, e in zip(resultados, esperados)])
        prec = np.mean([np.mean([x[2] == e for x in r[:k]])
                        for r, e in zip(resultados, esperados)])
        return round(float(top1), 3), round(float(prec), 3)

    def coincidencia_exacta(self, resultados, vectores, ids, k):
        """% de resultados que coinciden con la búsqueda exacta en memoria (recall@k)."""
        rec = [len(set(x[0] for x in r[:k]) & set(exacto(vectores, ids, q, k))) / k
               for r, q in zip(resultados, self.emb_q)]
        return round(float(np.mean(rec)), 4)

    def indexar(self, metrica):
        """Crea el índice solo en modo con_indice. Devuelve ms (0 si no aplica)."""
        if not self.con_indice:
            return 0.0
        _, ms = medir(self.bd.crear_indice, metrica)
        return ms

    # ---- flujo completo
    def ejecutar(self):
        bd, n = self.bd, len(self.regs)
        modo_txt = "CON ÍNDICE HNSW" if self.con_indice else "SIN ÍNDICE (búsqueda exacta)"
        titulo(f"PRUEBA DE {bd.nombre.upper()} {modo_txt}\n"
               f"{n} fragmentos reales, {len(self.cons)} preguntas, {REPETICIONES} repeticiones")

        # 1. Conexión
        titulo("1. Conexión")
        _, ms = medir(bd.conectar)
        self.anotar("conexion", "tiempo_ms", round(ms, 2))
        print(f"Tiempo: {ms:.2f} ms")

        # 2. Estructura
        titulo("2. Creación de la estructura (6 campos + pagina, métrica coseno)")
        _, ms = medir(bd.crear_estructura, "coseno")
        self.anotar("crear_estructura", "tiempo_ms", round(ms, 2))
        print(f"Tiempo: {ms:.2f} ms")

        # 3. Inserción
        titulo(f"3. Inserción de {n} fragmentos")
        _, ms = medir(bd.insertar, self.regs, self.emb)
        total = bd.contar()
        self.anotar("insercion", "tiempo_ms", round(ms, 2), registros=n)
        self.anotar("insercion", "ms_por_registro", round(ms / n, 4), registros=n)
        self.anotar("insercion", "registros_verificados", total, registros=n)
        print(f"Tiempo: {ms:.2f} ms ({ms / n:.4f} ms por registro)")
        print(f"Registros en la base: {total}")

        # 4. Índice
        al_insertar = getattr(bd, "indice_al_insertar", False)
        if self.con_indice and al_insertar:
            titulo("4. Índice HNSW")
            print(f"{bd.nombre} construye el índice HNSW mientras inserta: su costo ya está "
                  f"incluido en el tiempo de inserción (paso 3).")
            print(f"Tamaño en disco: {txt_tamano(bd.tamano_mb())}")
        elif self.con_indice:
            titulo("4. Creación del índice HNSW (coseno)")
            ms = self.indexar("coseno")
            self.anotar("crear_indice", "tiempo_ms", round(ms, 2), registros=n)
            print(f"Tiempo: {ms:.2f} ms  |  Tamaño en disco: {txt_tamano(bd.tamano_mb())}")
        else:
            titulo("4. Sin índice: cada consulta recorre todos los registros")
            print(f"Tamaño en disco: {txt_tamano(bd.tamano_mb())}")
        self.anotar("almacenamiento", "tamano_mb", bd.tamano_mb(), registros=n)

        # 5 y 6. Consultas por K + relevancia
        titulo(f"5-6. Consultas coseno con K={VALORES_K} y relevancia")
        for k in VALORES_K:
            t, res = self.consultas_repetidas("consulta_coseno", k, registros=n)
            top1, prec = self.relevancia(res, k)
            rec = self.coincidencia_exacta(res, self.emb, self.ids, k)
            self.anotar_stats("consulta_coseno", t, k, n)
            self.anotar("relevancia", "acierto_top1", top1, k, n)
            self.anotar("relevancia", "precision", prec, k, n)
            self.anotar("relevancia", "coincidencia_con_exacta", rec, k, n)
            e = estadisticas(t)
            print(f"K={k:<2} | {e['mediciones']} mediciones | mín {e['min_ms']:.3f}  "
                  f"máx {e['max_ms']:.3f}  prom {e['promedio_ms']:.3f} ms | "
                  f"top-1 {top1:.2f}  precisión {prec:.2f}  coincide con exacta {rec:.2f}")

        # 7. Filtro por metadatos
        titulo("7. Consulta filtrada por categoría (K=5)")
        cats = self.cons.categoria_esperada.tolist()
        t, res = self.consultas_repetidas("consulta_filtrada", 5, cats, registros=n)
        respetado = all(x[3] == c for r, c in zip(res, cats) for x in r)
        _, prec = self.relevancia(res, 5)
        self.anotar_stats("consulta_filtrada", t, 5, n)
        self.anotar("consulta_filtrada", "filtro_respetado", respetado, 5, n)
        self.anotar("consulta_filtrada", "precision", prec, 5, n)
        e = estadisticas(t)
        print(f"mín {e['min_ms']:.3f}  máx {e['max_ms']:.3f}  prom {e['promedio_ms']:.3f} ms | "
              f"filtro respetado: {respetado} | precisión {prec:.2f}")

        # 8. Métricas
        titulo("8. Comparación de métricas (K=5)")
        primeros = {}
        for metrica in METRICAS:
            bd.crear_estructura(metrica)
            bd.insertar(self.regs, self.emb)
            self.indexar(metrica)
            t, res = self.consultas_repetidas(f"metrica_{metrica}", 5, registros=n)
            top1, prec = self.relevancia(res, 5)
            primeros[metrica] = [r[0][0] for r in res]
            self.anotar_stats(f"metrica_{metrica}", t, 5, n)
            self.anotar(f"metrica_{metrica}", "precision", prec, 5, n)
            e = estadisticas(t)
            print(f"{metrica:<15} mín {e['min_ms']:.3f}  máx {e['max_ms']:.3f}  "
                  f"prom {e['promedio_ms']:.3f} ms | top-1 {top1:.2f}  precisión {prec:.2f}")
        mismo = len({tuple(v) for v in primeros.values()}) == 1
        self.anotar("metricas", "mismo_primer_resultado", mismo)
        print(f"¿Las 3 métricas devuelven el mismo primer resultado? {mismo}")

        # 9. Escalabilidad
        niveles = [n] + NIVELES
        titulo(f"9. Escalabilidad (niveles: {', '.join(map(str, niveles))})")
        print(f"{'registros':>9} | {'inserción':>10} | {'índice':>10} | {'tamaño':>9} | "
              f"{'consulta K=10 (mín / máx / prom)':>32} | coincide con exacta")
        bd.crear_estructura("coseno")
        vec_total, ids_total = self.emb.copy(), self.ids.copy()
        sinteticos_insertados = 0
        for i, nivel in enumerate(niveles):
            if i == 0:
                regs_lote, vec_lote = self.regs, self.emb
            else:
                regs_lote, vec_lote = sinteticos(self.emb, sinteticos_insertados, nivel - n)
                sinteticos_insertados = nivel - n
                vec_total = np.vstack([vec_total, vec_lote])
                ids_total = np.concatenate([ids_total, [r["id"] for r in regs_lote]])
            total = len(ids_total)
            if self.con_indice:
                bd.borrar_indice()                 # cargar sin índice y reconstruirlo
            _, ms_ins = medir(bd.insertar, regs_lote, vec_lote)
            ms_idx = self.indexar("coseno")
            t, res = self.consultas_repetidas("escala_consulta", 10, registros=total)
            rec = self.coincidencia_exacta(res, vec_total, ids_total, 10)
            e = estadisticas(t)
            self.anotar("escala", "insercion_ms", round(ms_ins, 1), registros=total)
            self.anotar("escala", "ms_por_registro", round(ms_ins / len(regs_lote), 4),
                        registros=total)
            if self.con_indice and not al_insertar:
                self.anotar("escala", "crear_indice_ms", round(ms_idx, 1), registros=total)
            self.anotar("escala", "tamano_mb", bd.tamano_mb(), registros=total)
            self.anotar_stats("escala_consulta", t, 10, total)
            self.anotar("escala_consulta", "coincidencia_con_exacta", rec, 10, total)
            if al_insertar:
                idx_txt = f"{'en inserc.':>10}"
            elif self.con_indice:
                idx_txt = f"{ms_idx:>8.1f}ms"
            else:
                idx_txt = f"{'no aplica':>10}"
            print(f"{total:>9} | {ms_ins:>8.1f}ms | {idx_txt} | {txt_tamano(bd.tamano_mb()):>9} | "
                  f"{e['min_ms']:>8.3f} / {e['max_ms']:>8.3f} / {e['promedio_ms']:>8.3f} ms | "
                  f"{rec:.3f}")

        detalle = bd.detalle(self.emb_q[0], self.exacta)
        if detalle:
            titulo(f"10. Cómo resolvió la base la consulta ({total} registros)")
            print(detalle)

        # Guardar
        enteros = {"k": "Int64", "registros": "Int64"}
        pd.DataFrame(self.resumen).astype(enteros).to_csv(
            RESULTADOS / f"{self.nombre}_resumen.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(self.mediciones).astype(enteros).to_csv(
            RESULTADOS / f"{self.nombre}_mediciones.csv", index=False, encoding="utf-8-sig")
        titulo("Archivos guardados")
        for f in ["resumen.csv", "mediciones.csv", "log.txt"]:
            print(f"  resultados/{self.nombre}_{f}")
        print(f"  Mediciones individuales: {len(self.mediciones)}")
