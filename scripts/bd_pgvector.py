"""
 "psycopg[binary]" pgvector
"""
import re

import psycopg
from pgvector.psycopg import register_vector

import comun as c

CONEXION = "host=localhost port=5433 dbname=vectordb user=admin password=admin"
TABLA = "fragmentos"

# métrica -> (operador de distancia, clase del índice, cómo convertir distancia en similitud)
OPERADORES = {
    "coseno":         ("<=>", "vector_cosine_ops", "1 - ({d})"),
    "euclidiana":     ("<->", "vector_l2_ops",     "-({d})"),
    "producto_punto": ("<#>", "vector_ip_ops",     "-({d})"),
}


class PgVector:
    nombre = "pgvector"
    soporta_exacta = True          # se puede desactivar el índice y buscar sin él

    def __init__(self):
        self.con = None
        self.metrica = "coseno"
        self.modo = None           # "indice" o "exacta"

    def conectar(self):
        self.con = psycopg.connect(CONEXION, autocommit=True)
        self.con.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.con)
        self.con.execute(f"SET hnsw.ef_search = {c.HNSW_EF_BUSQUEDA}")
        try:   # pgvector >= 0.8: sigue buscando en el índice si el filtro descarta resultados
            self.con.execute("SET hnsw.iterative_scan = strict_order")
        except psycopg.Error:
            pass
        version = self.con.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
        print(f"PostgreSQL: {self.con.info.server_version}  |  pgvector: {version}")

    def crear_estructura(self, metrica):
        self.metrica = metrica
        self.con.execute(f"DROP TABLE IF EXISTS {TABLA}")
        self.con.execute(f"""
            CREATE TABLE {TABLA} (
                id         BIGINT PRIMARY KEY,
                vector     VECTOR({c.DIMENSION}) NOT NULL,
                contenido  TEXT NOT NULL,
                documento  TEXT NOT NULL,
                categoria  TEXT NOT NULL,
                fuente     TEXT NOT NULL,
                pagina     INT
            )""")

    def insertar(self, registros, vectores):
        # COPY binario: carga masiva, el método más rápido de PostgreSQL
        with self.con.cursor() as cur:
            with cur.copy(f"COPY {TABLA} (id, vector, contenido, documento, categoria, "
                          "fuente, pagina) FROM STDIN WITH (FORMAT BINARY)") as copia:
                copia.set_types(["int8", "vector", "text", "text", "text", "text", "int4"])
                for r, v in zip(registros, vectores):
                    copia.write_row([r["id"], v, r["contenido"], r["documento"],
                                     r["categoria"], r["fuente"], r["pagina"]])

    def crear_indice(self, metrica):
        _, clase, _ = OPERADORES[metrica]
        self.con.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_{TABLA}_hnsw ON {TABLA}
            USING hnsw (vector {clase})
            WITH (m = {c.HNSW_M}, ef_construction = {c.HNSW_EF_CONSTRUCCION})""")
        self.con.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLA}_categoria "
                         f"ON {TABLA} (categoria)")
        self.con.execute(f"ANALYZE {TABLA}")

    def borrar_indice(self):
        self.con.execute(f"DROP INDEX IF EXISTS idx_{TABLA}_hnsw")

    def contar(self):
        return self.con.execute(f"SELECT COUNT(*) FROM {TABLA}").fetchone()[0]

    def tamano_mb(self):
        b = self.con.execute(f"SELECT pg_total_relation_size('{TABLA}')").fetchone()[0]
        return round(b / 1024 / 1024, 2)

    def _modo(self, exacta):
        """Con índice: obliga a usar HNSW. Sin índice: recorre toda la tabla."""
        modo = "exacta" if exacta else "indice"
        if modo != self.modo:
            self.con.execute(f"SET enable_indexscan = {'off' if exacta else 'on'}")
            self.con.execute(f"SET enable_seqscan = {'on' if exacta else 'off'}")
            self.modo = modo

    def _sql(self, categoria):
        op, _, sim = OPERADORES[self.metrica]
        filtro = "WHERE categoria = %(cat)s" if categoria else ""
        return (f"SELECT id, {sim.format(d=f'vector {op} %(q)s')} AS similitud, "
                f"documento, categoria FROM {TABLA} {filtro} "
                f"ORDER BY vector {op} %(q)s LIMIT %(k)s")

    def buscar(self, vector, k, categoria=None, exacta=False):
        self._modo(exacta)
        return self.con.execute(self._sql(categoria),
                                {"q": vector, "k": k, "cat": categoria}).fetchall()

    def detalle(self, vector, exacta):
        """Plan de ejecución de PostgreSQL (EXPLAIN ANALYZE) de una consulta K=10."""
        self._modo(exacta)
        plan = self.con.execute("EXPLAIN ANALYZE " + self._sql(None),
                                {"q": vector, "k": 10, "cat": None}).fetchall()
        texto = "\n".join(p[0] for p in plan)
        return re.sub(r"'\[[^\]]+\]'::vector", "'[vector de 384 dimensiones]'::vector", texto)
