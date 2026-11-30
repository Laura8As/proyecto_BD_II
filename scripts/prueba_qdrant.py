
import time

from qdrant_client import QdrantClient, models

import comun as c

URL = "http://localhost:6333"
COLECCION = "fragmentos"

DISTANCIAS = {"coseno": models.Distance.COSINE,
              "euclidiana": models.Distance.EUCLID,
              "producto_punto": models.Distance.DOT}


class Qdrant:
    nombre = "Qdrant"
    soporta_exacta = False          # en esta prueba solo se usa con índice

    def __init__(self):
        self.cli = None
        self.metrica = "coseno"

    def conectar(self):
        self.cli = QdrantClient(url=URL, timeout=300)
        self.cli.get_collections()
        try:
            version = self.cli.info().version
        except Exception:
            version = "?"
        print(f"Qdrant servidor: {version}")

    def crear_estructura(self, metrica):
        self.metrica = metrica
        if self.cli.collection_exists(COLECCION):
            self.cli.delete_collection(COLECCION)
        self.cli.create_collection(
            collection_name=COLECCION,
            vectors_config=models.VectorParams(size=c.DIMENSION,
                                               distance=DISTANCIAS[metrica]),
            hnsw_config=models.HnswConfigDiff(m=c.HNSW_M,
                                              ef_construct=c.HNSW_EF_CONSTRUCCION),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1))  # indexar ya

    def insertar(self, registros, vectores, lote=500):
        for i in range(0, len(registros), lote):
            parte = registros[i:i + lote]
            self.cli.upsert(
                collection_name=COLECCION, wait=True,
                points=models.Batch(
                    ids=[r["id"] for r in parte],
                    vectors=vectores[i:i + lote].tolist(),
                    payloads=[{"contenido": r["contenido"], "documento": r["documento"],
                               "categoria": r["categoria"], "fuente": r["fuente"],
                               "pagina": r["pagina"]} for r in parte]))

    def _esperar(self, limite_s=600):
        """Espera a que el optimizador termine de construir el índice (estado verde)."""
        t0 = time.time()
        while time.time() - t0 < limite_s:
            if self.cli.get_collection(COLECCION).status == models.CollectionStatus.GREEN:
                return
            time.sleep(0.1)

    def crear_indice(self, metrica):
        """Índice del metadato 'categoria' + espera a que el HNSW esté construido."""
        self.cli.create_payload_index(collection_name=COLECCION, field_name="categoria",
                                      field_schema=models.PayloadSchemaType.KEYWORD,
                                      wait=True)
        self._esperar()

    def borrar_indice(self):
        pass        # Qdrant actualiza su índice al recibir datos nuevos

    def contar(self):
        return self.cli.count(COLECCION, exact=True).count

    def tamano_mb(self):
        return "n/d"      # no disponible en la API de Qdrant

    def estado_indice(self):
        info = self.cli.get_collection(COLECCION)
        return (f"vectores indexados en HNSW: {info.indexed_vectors_count} "
                f"de {info.points_count}")

    def buscar(self, vector, k, categoria=None, exacta=False):
        filtro = None
        if categoria:
            filtro = models.Filter(must=[models.FieldCondition(
                key="categoria", match=models.MatchValue(value=categoria))])
        puntos = self.cli.query_points(
            collection_name=COLECCION, query=vector.tolist(), limit=k,
            query_filter=filtro, with_payload=["documento", "categoria"],
            search_params=models.SearchParams(hnsw_ef=c.HNSW_EF_BUSQUEDA),
        ).points
        # Qdrant devuelve similitud para coseno y producto punto, y distancia para euclidiana
        return [(p.id, -p.score if self.metrica == "euclidiana" else p.score,
                 p.payload["documento"], p.payload["categoria"]) for p in puntos]

    def detalle(self, vector, exacta):
        info = self.cli.get_collection(COLECCION)
        return "\n".join([
            f"Colección: {COLECCION}",
            f"Estado: {info.status}",
            f"Puntos: {info.points_count}",
            f"Vectores indexados en HNSW: {info.indexed_vectors_count}",
            f"Segmentos: {info.segments_count}",
            f"HNSW: {info.config.hnsw_config}",
            f"Umbral de indexación: {info.config.optimizer_config.indexing_threshold}",
            f"Índices de metadatos: {list((info.payload_schema or {}).keys())}"])


if __name__ == "__main__":
    c.Pruebas(Qdrant(), con_indice=True).ejecutar()
