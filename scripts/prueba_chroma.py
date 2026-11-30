
import chromadb

import comun as c

HOST, PUERTO = "localhost", 8000
COLECCION = "fragmentos"

# métrica del proyecto -> nombre en Chroma
ESPACIOS = {"coseno": "cosine", "euclidiana": "l2", "producto_punto": "ip"}


class Chroma:
    nombre = "Chroma"
    soporta_exacta = False          # Chroma siempre usa su índice HNSW
    indice_al_insertar = True       # el indice se construye cuando se crea

    def __init__(self):
        self.cli = None
        self.col = None
        self.metrica = "coseno"
        self.lote = 1000

    def conectar(self):
        self.cli = chromadb.HttpClient(host=HOST, port=PUERTO)
        self.cli.heartbeat()
        try:
            self.lote = min(self.cli.get_max_batch_size(), 1000)
        except Exception:
            pass
        print(f"Chroma servidor: {self.cli.get_version()}  |  cliente: {chromadb.__version__}")

    def crear_estructura(self, metrica):
        """Crea la colección. En Chroma la métrica y el HNSW se definen aquí."""
        self.metrica = metrica
        try:
            self.cli.delete_collection(COLECCION)
        except Exception:
            pass
        espacio = ESPACIOS[metrica]
        try:   # chromadb >= 1.0
            self.col = self.cli.create_collection(
                name=COLECCION, embedding_function=None,
                configuration={"hnsw": {"space": espacio,
                                        "max_neighbors": c.HNSW_M,
                                        "ef_construction": c.HNSW_EF_CONSTRUCCION,
                                        "ef_search": c.HNSW_EF_BUSQUEDA}})
        except Exception:   # versiones anteriores
            self.col = self.cli.create_collection(
                name=COLECCION, embedding_function=None,
                metadata={"hnsw:space": espacio, "hnsw:M": c.HNSW_M,
                          "hnsw:construction_ef": c.HNSW_EF_CONSTRUCCION,
                          "hnsw:search_ef": c.HNSW_EF_BUSQUEDA})

    def insertar(self, registros, vectores):
        """Inserta en lotes. Chroma guarda el vector, el texto y los metadatos."""
        for i in range(0, len(registros), self.lote):
            lote = registros[i:i + self.lote]
            self.col.add(
                ids=[str(r["id"]) for r in lote],
                embeddings=vectores[i:i + self.lote].tolist(),
                documents=[r["contenido"] for r in lote],
                metadatas=[{"documento": r["documento"], "categoria": r["categoria"],
                            "fuente": r["fuente"], "pagina": r["pagina"]} for r in lote])

    def crear_indice(self, metrica):
        pass        # el índice HNSW ya se construyó al insertar

    def borrar_indice(self):
        pass        # no se puede separar el indice de la colección

    def contar(self):
        return self.col.count()

    def tamano_mb(self):
        return "n/d"      # no disponible en la API de Chroma

    def buscar(self, vector, k, categoria=None, exacta=False):
        r = self.col.query(query_embeddings=[vector.tolist()], n_results=k,
                           where={"categoria": categoria} if categoria else None,
                           include=["distances", "metadatas"])
        salida = []
        for i, d, m in zip(r["ids"][0], r["distances"][0], r["metadatas"][0]):
            # Chroma devuelve distancias; se convierten a similitud
            sim = -d if self.metrica == "euclidiana" else 1 - d
            salida.append((int(i), sim, m["documento"], m["categoria"]))
        return salida

    def detalle(self, vector, exacta):
        """Configuración de la colección (Chroma no tiene plan de ejecución)."""
        conf = getattr(self.col, "configuration_json", None) or \
            getattr(self.col, "configuration", None) or self.col.metadata
        muestra = self.col.get(limit=2, include=["documents", "metadatas"])
        lineas = [f"Colección: {self.col.name}",
                  f"Registros: {self.col.count()}",
                  f"Configuración: {conf}",
                  "Ejemplo de registros guardados:"]
        for i, d, m in zip(muestra["ids"], muestra["documents"], muestra["metadatas"]):
            lineas.append(f"  id={i} | {m} | {d[:80]}...")
        return "\n".join(lineas)


if __name__ == "__main__":
    c.Pruebas(Chroma(), con_indice=True).ejecutar()
