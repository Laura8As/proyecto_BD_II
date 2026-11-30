-- Creacion de la base (pgvector)
-- crea la extension, la tabla fragmentos_data y sus indices


-- VECTOR y los operadores de distancia
CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS fragmentos_data;

-- tabla con los 6 campos 
CREATE TABLE fragmentos_data (
    id         BIGINT PRIMARY KEY,     -- identificador del registro
    vector     VECTOR(384) NOT NULL,   -- embedding del fragmento
    contenido  TEXT NOT NULL,          -- texto del fragmento
    documento  TEXT NOT NULL,          -- documento de origen
    categoria  TEXT NOT NULL,          -- clasificacion tematica
    fuente     TEXT NOT NULL,          -- procedencia de la informacion
    pagina     INT                     -- pagina del pdf original
);

-- indice hnsw para buscar por similitud del coseno
CREATE INDEX idx_fragmentos_data_hnsw ON fragmentos_data
    USING hnsw (vector vector_cosine_ops)
    WITH (m = 16, ef_construction = 100);

-- indice normal para filtrar por categoria
CREATE INDEX idx_fragmentos_data_categoria ON fragmentos_data (categoria);

