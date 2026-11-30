-- Consultas para revisar la base a mano (psql, pgAdmin o DBeaver)
-- Entrar a psql:
--   docker exec -it postgres_vector psql -U admin -d vectordb
-- Correr todo el archivo de una vez (PowerShell, desde C:\ProyectoVectorial):
--   Get-Content scripts\consultas_manual.sql | docker exec -i postgres_vector psql -U admin -d vectordb


-- ===== estructura =====

-- tablas que hay en la base
\dt

-- columnas e indices de la tabla
\d fragmentos_data

-- indices con su definicion
SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'fragmentos_data';

-- version de pgvector
SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';


-- ===== datos guardados =====

-- cuantos fragmentos hay
SELECT COUNT(*) FROM fragmentos_data;

-- ver registros (sin la columna vector porque son 384 numeros)
SELECT id, documento, categoria, fuente, pagina, LEFT(contenido, 80) AS contenido
FROM fragmentos_data
LIMIT 5;

-- el SELECT * tambien funciona, pero el vector sale muy largo
SELECT * FROM fragmentos_data LIMIT 1;

-- ver solo el inicio del vector, su dimension y su norma
SELECT id, LEFT(vector::text, 60) AS inicio_vector,
       vector_dims(vector) AS dimensiones,
       ROUND(vector_norm(vector)::numeric, 4) AS norma
FROM fragmentos_data
LIMIT 3;

-- fragmentos por categoria y por documento
SELECT categoria, COUNT(*) FROM fragmentos_data GROUP BY categoria ORDER BY 2 DESC;
SELECT documento, COUNT(*) FROM fragmentos_data GROUP BY documento ORDER BY 2 DESC;

-- espacio que ocupa la tabla y los indices
SELECT pg_size_pretty(pg_relation_size('fragmentos_data')) AS tabla,
       pg_size_pretty(pg_indexes_size('fragmentos_data')) AS indices;


-- ===== busquedas por similitud =====
-- Operadores de pgvector:
--   <=>  distancia coseno        (similitud = 1 - distancia)
--   <->  distancia euclidiana
--   <#>  producto interno negativo
-- Para buscar con una pregunta escrita hace falta el modelo (eso lo hace consultar.py).
-- Desde SQL se puede usar el vector de un fragmento que ya esta guardado
-- y buscar los mas parecidos a el.

-- ver de que trata el fragmento 100
SELECT id, documento, LEFT(contenido, 150) FROM fragmentos_data WHERE id = 100;

-- los 5 fragmentos mas parecidos al 100 (similitud del coseno)
SELECT id, documento,
       ROUND((1 - (vector <=> (SELECT vector FROM fragmentos_data WHERE id = 100)))::numeric, 4) AS similitud,
       LEFT(contenido, 80) AS contenido
FROM fragmentos_data
WHERE id <> 100
ORDER BY vector <=> (SELECT vector FROM fragmentos_data WHERE id = 100)
LIMIT 5;

-- lo mismo pero solo dentro de una categoria
SELECT id, documento,
       ROUND((1 - (vector <=> (SELECT vector FROM fragmentos_data WHERE id = 100)))::numeric, 4) AS similitud,
       LEFT(contenido, 80) AS contenido
FROM fragmentos_data
WHERE id <> 100 AND categoria = 'Académico'
ORDER BY vector <=> (SELECT vector FROM fragmentos_data WHERE id = 100)
LIMIT 5;

-- comparar las 3 metricas para el mismo par de fragmentos
SELECT ROUND((a.vector <=> b.vector)::numeric, 4) AS distancia_coseno,
       ROUND((a.vector <-> b.vector)::numeric, 4) AS distancia_euclidiana,
       ROUND((a.vector <#> b.vector)::numeric, 4) AS producto_interno_negativo
FROM fragmentos_data a, fragmentos_data b
WHERE a.id = 100 AND b.id = 101;


-- ===== uso del indice =====

-- como resuelve postgres la busqueda por su cuenta
EXPLAIN
SELECT id FROM fragmentos_data
ORDER BY vector <=> (SELECT vector FROM fragmentos_data WHERE id = 100)
LIMIT 5;

-- obligando a usar el indice hnsw
SET enable_seqscan = off;
EXPLAIN
SELECT id FROM fragmentos_data
ORDER BY vector <=> (SELECT vector FROM fragmentos_data WHERE id = 100)
LIMIT 5;
RESET enable_seqscan;
