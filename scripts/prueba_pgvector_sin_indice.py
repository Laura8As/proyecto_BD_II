
import comun
from bd_pgvector import PgVector

if __name__ == "__main__":
    comun.Pruebas(PgVector(), con_indice=False).ejecutar()
