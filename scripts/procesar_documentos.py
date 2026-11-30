"""
ACTIVIDAD 2 - Recopilación y procesamiento de documentos.

Lee los PDFs procesados, limpia el texto, lo divide en fragmentos (chunking)
y guarda datos/fragmentos.csv con los metadatos de cada fragmento.

Estrategia de fragmentación:
  1. Un fragmento por ARTÍCULO (unidad de sentido de un reglamento).
  2. Artículos largos (> MAX_PALABRAS = 100) se parten por oraciones, repitiendo
     la última oración del pedazo anterior (solapamiento) para no perder contexto.
  3. Texto sin artículos (preámbulos, documentos en prosa) se fragmenta por tamaño.
  4. Fragmentos muy cortos (< MIN_PALABRAS) se unen al siguiente.
  5. Se descartan restos de menos de 8 palabras (títulos sueltos, basura de OCR).

Ejecutar:  python scripts/procesar_documentos.py
           python scripts/procesar_documentos.py --carpeta datos/pdfs
"""
import argparse
import re
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

RAIZ = Path(__file__).resolve().parent.parent
MAX_PALABRAS = 100      # ~210 tokens: cabe en los 256 que lee all-MiniLM-L6-v2
MIN_PALABRAS = 25
SOLAPAMIENTO_PALABRAS = 20   # solo para textos sin puntos (OCR)
DESCARTAR_MENOS_DE = 8       # títulos sueltos o basura de OCR

# archivo (sin .pdf) -> (nombre del documento, categoría, fuente)
DOCUMENTOS = {
    "normas_academicas_unah": (
        "Normas Académicas de la UNAH", "Académico",
        "La Gaceta No. 33,630 (13/01/2015) - Consejo Universitario UNAH"),
    "normas_educacion_superior": (
        "Normas Académicas de la Educación Superior", "Académico",
        "Consejo de Educación Superior de Honduras"),
    "reglamento_electoral_estudiantil": (
        "Reglamento Electoral Estudiantil de la UNAH", "Vida estudiantil",
        "La Gaceta No. 34,910 (01/04/2019)"),
    "voae": (
        "Reglamento General de la Vicerrectoría de Orientación y Asuntos Estudiantiles",
        "Vida estudiantil", "La Gaceta - Acuerdo No. 348-P-2008, Comisión de Transición UNAH"),
    "ley_organica_reglamento": (
        "Reglamento General de la Ley Orgánica de la UNAH", "Gobierno universitario",
        "La Gaceta - Consejo Universitario UNAH"),
    "credito_educativo": (
        "Reglamento de Crédito Educativo", "Becas y financiamiento",
        "UNAH - Departamento de Desarrollo de Personal"),
    "becas_investigacion": (
        "Reglamento de Becas de Investigación de la UNAH", "Becas y financiamiento",
        "La Gaceta - Consejo Universitario UNAH"),
    "investigacion_v24p": (
        "Reglamento del Sistema de Investigación Científica y Tecnológica de la UNAH",
        "Investigación", "La Gaceta - Consejo Universitario UNAH"),
    "acoso_sexual": (
        "Reglamento contra el Acoso Sexual en la UNAH", "Convivencia y disciplina",
        "La Gaceta - Consejo Universitario UNAH"),
}
# investigacion_v14p se excluye: es el mismo texto que investigacion_v24p.

MARCA_PAGINA = re.compile(r"—\s*Página\s+(\d+)\s+del PDF original\s*—")
INICIO_ARTICULO = re.compile(r"^\s*(ART[IÍ]CULO|Art[ií]culo|Art\.)\s*\d+", re.M)
ORACIONES = re.compile(r"(?<=[.;:])\s+(?=[A-ZÁÉÍÓÚÑ0-9a-z]\)?)")


# ------------------------------------------------------------- lectura
def leer_pdf(ruta: Path) -> list[tuple[int, str]]:
    """Devuelve [(página_original, texto)] usando las marcas de página."""
    texto = "\n".join(p.extract_text() or "" for p in PdfReader(ruta).pages)
    partes = MARCA_PAGINA.split(texto)
    # partes = [encabezado, pag, texto, pag, texto, ...]
    return [(int(partes[i]), partes[i + 1]) for i in range(1, len(partes) - 1, 2)]


# ------------------------------------------------------------ limpieza
def limpiar(t: str) -> str:
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)            # palabras cortadas
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"[|«»*~^_]{1,}", " ", t)               # restos de OCR
    t = re.sub(r"\s+([.,;:])", r"\1", t)
    t = re.sub(r"\.{2,}", ".", t)
    return t.strip()


def a_una_linea(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


# ------------------------------------------------------------ chunking
def dividir_largo(texto: str) -> list[str]:
    """Parte un texto largo en pedazos de ~MAX_PALABRAS con 1 oración de solapamiento."""
    oraciones = [o for o in ORACIONES.split(texto) if o.strip()]
    pedazos, actual = [], []
    for o in oraciones:
        if (len(" ".join(actual).split()) >= MIN_PALABRAS
                and len(" ".join(actual + [o]).split()) > MAX_PALABRAS):
            pedazos.append(" ".join(actual))
            actual = [actual[-1]]                       # solapamiento
        actual.append(o)
    if actual:
        pedazos.append(" ".join(actual))
    # último pedazo muy corto: unirlo al anterior si cabe
    if len(pedazos) > 1 and len(pedazos[-1].split()) < MIN_PALABRAS and \
            len((pedazos[-2] + " " + pedazos[-1]).split()) <= MAX_PALABRAS:
        pedazos[-2] = pedazos[-2] + " " + pedazos.pop()
    # una "oración" gigante (OCR sin puntos): ventanas de MAX_PALABRAS
    # con SOLAPAMIENTO_PALABRAS; la última ventana termina justo al final
    salida = []
    for p in pedazos:
        palabras = p.split()
        if len(palabras) <= MAX_PALABRAS:
            salida.append(p)
            continue
        paso = MAX_PALABRAS - SOLAPAMIENTO_PALABRAS
        inicio = 0
        while True:
            if inicio + MAX_PALABRAS >= len(palabras):
                inicio = len(palabras) - MAX_PALABRAS
                salida.append(" ".join(palabras[inicio:]))
                break
            salida.append(" ".join(palabras[inicio:inicio + MAX_PALABRAS]))
            inicio += paso
    return salida


def fragmentar(paginas: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Devuelve [(página_inicio, fragmento)]."""
    # 1. Unir todo el documento recordando dónde empieza cada página
    texto, inicios = "", []
    for num, t in paginas:
        inicios.append((len(texto), num))
        texto += limpiar(t) + "\n"

    def pagina_de(pos):
        return max((n for p, n in inicios if p <= pos), default=inicios[0][1])

    # 2. Cortar por artículo (si no hay artículos, el documento es un solo bloque)
    cortes = [m.start() for m in INICIO_ARTICULO.finditer(texto)]
    cortes = [0] + cortes + [len(texto)]
    bloques = [(cortes[i], texto[cortes[i]:cortes[i + 1]])
               for i in range(len(cortes) - 1)]

    # 3. Normalizar, partir largos, unir cortos
    frag = []
    pendiente, pos_pend = "", None
    for pos, b in bloques:
        b = a_una_linea(b)
        if not b:
            continue
        if pendiente:
            b, pos = pendiente + " " + b, pos_pend
            pendiente = ""
        if len(b.split()) < MIN_PALABRAS:
            pendiente, pos_pend = b, pos
            continue
        for pedazo in dividir_largo(b):
            frag.append((pagina_de(pos), pedazo))
    if pendiente:
        if frag:
            frag[-1] = (frag[-1][0], frag[-1][1] + " " + pendiente)
        else:
            frag.append((pagina_de(pos_pend), pendiente))
    return frag


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--carpeta", default=str(RAIZ / "datos" / "pdfs"),
                    help="carpeta con los PDFs procesados")
    ap.add_argument("--salida", default=str(RAIZ / "datos" / "fragmentos.csv"))
    args = ap.parse_args()
    carpeta = Path(args.carpeta)

    filas = []
    for archivo, (documento, categoria, fuente) in DOCUMENTOS.items():
        ruta = carpeta / f"{archivo}.pdf"
        if not ruta.exists():
            print(f"  [falta] {ruta}")
            continue
        paginas = leer_pdf(ruta)
        frags = [(p, t) for p, t in fragmentar(paginas)
                 if len(t.split()) >= DESCARTAR_MENOS_DE]
        for pagina, contenido in frags:
            filas.append({"contenido": contenido, "documento": documento,
                          "categoria": categoria, "fuente": fuente,
                          "archivo": f"{archivo}.pdf", "pagina": pagina,
                          "palabras": len(contenido.split())})
        print(f"  {archivo:<35} {len(frags):>4} fragmentos")

    df = pd.DataFrame(filas)
    df.insert(0, "id", range(1, len(df) + 1))
    Path(args.salida).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.salida, index=False, encoding="utf-8-sig")   # utf-8-sig: tildes bien en Excel

    print(f"\nTotal: {len(df)} fragmentos -> {args.salida}")
    print(f"Palabras por fragmento: mín {df.palabras.min()}, "
          f"promedio {df.palabras.mean():.0f}, máx {df.palabras.max()}")
    print("\nFragmentos por categoría:")
    print(df.categoria.value_counts().to_string())


if __name__ == "__main__":
    main()
