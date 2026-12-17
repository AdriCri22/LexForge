"""Vocabulario de patrones que reconoce el conversor (estructura legal y ruido)."""

from __future__ import annotations

import re

from lexforge.internal.domain.text import fold_accents

_ROMAN_OR_NUM = r"(?:[IVXLCDM]+|\d+)"


_ORDINAL = (
    r"(?:primera|primero|primer|segona|segundo|segon|tercera|tercero|tercer|"
    r"quarta|cuarto|quart|cinquena|cinqueno|cinquè|cinque|cinc|quinto|sisena|sexta|sisè|setena|séptima|setè|"
    r"vuitena|octava|vuitè|novena|novè|desena|décima|desè|única|unica)"
)


_TITOL_RE = re.compile(
    rf"^\s*(?:TÍTOL|TITOL|TITULO|TÍTULO|LLIBRE|LIBRO)\s*[.,:]?\s*"
    rf"(?:{_ROMAN_OR_NUM}|PRELIMINAR|{_ORDINAL})\b[.:]?\s*(.*)$",
    re.IGNORECASE,
)


_CAPITOL_RE = re.compile(
    rf"^\s*(?:CAPÍTOL|CAPITOL|CAPITULO|CAPÍTULO)\s*[.,:]?\s*"
    rf"(?:{_ROMAN_OR_NUM}|{_ORDINAL})\b[.:]?\s*(.*)$",
    re.IGNORECASE,
)


_SECCIO_RE = re.compile(
    rf"^\s*(?:SECCIÓ|SECCIO|SECCION|SECCIÓN)\s*[.,:]?\s*"
    rf"(?:{_ROMAN_OR_NUM}|{_ORDINAL}|\d+\.ª)\b[.:]?\s*(.*)$",
    re.IGNORECASE,
)


_DISP_GROUP_RE = re.compile(
    r"^\s*(?:DISPOSICIONS|DISPOSICIONES)\s+"
    r"(?:ADDICIONALS?|ADICIONALES?|TRANSITÒRIES?|TRANSITORIAS?|FINALS?|"
    r"DEROGATÒRIES?|DEROGATORIAS?)\b[.:]?\s*$",
    re.IGNORECASE,
)


_DISP_ONE_RE = re.compile(
    r"^\s*(?:DISPOSICIÓ|DISPOSICIO|DISPOSICIÓN)\s+"
    r"(?:ADDICIONAL|ADICIONAL|TRANSITÒRIA|TRANSITORIA|FINAL|DEROGATÒRIA|DEROGATORIA)"
    rf"(?:\s+{_ORDINAL})?\b[.:]?\s*(.*)$",
    re.IGNORECASE,
)


_ANNEX_RE = re.compile(
    r"^\s*(?:ANNEX|ANNEXE|ANEXO)\b\s*(?P<num>[IVXLCDM]+|\d+)?\s*[.:]?\s*(?P<rest>.*)$",
    re.IGNORECASE,
)


_PREAMBLE_RE = re.compile(
    r"^\s*(?:EXPOSICI[OÓ]\s+DE\s+MOTIUS|EXPOSICI[OÓ]N\s+DE\s+MOTIVOS|"
    r"PRE[ÀA]MBUL|PRE[ÁA]MBULO|DISPOSICIONS?\s+PRELIMINARS?|"
    r"DISPOSICIONES?\s+PRELIMINARES?)\b[.:]?\s*$",
    re.IGNORECASE,
)


_DOC_TITLE_RE = re.compile(
    r"^\s*(?:ORDENAN[ÇC]A|ORDENANZA|REGLAMENT|REGLAMENTO|LLEI|LEY|DECRET|"
    r"DECRETO|RESOLUCI[OÓ]|RESOLUCIÓN|CONVENI|CONVENIO|ESTATUT|ESTATUTO|"
    r"CONSTITUCI[OÓ]|CONSTITUCIÓN|CODI|C[OÓ]DIGO|REIAL\s+DECRET|REAL\s+DECRETO)\b",
    re.IGNORECASE,
)


_ANNOUNCE_RE = re.compile(
    r"^\s*(?:ANUNCI(?:S)?(?:\s+D'INFORMACIÓ\s+PÚBLICA)?|ANUNCIOS?(?:\s+DE\s+INFORMACIÓN\s+PÚBLICA)?|"
    r"EDICTE|EDICTO|NOTIFICACI[OÓ]|NOTIFICACIÓN|CONVOCAT[OÒ]RIA|CONVOCATORIA|"
    r"RESOLUCI[OÓ]|RESOLUCIÓN)\s*$",
    re.IGNORECASE,
)


_KICKER_RE = re.compile(r"^\s*(?:AJUNTAMENTS?|AYUNTAMIENTOS?)\s*$", re.IGNORECASE)


_SOFT_HYPHEN = "\u00ad"


_CUT_HYPHENS = ("-", _SOFT_HYPHEN, "–", "—")


_ARTICLE_RE = re.compile(
    r"^\s*art(?:icle|ículo)?\.?\s*(?P<num>\d{1,4})(?P<sub>-\d{1,3})?"
    r"(?P<suf>bis|ter|quater|quinquies|quinquè)?\s*\.?\s*(?P<rest>.*)$",
    re.IGNORECASE,
)


_ARTICLE_BROKEN_RE = re.compile(
    r"^\s*art(?:icle|ículo)?\.?\s*/\s*[.\-–—]\s*(?P<rest>.*)$", re.IGNORECASE
)


_ORDINAL_ARTICLES = {
    "primero": 1, "primer": 1, "segon": 2, "segundo": 2, "tercero": 3,
    "tercer": 3, "cuarto": 4, "quart": 4, "quinto": 5, "cinque": 5,
    "cinquè": 5, "sexto": 6, "sisè": 6, "sise": 6, "septimo": 7,
    "séptimo": 7, "setimo": 7, "sétimo": 7, "setè": 7, "sete": 7,
    "octavo": 8, "vuitè": 8, "vuité": 8, "noveno": 9, "novè": 9,
    "nové": 9, "decimo": 10, "décimo": 10, "desè": 10, "desé": 10,
    "undecimo": 11, "undécimo": 11, "onzè": 11, "onzé": 11,
    "duodecimo": 12, "duodécimo": 12, "dotzè": 12, "dotzé": 12,
    "decimotercero": 13, "decimotercer": 13, "tretzè": 13, "tretzé": 13,
    "decimocuarto": 14, "catorzè": 14, "catorzé": 14,
    "decimoquinto": 15, "quinzè": 15, "quinzé": 15,
    "decimosexto": 16, "setzè": 16, "setzé": 16,
    "decimoseptimo": 17, "decimoséptimo": 17, "dissetè": 17, "disseté": 17,
    "decimoctavo": 18, "divuitè": 18, "divuité": 18,
    "decimonoveno": 19, "decimonono": 19, "dinovè": 19, "dinové": 19,
    "vigesimo": 20, "vigésimo": 20, "vintè": 20, "vinté": 20,
    "veintiuno": 21, "veintiun": 21, "veintiún": 21,
    "veintidos": 22, "veintidós": 22, "veintitres": 23, "veintitrés": 23,
    "veinticuatro": 24, "veinticinco": 25, "veintiseis": 26,
    "veintiséis": 26, "veintisiete": 27, "veintiocho": 28,
    "veintinueve": 29, "trigesimo": 30, "trigésimo": 30, "trentè": 30,
    "trenté": 30,
    # Cardinales usados como numeración de artículo ("Artículo diez.").
    "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7,
    "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12,
    "trece": 13, "catorce": 14, "quince": 15, "dieciseis": 16,
    "dieciséis": 16, "diecisiete": 17, "dieciocho": 18, "diecinueve": 19,
    "veinte": 20,
}


_ORDINAL_FOLDED = {fold_accents(k): v for k, v in _ORDINAL_ARTICLES.items()}


_ORDINAL_TENS = {"vigesimo": 20, "trigesimo": 30, "cuadragesimo": 40}


_ORDINAL_UNITS = {
    "primero": 1, "primer": 1, "segundo": 2, "tercero": 3, "tercer": 3,
    "cuarto": 4, "quinto": 5, "sexto": 6, "septimo": 7, "octavo": 8,
    "noveno": 9,
}


_WORD_ARTICLE_RE = re.compile(r"^\s*art(?:icle|ículo)?\.?\s+(?P<chunk>.+)$", re.IGNORECASE)


_LIST_RE = re.compile(
    r"^(?:\d{1,3}\.\d{1,3}(?:\.\d{1,3})*[.)]\s+(?=[A-ZÀ-Ý0-9«\"“(¿¡])"
    r"|\d{1,3}[.)]\s+\S"
    r"|\d{1,3}\.[ªº]\s+\S"
    r"|[A-Za-z][.)]\s+\S"
    r"|[ivxlcdm]{1,6}[.)]\s+\S"
    r"|[•·\-–—]\s+\S"
    r"|[—–-](?=[A-ZÀ-Ý(]))"
)


_DIGIT_STAMP_RE = re.compile(r"^\d{7,}$")


_BARE_LIST_RE = re.compile(
    r"^(?:\d{1,3}(?:\.\d{1,3})*[.)]|\d{1,3}\.[ªº]|[A-Za-z][.)]|[ivxlcdm]{1,6}[.)]|[•·\-–—])$"
)


_LIST_ITEM_RE = re.compile(
    r"^\s*(?P<marker>(?:\d{1,3}(?:\.\d{1,3})*[.)]|\d{1,3}\.[ªº]|[A-Za-z][.)]|[ivxlcdm]{1,6}[.)]|[•·\-–—]))\s+"
)


_INLINE_HEADING_SPLIT = re.compile(
    r"(?<=[.;:])\s+(?="
    r"(?:Article|ARTICLE|Artículo|ARTÍCULO|Art\.|CAPÍTOL|CAPITOL|TÍTOL|TITOL|Secció|Seccion|"
    r"DISPOSICIONS?\s+(?:ADDICIONALS?|TRANSITÒRIES?|FINALS?|DEROGATÒRIES?)|"
    r"DISPOSICIÓ\s+(?:ADDICIONAL|TRANSITÒRIA|FINAL|DEROGATÒRIA)|ANNEX)\b)"
)


_PAGE_NO_RE = re.compile(
    r"^(?:[-–—(\[]?\s*)?"
    r"(?:(?i:p[aá]g(?:ina)?\.?)\s*)?"
    r"(?:\d{1,4}|[IVXLCDM]{1,7})\s*"
    r"(?:(?i:de)\s+\d{1,4}|/\s*\d{1,4})?\s*"
    r"(?:[-–—)\]]?)$"
)


_ROMAN_VALID_RE = re.compile(
    r"^M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$"
)


_DATE_ONLY_RE = re.compile(
    r"^\s*\d{1,2}\s+(?:de\s+)?[A-Za-zÀ-ÿ'’]+\s+(?:de(?:l)?\s+)?\d{2,4}\s*\.?\s*$",
    re.IGNORECASE,
)


_MASTHEAD_RE = re.compile(
    r"^(?:BUTLLET[IÍ]\s+OFICIAL|DIARI\s+OFICIAL|DOGC\b|B\.O\.P\.?|"
    r"GENERALITAT\s+DE\s+CATALUNYA$|ADMINISTRACI[OÓ]N?(?:\s+LOCAL)?$)",
    re.IGNORECASE,
)


_RUNNING_ISSUE_RE = re.compile(
    r"^(?:n[uú]m\.?|n[oº]\.?)\s*\d+\s*[/|]\s*[a-zà-ÿ]{1,10}\.?[.,:]?\s*\d+$",
    re.IGNORECASE,
)


_DATE_NUM_RE = re.compile(r"^\d{1,2}[/.]\d{1,2}[/.]\d{2,4}$")


_PRINT_CODE_RE = re.compile(r"^P\.?\s*\d{1,3}-\d{1,2}-\d{1,4}[a-z]?$", re.IGNORECASE)


_MASTHEAD_FRAGMENT_RE = re.compile(
    r"^(?:CIAL\s+DE\s+LA\s+PROV[IÍ]NCIA|DE\s+LA\s+PROV[IÍ]NCIA|"
    r"BUTLLET[IÍ]\s+OFICIAL)\.?$",
    re.IGNORECASE,
)


_RUNNING_ISSUE_RE = re.compile(
    r"^(?:n[uú]m\.?|n[oº]\.?)\s*\d+\s*[/|]\s*[a-zà-ÿ]{1,10}\.?[.,:]?\s*\d+$",
    re.IGNORECASE,
)


_DATE_NUM_RE = re.compile(r"^\d{1,2}[/.]\d{1,2}[/.]\d{2,4}$")


_PRINT_CODE_RE = re.compile(r"^P\.?\s*\d{1,3}-\d{1,2}-\d{1,4}[a-z]?$", re.IGNORECASE)


_MASTHEAD_FRAGMENT_RE = re.compile(
    r"^(?:CIAL\s+DE\s+LA\s+PROV[IÍ]NCIA|DE\s+LA\s+PROV[IÍ]NCIA|"
    r"BUTLLET[IÍ]\s+OFICIAL)\.?$",
    re.IGNORECASE,
)


_STAMP_RE = re.compile(
    r"^(?:signat|signado|segell|sello|firma|firmado|signat\s+electr|"
    r"document\s+signat|csv|cve|c[oò]di\s+segur|https?://|www\.)",
    re.IGNORECASE,
)


_INDEX_TITLE_RE = re.compile(
    r"^(?:ÍNDEX|ÍNDICE|INDICE|INDEX|TAULA\s+DE\s+CONTINGUTS|SUMARI|SUMARIO|CONTINGUT|CONTENIDO)$",
    re.IGNORECASE,
)


_INDEX_LINE_RE = re.compile(
    r"(?:\.\s*){2,}\s*\d{1,4}\s*$"
)


_INDEX_LEADER_RE = re.compile(r"(?:\.\s*){4,}")


_TITLE_CONNECTORS = {
    "de", "del", "dels", "la", "les", "el", "els", "los", "las",
    "en", "amb", "con", "i", "y", "o", "u", "a", "al", "per", "para",
    "sobre", "que", "com", "segons", "durant", "entre",
}