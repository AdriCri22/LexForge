"""Implementación del reconocimiento de texto.

Nada de fuera de ``ocr`` importa de aquí: la superficie pública está en
``ocr/__init__.py``. Este módulo no reexporta nada a propósito, para que un
``from ocr.internal.x import y`` no arrastre el motor entero y el grafo siga
siendo acíclico.
"""
