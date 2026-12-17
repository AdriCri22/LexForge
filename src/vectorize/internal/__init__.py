"""Módulo interno de vectorización.

Contiene la implementación interna organizada en:
    domain/         # Entidades y reglas de negocio puras
    application/    # Casos de uso y puertos
    infrastructure/ # Adaptadores técnicos

Los módulos de fuera de ``vectorize`` no deben importar desde aquí directamente.
Usar la API pública en ``vectorize.interface`` o ``vectorize.base``.
"""