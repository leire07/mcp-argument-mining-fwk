# Evaluación independiente de procedencia C1/C2

Este evaluador parte de los nodos informativos (`I`) del xAIF final y sigue
los `frameworkTrace`/`traceability.json` ya generados por la ejecución. No
ejecuta retrieval, MCP, DSG, SPG, SARIM, Decision Agent ni llamadas a LLM.

Las categorías son propiedades de procedencia de la misma representación
final, no configuraciones del pipeline:

- **C1 — Internal evidence traceability:** proposiciones cuyo origen es
  `clinical_case`. La ruta se verifica hasta el fragmento de
  `00_input.json#/clinical_case`.
- **C2 — External evidence traceability:** proposiciones cuyo origen es
  `external_evidence`. La ruta se verifica hasta el `EvidenceRecord`, su
  `passage_text`, documento y metadatos de recuperación.

El evaluador calcula, por separado para C1 y C2:

- `completeness`: presencia de todos los objetos y referencias requeridos;
- `integrity`: consistencia de identificadores y metadatos entre artefactos;
- `textual_reconstruction`: reconstrucción exacta mediante offsets;
- `complete_traceability`: superación de todas las comprobaciones anteriores.

La igualdad textual entre la proposición y el span se informa además como
`proposition_text_exact_when_extractive`. Una reformulación se marca
`UNVERIFIABLE` para esa comprobación; no se usa para evaluar corrección
semántica ni rompe por sí sola la ruta estructural completa.

Los casos `UNVERIFIABLE` permanecen en el denominador. La evaluación de
relaciones comprueba únicamente que los extremos sean trazables; no evalúa la
corrección semántica de `Support` o `Attack` ni crea relaciones nuevas.

## Ejecución del piloto

Desde la raíz del workspace:

```powershell
.\FWK-MAS\.venv313\Scripts\python.exe -X utf8 `
  FWK-MAS/experiments/provenance_evaluation/evaluate.py `
  --run FWK-MAS/runs/107_206/case_centred_final_v1 `
  --output FWK-MAS/experiments/provenance_evaluation/out/107_206
```

La ejecución escribe `evaluation.json`, `evaluation.md` y
`fault_injection.json`. Las copias usadas para la inyección controlada se
guardan bajo `out/107_206/faults/`; los artefactos originales no se modifican.

El piloto `107_206` contiene 3 unidades C1, 19 unidades C2 y 72 relaciones
existentes. En la ejecución congelada las cuatro métricas son 3/3 para C1 y
19/19 para C2; los 72/72 pares de extremos son trazables.

El mismo lector se comprobó sobre las 55 ejecuciones `case_centred_final_v1`
disponibles: 187 unidades C1, 2.236 unidades C2 y 9.873 relaciones, todos los
casos evaluables con trazabilidad estructural completa. El resumen agregado se
guarda en `out/all_cases_summary.json`.

## Fallos controlados

Se prueban 14 perturbaciones de unidades y una perturbaci?n adicional de
extremos de relaciones, siempre sobre copias independientes:

- **C1:** ausencia o sustituci?n del `source_artifact`, `span_id` o
  `clinical_case_id`, y desplazamiento de offsets;
- **C2:** ausencia o sustituci?n del `evidence_id`, metadatos documentales o
  metadatos de recuperaci?n, texto del pasaje alterado, query inconsistente y
  desplazamiento de offsets;
- **Relaciones:** sustituci?n de un extremo por un identificador inexistente.

El resultado `detected` es verdadero cuando la unidad afectada deja de ser
completamente trazable o cuando disminuye el n?mero de relaciones con ambos
extremos trazables. El baseline y los artefactos originales permanecen
intactos.

## Pruebas

```powershell
.\FWK-MAS\.venv313\Scripts\python.exe -X utf8 -m pytest -q `
  FWK-MAS/experiments/provenance_evaluation/tests
```
