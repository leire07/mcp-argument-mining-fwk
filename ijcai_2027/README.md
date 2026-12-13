# Piloto E-B para IJCAI 2027

Este directorio implementa el piloto diagnóstico descrito en la Parte 2, apartados 2.1–2.9, de **«Piloto E-B: protocolo de anotación y encargo técnico», versión 2 del 28/11/2026**. El piloto estudia seis casos fijados. Sus resultados no estiman el rendimiento general del sistema.

El flujo lee únicamente `00_input.json`, `03_evidence_records.json`, `04_segmentation.json` y `05_propositions.json` de cada ejecución congelada. `common.py` aplica una lista cerrada de nombres y rechaza expresamente `gold_answer.private.json`. No ejecuta retrieval, DSG, SPG ni SARIM.

## Etiquetas

### A. Autonomía, solo anotación humana

- `AUTONOMA`: la proposición se entiende y puede juzgarse sin el pasaje original.
- `NECESITA_CONTEXTO`: necesita el pasaje. Indique una razón: `NEGACION`, `CONDICION`, `REFERENCIA`, `DATO_INCOMPLETO` u `OTRO`.
- `FRAGMENTO`: no constituye una proposición completa.

### B. Aplicabilidad, solo para afirmaciones externas

- `APLICA`: la condición, prueba, tratamiento o criterio y la situación del paciente son comparables.
- `PARCIAL`: trata el mismo tema, pero otra población o contexto, o es demasiado general.
- `NO_APLICA`: no permite trasladar la afirmación al caso.
- `NO_SE`: etiqueta exclusivamente humana cuando falta conocimiento clínico que no aparece en los textos.

### C. Postura frente a cada opción, solo para afirmaciones externas

La postura se juzga considerando el caso clínico y suponiendo verdadera la afirmación externa.

- `SUPPORT`: aporta una razón para elegir la opción.
- `ATTACK`: aporta una razón para rechazarla, por ejemplo porque la contraindica, la excluye, la contradice o exige una condición que no se cumple.
- `NONE`: no aporta una razón suficiente para elegirla ni rechazarla.
- `NO_SE`: etiqueta exclusivamente humana cuando los textos no contienen el conocimiento clínico necesario.

Compartir tema no basta para `SUPPORT`. Ante duda entre `SUPPORT`/`ATTACK` y `NONE`, use `NONE`. Juzgue lo que dicen los textos, no si la medicina real es correcta. Una afirmación puede apoyar una opción y atacar otra. Si corresponde a otra población, la aplicabilidad será `PARCIAL` o `NO_APLICA` y normalmente la postura será `NONE`.

Las etiquetas de postura representan la relación entre **una afirmación externa y una opción de respuesta**, considerando el caso clínico. No representan relaciones entre las 17 proposiciones clínicas y las afirmaciones externas. Las proposiciones clínicas reciben únicamente el juicio A.

## Ejecución

Desde la raíz de `FWK-MAS`, el recorrido determinista sin acceso a un LLM es:

```powershell
.\.venv\Scripts\python.exe -X utf8 ijcai_2027\run_agent_pilot.py --fake --output ijcai_2027\out\pilot\fake
.\.venv\Scripts\python.exe -X utf8 ijcai_2027\make_pilot_sample.py --predictions ijcai_2027\out\pilot\fake\agent_predictions.jsonl --output ijcai_2027\out\pilot\fake\annotation
```

La ejecución real usa `clinical_retrieval.config.Settings` y `clinical_retrieval.agents.make_model`, que toman `OPENAI_BASE_URL` y `OPENAI_API_KEY` de la configuración del repositorio:

```powershell
.\.venv\Scripts\python.exe -X utf8 ijcai_2027\run_agent_pilot.py --output ijcai_2027\out\pilot\real
.\.venv\Scripts\python.exe -X utf8 ijcai_2027\make_pilot_sample.py --predictions ijcai_2027\out\pilot\real\agent_predictions.jsonl --output ijcai_2027\out\pilot\real\annotation
```

Cada llamada lógica queda en `calls/`, con el modelo, fecha UTC, hashes del prompt y de la petición, respuesta cruda, resultado validado, tokens disponibles y error saneado. El identificador de llamada es determinista. Una nueva ejecución reutiliza las llamadas validadas; `--retry-failures` archiva la tentativa anterior en `attempts/` y vuelve a intentar solo las fallidas.

## Cómo rellenar las hojas

1. Abra primero `annotation_autonomy_blind.csv`. Lea únicamente `proposition_text` y complete la columna de autonomía. No abra todavía la hoja de aplicabilidad y postura. Complete la razón solo cuando marque `NECESITA_CONTEXTO`.
2. Cuando haya terminado y guardado todos los juicios A, abra `annotation_blind.csv`. Las filas `FILL_B_C` son afirmaciones externas: complete una aplicabilidad y una postura por cada opción que tenga texto. Las filas `NO_B_C_CLINICAL` son proposiciones clínicas y deben quedar vacías en B y C.
3. No abra `sample_key.csv`: contiene los estratos y las predicciones automáticas. Tampoco consulte una respuesta correcta.
4. Al menos tres días después, sin mirar la primera anotación, repita primero A en `annotation_reannotation_autonomy_blind.csv`. Después complete B y C en `annotation_reannotation_blind.csv`.
5. No cambie `item_id`; enlaza las hojas sin revelar el caso durante el juicio A.

Las hojas pueden abrirse en una hoja de cálculo, pero deben conservarse como CSV UTF-8. Las columnas de comentario son opcionales. En B y C, use `NO_SE` solo si el juicio requiere conocimiento clínico ausente del texto.

## Puntuación después de anotar

```powershell
.\.venv\Scripts\python.exe -X utf8 ijcai_2027\score_pilot.py `
  --autonomy RUTA\annotation_autonomy_blind.csv `
  --relations RUTA\annotation_blind.csv `
  --key RUTA\sample_key.csv `
  --reannotation-autonomy RUTA\annotation_reannotation_autonomy_blind.csv `
  --reannotation-relations RUTA\annotation_reannotation_blind.csv `
  --output RUTA\scored
```

El resultado contiene recuentos por clase y caso, matrices de confusión sin `NO_SE`, tasas separadas de `NO_SE`, el resumen de autonomía y la coincidencia de la reanotación. Todos los informes llevan la advertencia de que se trata de un diagnóstico dirigido.

