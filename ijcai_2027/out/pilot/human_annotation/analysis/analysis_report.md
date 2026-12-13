# Informe diagnóstico del piloto E-B

**Muestra dirigida de seis casos. Estos resultados no estiman precisión, recall ni rendimiento general.**

## Primera anotación humana frente a GPT-5

- Aplicabilidad: 11/30 coincidencias.
- Postura por par afirmación-opción: 89/135 coincidencias.
- SUPPORT: 3 coincidencias positivas, 27 falsos positivos y 0 falsos negativos.
- ATTACK: 5 coincidencias positivas, 19 falsos positivos y 0 falsos negativos.

### Matriz de aplicabilidad

Filas humanas; columnas GPT-5.

| Humana \ GPT-5 | APLICA | PARCIAL | NO_APLICA |
|---|---:|---:|---:|
| APLICA | 4 | 0 | 0 |
| PARCIAL | 14 | 7 | 0 |
| NO_APLICA | 2 | 3 | 0 |

### Matriz de postura

Filas humanas; columnas GPT-5.

| Humana \ GPT-5 | SUPPORT | ATTACK | NONE |
|---|---:|---:|---:|
| SUPPORT | 3 | 0 | 0 |
| ATTACK | 0 | 5 | 0 |
| NONE | 27 | 19 | 81 |

## Consistencia entre anotaciones humanas

- Autonomía: 8/12 coincidencias.
- Razón de contexto: 8/12 coincidencias exactas.
- Aplicabilidad: 6/12 coincidencias.
- Postura: 41/52 coincidencias.

Las dos pasadas se mantienen separadas y no se ha creado una etiqueta humana fusionada.

## Ejemplos para revisión científica

- `human_first_vs_gpt5` `ext:299_104:cl_1346414b05694aebaf70ce67` (applicability): PARCIAL → APLICA. Evidencia: Seventy-one percent of cases are confirmed as being caused by group A β-hemolytic Streptococcus.
- `human_first_vs_gpt5` `ext:299_104:cl_1346414b05694aebaf70ce67` (stance_opt1): NONE → SUPPORT; opción 1: 1- Streptococcal necrotizing fasciitis.. Evidencia: Seventy-one percent of cases are confirmed as being caused by group A β-hemolytic Streptococcus.
- `human_first_vs_gpt5` `ext:299_104:cl_1346414b05694aebaf70ce67` (stance_opt2): NONE → ATTACK; opción 2: 2- Gangrene due to Clostridium spp.. Evidencia: Seventy-one percent of cases are confirmed as being caused by group A β-hemolytic Streptococcus.
- `human_first_vs_gpt5` `ext:299_104:cl_8aebae37cb88785ccd20cec1` (applicability): PARCIAL → APLICA. Evidencia: Its diagnosis can be delayed or missed, which increases mortality and morbidity, because it initially presents similarly to cellulitis.
- `human_first_vs_reannotation` `ext:571_170:cl_3747fae45fb245b7aaba06fb` (autonomy): NECESITA_CONTEXTO → AUTONOMA. Evidencia: Specific infusion rates are proposed, as are steps to avoid or reverse overcorrection of serum sodium levels.
- `human_first_vs_reannotation` `ext:571_170:cl_3747fae45fb245b7aaba06fb` (context_reason): REFERENCIA → . Evidencia: Specific infusion rates are proposed, as are steps to avoid or reverse overcorrection of serum sodium levels.
- `human_first_vs_reannotation` `ext:235_107:cl_cf95db681b9e73dc3ab2af80` (autonomy): NECESITA_CONTEXTO → AUTONOMA. Evidencia: Upfront alloHCT from unrelated donors is becoming a tempting option.
- `human_first_vs_reannotation` `ext:235_107:cl_cf95db681b9e73dc3ab2af80` (context_reason): DATO_INCOMPLETO → . Evidencia: Upfront alloHCT from unrelated donors is becoming a tempting option.

Los CSV de discrepancias contienen todos los casos, el pasaje fuente y la opción correspondiente.

Las predicciones del modelo no se han usado para modificar las etiquetas humanas.
