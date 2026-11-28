# Memoria de experimentación del framework MAS clínico

**Estado documentado:** 3 de octubre de 2026, 16:53 CEST  
**Repositorio:** `FWK-MAS`  
**Ámbito:** recuperación de evidencia, minería de argumentos, detección de relaciones y evaluación downstream sobre CasiMedicos-Arg  
**Estado del último experimento:** en curso; no se incluyen todavía sus métricas clínicas finales

## 1. Propósito de esta memoria

Esta memoria reconstruye el trabajo experimental realizado hasta la fecha y enlaza cada afirmación cuantitativa con los artefactos que permanecen en el repositorio. Su función es distinguir con claridad:

1. las pruebas de ingeniería y disponibilidad de servicios;
2. los diagnósticos con extremos *oracle*;
3. la evaluación de identificación de relaciones sobre pares completos;
4. la validación estructural y de trazabilidad del pipeline;
5. la evaluación downstream de selección de respuesta clínica.

Estas pruebas responden a preguntas diferentes. Un resultado obtenido sobre 12 relaciones cuyos extremos son conocidos no puede compararse directamente con una evaluación sobre 742 pares ni con la exactitud de respuesta en 53 casos clínicos. Cuando una comparación no es metodológicamente válida, se señala de forma expresa.

La contribución perseguida no es encontrar mediante búsqueda exhaustiva la mejor combinación de módulos oAMF. El objetivo es evaluar una arquitectura multiagente modular y trazable que transforma un caso clínico en evidencia externa, proposiciones, relaciones y un grafo argumentativo consumible por un agente de decisión.

## 2. Arquitectura evaluada

La cadena experimental implementada es:

```text
ClinicalCase + question + options
    -> CoordinatorAgent
    -> specialised evidence agents
    -> MCP / retrieval
    -> EvidenceRecord[]
    -> SegmentationAgent -> DSG backend
    -> PropositionAgent -> SPG backend
    -> RelationAgent -> backend configurable
    -> xAIF + provenance
    -> DecisionAgent
    -> predicted option
```

La arquitectura separa responsabilidades de agentes y tecnologías concretas:

- un **agente** coordina una responsabilidad del MAS;
- un **backend** implementa técnicamente esa responsabilidad;
- DSG, SPG, SARIM y los clasificadores de ARG-tech son backends, no agentes;
- SARIM se conserva como baseline experimental y reproducible, no como solución definitiva para el dominio clínico;
- no se ha implementado razonamiento AF/QBAF ni se han usado PyArg o Tweety.

La descripción actual se conserva en [architecture.md](architecture.md) y la especificación de minería en [argument-mining.md](argument-mining.md).

## 3. Datos y particiones

### 3.1 CasiMedicos-Arg TRAIN

El split oficial inglés se descargó mediante `datasets` desde `HiTZ/casimedicos-arg`, configuración `en`, split `train`, y se guardó sin modificar en `data/external/casimedicos_arg/train_en_all.csv`.

- Casos: **434**.
- Support oficiales antes de limpieza: **1.626**.
- Attack oficiales antes de limpieza: **758**.
- Ningún caso de validation se utilizó para entrenamiento o calibración.
- TEST no fue descargado ni utilizado en los experimentos propios.

Para el clasificador supervisado se reconstruyeron componentes BIO y se generaron negativos dirigidos dentro de cada caso con `target = Claim`. El muestreo NONE fue reproducible con `seed=42` y se limitó inicialmente al número de relaciones positivas.

La limpieza documentada eliminó de TRAIN:

- las dos etiquetas contradictorias del mismo par dirigido en el caso `113_93`;
- dos positivos idénticos encontrados también en VALIDATION;
- un NONE muestreado que coincidía con VALIDATION, sustituido mediante un nuevo muestreo determinista.

VALIDATION permaneció intacto. La distribución final fue:

| Split | NONE | SUPPORT | ATTACK | Total |
| --- | ---: | ---: | ---: | ---: |
| TRAIN limpio | 2.380 | 1.623 | 757 | 4.760 |
| VALIDATION | 371 | 273 | 98 | 742 |

### 3.2 CasiMedicos-Arg VALIDATION para decisión clínica

El split oficial contiene **63 casos**. Ocho casos tenían `text=null` y fueron excluidos exclusivamente por ese criterio técnico, dejando **55 casos elegibles**. La ejecución end-to-end terminó para **53** y falló para dos (`254_89` y `337_31`). No se sustituyeron casos según sus resultados.

La selección inicial de 20 casos fue reproducible con `seed=42`. La expansión añadió los 35 casos elegibles restantes; se reutilizaron las predicciones del piloto y no se ejecutó TEST.

### 3.3 Conjunto *oracle* de relaciones

Varios diagnósticos de relación utilizaron el mismo conjunto reducido:

- 5 casos;
- 12 pares dirigidos gold;
- 9 Support;
- 3 Attack.

En estas pruebas los extremos correctos se proporcionan al clasificador. Por tanto, miden **clasificación de relación**, no generación de candidatos.

### 3.4 AbstRCT

AbstRCT se utilizó como benchmark auxiliar para justificar una configuración oAMF reproducible. El adaptador conserva anotaciones BRAT, dirección y `Partial-Attack` sin convertir esta última en NONE. No existen proposiciones normalizadas humanas, por lo que no se fabricaron `gold_claims`.

La selección quedó congelada como:

```text
DSG -> SPG -> SARIM
```

SARIM se registró como baseline provisional por ser el candidato con mayor macro-F1 argumentativo entre los módulos evaluados en aquel benchmark, pero con baja precisión en Support y rendimiento insuficiente en Attack. Los artefactos históricos completos de esa ejecución ya no están presentes en el árbol actual; por ello esta memoria no reproduce cifras que no puedan verificarse. La decisión metodológica permanece registrada en la documentación y configuración del repositorio.

## 4. Recuperación MCP/RAG

Se implementó una arquitectura con `CoordinatorAgent`, `GuidelineAgent` y `LiteratureAgent`. La primera integración recuperó guías y literatura indexada mediante PubMed y Europe PMC. NICE quedó fuera de la primera versión por requerir acceso específico.

Cada elemento recuperado se normaliza como `EvidenceRecord` con:

- `evidence_id` estable;
- fragmento original;
- título, fuente, tipo de fuente y documento;
- PMID, PMCID, DOI o URL cuando están disponibles;
- consulta de recuperación;
- agente y herramienta responsables;
- fichero raw y fecha de recuperación;
- evaluaciones de relevancia.

La evidencia descartada o no válida se separó de la evidencia aceptada para evitar que los consumidores downstream interpretaran todos los resultados brutos como evidencia clínica utilizable.

### 4.1 Caso reproducible `402_183`

El run empaquetado [20260923T213920Z](../runs/402_183/20260923T213920Z/run_summary.json) produjo:

| Magnitud | Resultado |
| --- | ---: |
| Pasajes recuperados antes de normalización | 24 |
| EvidenceRecords aceptados | 6 |
| Spans DSG | 27 |
| Proposiciones SPG | 27 |
| Pares candidatos dirigidos | 212 |
| Support SARIM | 101 |
| Attack SARIM | 5 |
| None | 106 |
| Nodos xAIF | 187 |
| Aristas xAIF | 266 |

Tiempos registrados:

| Etapa | Tiempo |
| --- | ---: |
| Retrieval | 61,828 s |
| Segmentación | 4,990 s |
| Proposicionamiento | 3,784 s |
| Relaciones | 3,658 s |

La recuperación terminó como parcial por un HTTP 500 de Europe PMC al solicitar un texto completo. El caso se conservó y el error quedó registrado. Todas las comprobaciones estructurales y de procedencia pasaron, incluido que el gold no se expuso al pipeline.

## 5. Infraestructura modular oAMF

Se implementaron etapas independientes e intercambiables:

1. segmentación;
2. proposicionamiento;
3. identificación de relaciones;
4. construcción/exportación xAIF.

Se conservaron evidencia original, spans, L-nodes, claims/I-nodes, candidatos, relaciones, xAIF, sidecar de provenance, entradas y respuestas raw, configuración y hashes. La evaluación se separó de la inferencia, permitiendo evaluar cada etapa con entrada gold o predicha.

La auditoría de despliegue comprobó los servicios públicos y repositorios oficiales. DSG, TARGER, SPG, SARIM, ARIR, TARGER-AM y DTERG respondieron en las pruebas de contrato realizadas; otros endpoints devolvían 404. DTERG requirió corregir el contrato xAIF para incluir anclajes `L -> YA -> I`; después aceptó el payload. La tabla completa se encuentra en [oamf-deployment-assessment.md](oamf-deployment-assessment.md).

No se desplegaron todos los módulos localmente. Los adapters mantienen configurables `ws`, localhost y servidor remoto, y registran repositorio y commit cuando existe una implementación oficial.

## 6. Auditoría conceptual de SARIM y SPG

Un piloto anterior del caso `402_183` produjo 56 claims y un patrón saturado: 520 pares dirigidos se redujeron a 260 relaciones Support. La auditoría mostró que:

- SARIM recibía únicamente claims procedentes del mismo `EvidenceRecord`/pasaje;
- no recibía el caso clínico, la pregunta, las opciones ni una conclusión clínica objetivo;
- no construía relaciones entre EvidenceRecords diferentes;
- no relacionaba claims con opciones;
- SPG actuaba principalmente como transformación estructural de L-nodes a I-nodes y conservaba el texto de los spans;
- la dirección y deduplicación se decidían en la adaptación de la salida y en la conversión a nodos RA.

El grafo resultante era *evidence-centric*: conectaba proposiciones de evidencia entre sí. No era todavía un grafo *case-centred* que relacionara evidencia con posiciones u opciones clínicas. Esta distinción explica por qué un xAIF estructuralmente válido puede no aportar más información útil al DecisionAgent que la lista de proposiciones.

La conclusión de la auditoría fue conservar SARIM como baseline reproducible, desacoplar `RelationAgent` de este backend y estudiar por separado la recuperación de Attack.

## 7. Experimentos agentic de relaciones

Los experimentos se mantuvieron separados del pipeline principal y utilizaron componentes gold para aislar candidate generation y relation classification.

### 7.1 RelationAgent sobre pares oracle

Artefacto: [metrics.json](../outputs/agentic_argument_construction/oracle_relation_pilot_after_5/metrics.json).

| Clase | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Support | 1,0000 | 1,0000 | 1,0000 |
| Attack | 0,0000 | 0,0000 | 0,0000 |

- Accuracy: **0,7500**.
- Macro-F1 Support/Attack: **0,5000**.
- Attack detectados: **0/3**.

El modelo clasificó correctamente los nueve Support y devolvió NONE para los tres Attack.

### 7.2 CandidateRelationAgent

Artefacto: [metrics.json](../outputs/agentic_argument_construction/candidate_relation_pilot_5/metrics.json).

- Universo: 426 pares dirigidos.
- Candidatos propuestos: 28.
- Reducción: 93,43 %.
- Precision/recall/F1 dirigidos: 0,2857 / 0,6667 / 0,4000.
- Recall dirigido de Support: 8/9 = 0,8889.
- Recall de extremos Attack: 0/3.

La reducción de candidatos fue alta, pero eliminó todos los pares Attack gold. Un clasificador posterior no puede recuperar una relación cuyo par no llega a evaluarse.

### 7.3 AttackAgent

En los 12 pares oracle:

| Métrica Attack | Resultado |
| --- | ---: |
| Precision | 1,0000 |
| Recall | 0,6667 |
| F1 | 0,8000 |
| Detectados | 2/3 |

Sin embargo, al aplicarlo a los 426 pares dirigidos:

- verdaderos positivos: 0;
- falsos positivos: 90;
- falsos negativos: 3;
- Attack F1: 0;
- balanced accuracy: 0,3936.

El contraste oracle/all-pairs demostró que el buen resultado sobre extremos conocidos no se trasladaba a candidate generation abierta.

### 7.4 GraphConstructionAgent y variantes

| Variante | Support F1 | Attack F1 | Macro-F1 | Aristas predichas |
| --- | ---: | ---: | ---: | ---: |
| GraphConstructionAgent | 0,5714 | 0,0000 | 0,2857 | 40 |
| Global few-shot, modelo 1 | 0,4848 | 0,0000 | 0,2424 | 47 |
| Global few-shot, modelo 2 | 0,6667 | 0,0000 | 0,3333 | 27 |
| Restricción target=Claim | 0,6957 | 0,0000 | 0,3478 | 27 |

Las variantes emitieron etiquetas Attack, pero ninguna coincidió con los tres Attack gold. Cambiar prompt, alcance o target redujo falsos positivos de Support, pero no resolvió Attack.

## 8. Clasificador supervisado sobre CasiMedicos-Arg

El experimento planteó clasificación dirigida ternaria:

```text
source_text [SEP] target_text -> NONE / SUPPORT / ATTACK
```

La ejecución completa con `FacebookAI/roberta-large` no se realizó porque no había CUDA/A40 y el entorno real era CPU. El preflight de `roberta-base` indicó un coste excesivo. Se realizó un único smoke test barato con `distilbert/distilroberta-base`:

- muestra TRAIN: 180 ejemplos balanceados, 60 por clase;
- una época;
- `seed=42`;
- `max_length=256`;
- VALIDATION intacto: 742 ejemplos.

Resultados:

| Clase | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| NONE | 0,9747 | 0,9353 | 0,9546 |
| SUPPORT | 0,6865 | 0,9707 | 0,8042 |
| ATTACK | 0,0000 | 0,0000 | 0,0000 |

- Macro-F1 Support/Attack: **0,4021**.
- Macro-F1 de tres clases: **0,5863**.
- Attack correctos: **0/98**.
- Attack -> Support: 97.
- Attack -> None: 1.
- Entrenamiento: 119,40 s.
- Evaluación: 49,39 s.

El smoke test no mostró señal Attack con esa muestra y una época. No constituye una evaluación definitiva de aprendizaje supervisado con todo TRAIN.

## 9. Protocolo RbAM de Gorur, Rago y Toni

Se descargó y revisó el repositorio oficial de *Can Large Language Models perform Relation-based Argument Mining?* y se preparó la formulación ternaria:

```text
Arg1 = target/parent
Arg2 = source/child
clasificar Arg2 -> Arg1 como ATTACK / SUPPORT / NEITHER
```

El protocolo previsto utilizaba priming `1A1S1N` exclusivamente con ejemplos de TRAIN y los mismos 12 pares oracle. En el árbol actual sólo permanece la copia de referencia oficial; no existe un conjunto propio completo de `predictions.json`/`metrics.json`. Por ello no se atribuyen resultados numéricos a RbAM en esta memoria.

## 10. Kev como detector especializado de Attack

### 10.1 Kev-0.8B sobre 12 pares oracle

Modelo: `jaredpalmer/kev-0.8b`, base Qwen3.5-0.8B, CPU FP32.

Con el umbral por defecto:

- Attack correctos: 0/3;
- falsos positivos: 0/9;
- Attack F1: 0;
- tiempo total: 352,20 s.

### 10.2 Calibración del umbral usando exclusivamente TRAIN

Se usó una muestra balanceada de TRAIN de 60 relaciones, 30 Attack y 30 Support como NO_ATTACK, un máximo de una relación por caso y `seed=42`. El umbral seleccionado fue `0,3617936522`.

En calibración TRAIN:

- Attack P/R/F1: 0,6071 / 0,5667 / 0,5862;
- macro-F1 binario: 0,5996.

Aplicado exploratoriamente a los 12 pares oracle ya inspeccionados:

- Attack P/R/F1: 0,5000 / 0,3333 / 0,4000;
- Attack correctos: 1/3;
- falso positivo entre Support: 1/9;
- macro-F1 binario: 0,6211.

El propio artefacto marca este resultado como exploratorio porque las probabilidades oracle se habían inspeccionado antes del seguimiento, aunque el umbral se derivó sólo de TRAIN.

### 10.3 Evaluación compacta sobre VALIDATION

Se calibró en particiones disjuntas de TRAIN y se evaluaron los 742 pares intactos de VALIDATION como ATTACK frente a NO_ATTACK.

| Métrica | Resultado |
| --- | ---: |
| Attack precision | 0,2460 |
| Attack recall | 0,4694 |
| Attack F1 | 0,3228 |
| Attack correctos | 46/98 |
| Macro-F1 binario | 0,5809 |
| Balanced accuracy | 0,6252 |
| Accuracy | 0,7399 |
| AUC | 0,6761 |

La matriz produjo 141 falsos positivos entre 644 NO_ATTACK. Kev mostró señal Attack, pero su precisión era insuficiente para insertar relaciones automáticamente sin una política adicional.

## 11. Modelos raruidol para Argument Relation Identification

Se evaluaron modelos oficiales sin modificar el pipeline principal y sobre los mismos 12 pares oracle.

| Modelo | Support F1 | Attack F1 | Attack detectados | Macro-F1 S/A | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ArgumentMining-MultiLD-ARI` | 0,7368 | 0,0000 | 0/3 | 0,3684 | 0,5833 |
| `ArgumentMining-EN-ARI-AIF-RoBERTa_L` | 0,6667 | 0,0000 | 0/3 | 0,3333 | 0,4167 |
| `ArgumentMining-EN-ARI-Debate` | 0,8235 | 0,8000 | 2/3 | 0,8118 | 0,7500 |

English Debate fue el primer modelo de esta familia que detectó Attack en los pares oracle.

### 11.1 English Debate sobre VALIDATION completo

Artefacto: [metrics.json](../experiments/raruidol_ari_attack_oracle/validation_oracle/metrics.json).

| Clase | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| NONE | 0,5543 | 0,1375 | 0,2203 |
| SUPPORT | 0,3926 | 0,8901 | 0,5448 |
| ATTACK | 0,6129 | 0,1939 | 0,2946 |

- Attack correctos: **19/98**.
- Attack -> Support: 66.
- Attack -> None: 13.
- Predicciones Attack: 31, de las cuales 19 correctas y 12 falsas.
- Macro-F1 Support/Attack: 0,4197.
- Macro-F1 de tres clases: 0,3532.
- Accuracy: 0,4218.

El modelo tiene precisión Attack relativamente alta, pero recall bajo y un sesgo fuerte hacia Support. Su utilidad potencial es la de detector conservador complementario, no la de backend ternario general para CasiMedicos.

### 11.2 Fusión oracle RelationAgent + English Debate

Regla:

```text
si RelationAgent = NONE y English Debate = ATTACK:
    resultado = ATTACK
en cualquier otro caso:
    conservar RelationAgent
```

No se sobrescribieron Support. Sobre los 12 pares oracle:

| Métrica | RelationAgent | Fusión |
| --- | ---: | ---: |
| Support F1 | 1,0000 | 1,0000 |
| Attack precision | 0,0000 | 1,0000 |
| Attack recall | 0,0000 | 0,6667 |
| Attack F1 | 0,0000 | 0,8000 |
| Macro-F1 S/A | 0,5000 | 0,9000 |
| Accuracy | 0,7500 | 0,9167 |

Se corrigieron los Attack de `235_107` y `266_138`; `274_73` permaneció como NONE. No hubo regresiones en los nueve Support. Este diagnóstico no contiene NONE gold y no mide el riesgo de insertar Attack en pares no relacionados.

## 12. Evaluación downstream del DecisionAgent

Se implementaron cuatro condiciones con aislamiento de gold:

- `CASE_ONLY`: caso, pregunta y opciones;
- `CASE_EVIDENCE`: lo anterior y EvidenceRecords;
- `CASE_PROPOSITIONS`: lo anterior y proposiciones;
- `CASE_XAIF`: lo anterior y serialización del grafo xAIF con provenance.

El caso, la pregunta y las opciones son entradas separadas del xAIF. El gold se abre únicamente después de generar las predicciones.

### 12.1 Piloto de 20 casos con `gpt-4.1-mini`

| Condición | Correctas | Total | Accuracy |
| --- | ---: | ---: | ---: |
| CASE_ONLY | 18 | 20 | 0,9000 |
| CASE_EVIDENCE | 19 | 20 | 0,9500 |
| CASE_PROPOSITIONS | 19 | 20 | 0,9500 |
| CASE_XAIF | 19 | 20 | 0,9500 |

### 12.2 Evaluación congelada de 53 casos

Modelo: `gpt-4.1-mini`; temperatura 0; mismos prompts y evaluator.

| Condición | Correctas | Total | Accuracy |
| --- | ---: | ---: | ---: |
| CASE_ONLY | 47 | 53 | 0,8868 |
| CASE_EVIDENCE | 49 | 53 | 0,9245 |
| CASE_PROPOSITIONS | 49 | 53 | 0,9245 |
| CASE_XAIF | 49 | 53 | 0,9245 |

Transiciones:

- CASE_ONLY incorrecto -> EVIDENCE correcto: 3 casos (`235_107`, `296_17`, `266_138`);
- CASE_ONLY correcto -> EVIDENCE incorrecto: 1 (`231_180`);
- EVIDENCE incorrecto -> PROPOSITIONS correcto: 1 (`597_180`);
- EVIDENCE correcto -> PROPOSITIONS incorrecto: 1 (`159_111`);
- PROPOSITIONS -> XAIF: ninguna corrección ni regresión.

En 47 casos las cuatro condiciones produjeron la misma opción; en seis cambió alguna predicción. Evidence mejoró 3,77 puntos porcentuales respecto a CASE_ONLY. Propositions y xAIF no mejoraron el agregado respecto a Evidence.

Se registraron dos fallos fatales del pipeline y 36 incidencias parciales en 28 casos: diez HTTP 503, cuatro HTTP 500 y 22 ausencias de evaluación de evidencia por un agente. No hubo errores del DecisionAgent.

Estos resultados son descriptivos. Con 53 casos y diferencias de dos aciertos no justifican todavía una afirmación definitiva de superioridad.

## 13. Experimento downstream con módulo Attack, en curso

El experimento actual repite los mismos 53 casos y las cuatro condiciones. Reutiliza los pares candidatos dirigidos ya generados. English Debate se aplica con la revisión fijada `56f9c3dd394fac5168f56ba21c531aa6f4011a06` y la misma regla conservadora de fusión:

```text
SARIM NONE -> ATTACK sólo cuando English Debate predice ATTACK
```

- No elimina relaciones existentes.
- No sobrescribe Support ni Attack de SARIM.
- Sólo cambia materialmente `CASE_XAIF`; las otras tres condiciones son controles repetidos.
- No usa gold para clasificar ni construir el grafo.
- Los runs originales no se modifican.

El preflight completo determinó:

| Magnitud | Total previsto |
| --- | ---: |
| Casos | 53 |
| Pares candidatos | 19.746 |
| SARIM Support | 9.392 |
| SARIM None | 9.873 |
| SARIM Attack | 481 |

**Snapshot provisional a las 16:53 CEST:**

- 41 casos terminaron la fase Attack;
- el caso 42 estaba en ejecución;
- 15.584 candidatos clasificados;
- 98 nuevas relaciones CA insertadas;
- 21 casos contenían al menos una inserción;
- la fase DecisionAgent todavía no había comenzado;
- no existían métricas clínicas finales.

Este snapshot sólo documenta progreso técnico. No debe interpretarse como resultado experimental. Los resultados finales deberán incorporarse desde `summary.json` cuando termine la ejecución.

## 14. Trazabilidad y validez estructural

El framework limpio `AAMAS_FINAL` implementó ports/adapters, contratos canónicos, `traceability.json`, `run_manifest.json` y un validador determinista. En el run existente `107_206` se obtuvo:

- `traceability_rate = 1,0`;
- 19 proposiciones externas;
- 19/19 enlazadas a EvidenceRecord;
- 19/19 enlazadas al pasaje;
- 19/19 enlazadas a fuente original;
- 19/19 enlazadas al agente/herramienta de recuperación.

Esto demuestra completitud de provenance para ese run. No demuestra corrección semántica de las etiquetas Support/Attack; ambos conceptos se evalúan por separado.

También se añadió una visualización SVG del contexto real de `CASE_XAIF`. La figura mantiene caso/pregunta/opciones fuera del grafo y proyecta exclusivamente I-nodes, RA, CA y provenance existentes.

## 15. Síntesis de hallazgos

1. La recuperación y normalización MCP/RAG producen evidencia trazable y permiten conservar fallos parciales sin perder el caso completo.
2. DSG y SPG son backends ligeros y reproducibles. SPG actúa principalmente como transformación estructural en los datos observados.
3. SARIM genera grafos válidos, pero su semántica no está alineada de forma fiable con Attack clínico y no recibe pregunta u opciones.
4. El problema de Attack tiene dos partes: generación de candidatos y clasificación. Un buen resultado oracle no resuelve candidate generation.
5. RelationAgent recuperó todos los Support oracle, pero ningún Attack.
6. AttackAgent recuperó 2/3 Attack oracle y fracasó al pasar a all-pairs, con 90 falsos positivos y 0 verdaderos positivos.
7. DistilRoBERTa con 180 ejemplos no aprendió Attack. Esto no invalida un entrenamiento completo con todo TRAIN.
8. Kev mostró señal Attack tras calibración, pero con demasiados falsos positivos sobre VALIDATION para insertarlo directamente.
9. English Debate detectó 2/3 Attack oracle y 19/98 en VALIDATION, con mejor precisión Attack que Kev y recall menor.
10. La fusión conservadora RelationAgent + English Debate mejoró el diagnóstico oracle sin dañar Support, pero todavía necesita validación downstream/all-pairs.
11. Evidence mejoró la selección clínica respecto a CASE_ONLY en el conjunto de 53 casos. Propositions y xAIF igualaron a Evidence, sin mejora adicional observable.
12. El experimento actual comprobará si añadir Attack al xAIF cambia el resultado downstream. Hasta que termine no puede afirmarse que el módulo beneficie al sistema completo.

## 16. Limitaciones metodológicas

- El conjunto oracle contiene sólo tres Attack; sus métricas tienen alta varianza.
- El diagnóstico oracle proporciona los extremos correctos y no evalúa candidate generation.
- CasiMedicos-Arg anota relaciones en el texto del caso, mientras que el grafo end-to-end se construye principalmente sobre evidencia externa recuperada. No existe gold directo para esas nuevas relaciones externas.
- La comparación downstream usa accuracy de respuesta y no prueba que cada relación intermedia sea semánticamente correcta.
- `temperature=0` reduce variabilidad, pero una API remota no garantiza determinismo bit a bit.
- Los errores de fuentes y servicios externos afectan cobertura y reproducibilidad.
- El experimento DistilRoBERTa fue un smoke test de una época con 180 ejemplos, no el experimento supervisado completo inicialmente diseñado.
- El resultado favorable de English Debate en 12 pares no basta para recomendarlo sin estudiar falsos positivos en candidatos reales.
- Las cifras de diferentes tablas no deben mezclarse: algunas usan tres clases, otras una tarea binaria Attack/NO_ATTACK y otras accuracy clínica.

## 17. Artefactos principales

| Área | Artefacto |
| --- | --- |
| Pipeline 402_183 | [`runs/402_183/20260923T213920Z`](../runs/402_183/20260923T213920Z/) |
| RelationAgent oracle | [`oracle_relation_pilot_after_5`](../outputs/agentic_argument_construction/oracle_relation_pilot_after_5/) |
| CandidateRelationAgent | [`candidate_relation_pilot_5`](../outputs/agentic_argument_construction/candidate_relation_pilot_5/) |
| AttackAgent oracle/all-pairs | [`agentic_argument_construction`](../outputs/agentic_argument_construction/) |
| Clasificador supervisado | [`casimedicos_relation_classifier`](../experiments/casimedicos_relation_classifier/) |
| Kev oracle | [`kev_attack_oracle`](../experiments/kev_attack_oracle/) |
| Kev validación | [`kev_attack_compact_validation`](../experiments/kev_attack_compact_validation/) |
| raruidol oracle/validation | [`raruidol_ari_attack_oracle`](../experiments/raruidol_ari_attack_oracle/) |
| Fusión oracle | [`raruidol_ari_attack_fusion_oracle`](../experiments/raruidol_ari_attack_fusion_oracle/) |
| Evaluación downstream congelada | [`validation55_frozen_gpt41mini_20260928`](../runs/decision_evaluation/validation55_frozen_gpt41mini_20260928/) |
| Experimento Attack en curso | [`validation53_attack_english_debate_20261003T123559Z`](../runs/decision_evaluation/validation53_attack_english_debate_20261003T123559Z/) |
| Framework limpio y trazabilidad | [`AAMAS_FINAL`](../AAMAS_FINAL/) |

## 18. Actualización pendiente cuando termine el experimento actual

Para cerrar esta memoria deberán añadirse, sin cambiar el protocolo después de observarlos:

1. casos completados y fallidos;
2. número total de Attack añadidos y casos afectados;
3. accuracy de las cuatro condiciones;
4. correcciones y regresiones entre condiciones consecutivas;
5. comparación pareada de `CASE_XAIF` anterior frente a `CASE_XAIF` con Attack;
6. IDs donde cambió la predicción;
7. errores parciales y tiempo total;
8. una conclusión limitada sobre utilidad downstream, separada de la corrección intrínseca de las relaciones.

