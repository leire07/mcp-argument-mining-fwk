# Kev ATTACK — calibración del umbral con TRAIN

## Objetivo

Comprobar si el fallo del experimento original (0/3 ATTACK con el umbral 0,5)
se debía en parte a una mala calibración de la probabilidad, sin cambiar el
modelo, el prompt, el primer ni los doce pares oracle.

## Procedimiento fijado antes de la ejecución

1. Se reutilizó `jaredpalmer/kev-0.8b`, su temperatura oficial y exactamente el
   mismo prompt y los mismos seis ejemplos del primer del experimento original.
2. Se tomó exclusivamente el split TRAIN limpio de CasiMedicos-Arg.
3. Se excluyeron los seis casos que aportan ejemplos al primer.
4. Con `seed=42` se seleccionaron 30 relaciones ATTACK y 30 relaciones SUPPORT.
   SUPPORT representa `NO_ATTACK` porque los negativos oracle también son
   relaciones Support. Se seleccionó como máximo una relación por caso: los 60
   ejemplos proceden de 60 casos distintos.
5. Para cada relación se calculó `p(ATTACK)` con el mismo formato de entrada del
   experimento original.
6. Se evaluaron puntos de corte situados entre puntuaciones consecutivas. El
   criterio declarado fue máximo macro-F1 binario; los desempates se resolvieron
   por balanced accuracy, cercanía a 0,5 y, finalmente, el umbral más alto.
7. Se congeló el umbral resultante y se aplicó a las probabilidades ya guardadas
   de los doce pares oracle. No fue necesario repetir esas inferencias.

No se usaron validation ni test para calibrar. No se modificó el pipeline
principal.

## Umbral y resultado de calibración

- Umbral original: `0.5`
- Umbral aprendido con TRAIN: `0.361793652176857`
- Muestra: 30 ATTACK + 30 NO_ATTACK, 60 casos únicos
- ATTACK en calibración: P `0.6071`, R `0.5667`, F1 `0.5862`
- NO_ATTACK en calibración: P `0.5938`, R `0.6333`, F1 `0.6129`
- Macro-F1 de calibración: `0.5996`
- AUC de ranking de calibración: `0.6222`
- Matriz de confusión: `[[17, 13], [11, 19]]`, filas y columnas
  `[ATTACK, NO_ATTACK]`

Estas métricas describen la propia muestra usada para seleccionar el umbral y
no constituyen una evaluación independiente.

## Resultado sobre los doce pares oracle

| Métrica | Umbral 0,5 | Umbral calibrado |
|---|---:|---:|
| ATTACK precision | 0,0000 | 0,5000 |
| ATTACK recall | 0,0000 | 0,3333 |
| ATTACK F1 | 0,0000 | 0,4000 |
| NO_ATTACK precision | 0,7500 | 0,8000 |
| NO_ATTACK recall | 1,0000 | 0,8889 |
| NO_ATTACK F1 | 0,8571 | 0,8421 |
| Macro-F1 | 0,4286 | 0,6211 |
| Accuracy | 0,7500 | 0,7500 |

Matriz de confusión calibrada, con filas y columnas
`[ATTACK, NO_ATTACK]`: `[[1, 2], [1, 8]]`.

- ATTACK gold: **3**
- ATTACK detectados: **1/3**
- ATTACK no detectados: **2/3**
- Falsos positivos entre Support: **1/9**
- AUC de ranking: **0.9259**

El ATTACK detectado es el par 5 del caso `235_107`: la afirmación de que el
paciente con anemia aplásica grave no es candidato a trasplante alogénico por
edad frente a la opción de quimioterapia y trasplante autólogo. Su puntuación
fue `0.383620`.

El falso positivo es el par 10 del caso `13_150`: el texto que describe el
tratamiento quirúrgico frente a una proposición que combina la prueba de imagen
y ese tratamiento. Su puntuación fue `0.378759`.

## Coste

- Inferencia de los 60 ejemplos: `531.43 s`
- Tiempo total: `547.84 s` (9 min 8 s)
- RAM máxima del proceso: `3.45 GiB`
- Dispositivo: CPU, `float32`

## Interpretación

Kev sí contiene cierta señal para ordenar estos pares: el AUC oracle es alto y
el umbral aprendido sin usar los doce gold recupera por primera vez un ATTACK.
Sin embargo, la separación en TRAIN es modesta y, en oracle, sólo se detecta
uno de tres ATTACK a costa de un falso positivo. El resultado es **prometedor
pero insuficiente** y no permite presentar Kev como clasificador fiable.

Además, las puntuaciones de los doce pares ya se habían inspeccionado antes de
este seguimiento. Aunque el umbral procede sólo de TRAIN, este resultado debe
considerarse exploratorio y no una evaluación confirmatoria nueva.
