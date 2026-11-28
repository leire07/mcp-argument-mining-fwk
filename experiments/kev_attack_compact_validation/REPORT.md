# Kev compacto para detección binaria de ATTACK

## Pregunta experimental

¿Mejora Kev al presentar `SOURCE` y `TARGET` dentro del `state` corto, trasladar
las instrucciones y ejemplos a la rama de pregunta y calibrar el umbral
exclusivamente con TRAIN?

La evaluación es binaria:

- `ATTACK` conserva su etiqueta.
- `SUPPORT` y `NONE` se agrupan como `NO_ATTACK`.

## Procedimiento

Se mantuvieron `jaredpalmer/kev-0.8b`, los seis ejemplos fijos del primer y la
dirección `SOURCE -> TARGET`. No se entrenó el modelo.

### 1. Formato compacto

El `state` contiene únicamente:

```text
SOURCE: ...
TARGET: ...
```

La definición de ATTACK y los seis ejemplos TRAIN se colocan en
`question.instructions`. Se compararon dos interfaces oficiales de Kev:

- `compact_noul`: pregunta binaria sí/no.
- `compact_choice`: elección explícita entre `ATTACK` y `NO_ATTACK`, siempre en
  ese orden.

Todas las peticiones se codificaron con los límites de entrenamiento oficiales:
384 tokens de estado y 1.024 tokens para la fila completa. En validation el
máximo observado fue 121 tokens de estado y 467 tokens totales.

### 2. Selección con TRAIN

Con `seed=42` se seleccionaron 40 ejemplos de 40 casos distintos:

- 20 ATTACK;
- 10 SUPPORT;
- 10 NONE.

Los casos del primer quedaron excluidos. Para cada variante se eligió un umbral
usando sólo esta partición y se compararon macro-F1 y AUC.

| Variante | Attack F1 | Macro-F1 | AUC |
|---|---:|---:|---:|
| `compact_noul` | 0,7895 | **0,7995** | **0,8525** |
| `compact_choice` | 0,7568 | 0,7737 | 0,8375 |

Se congeló `compact_noul` antes de continuar.

### 3. Calibración con TRAIN independiente

Se utilizaron otros 60 ejemplos de 60 casos distintos, sin compartir casos con
el primer ni con selección:

- 30 ATTACK;
- 15 SUPPORT;
- 15 NONE.

El umbral que maximizó el macro-F1 binario fue:

```text
0.3312741070985794
```

En esta partición, Attack F1 fue `0,6250`, macro-F1 `0,6875` y AUC `0,6433`.
Después se congelaron tanto la variante como el umbral.

### 4. Evaluación única en VALIDATION

Se evaluaron las 742 filas intactas:

- 98 ATTACK;
- 273 SUPPORT;
- 371 NONE;
- 55 casos.

No se usó validation durante selección o calibración. No se usaron los doce
pares oracle ni TEST.

## Resultado final en VALIDATION

| Clase | Precision | Recall | F1 |
|---|---:|---:|---:|
| ATTACK | **0,2460** | **0,4694** | **0,3228** |
| NO_ATTACK | 0,9063 | 0,7811 | 0,8390 |

- Macro-F1: **0,5809**
- Balanced accuracy: **0,6252**
- Accuracy: **0,7399**
- AUC: **0,6761**
- ATTACK correctamente detectados: **46/98**
- ATTACK no detectados: **52/98**
- Falsos positivos: **141/644**

Matriz de confusión, con filas y columnas `[ATTACK, NO_ATTACK]`:

```text
[[ 46,  52],
 [141, 503]]
```

Desglose por etiqueta original:

| Gold original | Predicho ATTACK | Predicho NO_ATTACK |
|---|---:|---:|
| ATTACK | 46 | 52 |
| SUPPORT | 54 | 219 |
| NONE | 87 | 284 |

## Coste e integridad

- Tiempo total, incluyendo selección, calibración y validation: 4.702,58 s
  (78,38 min).
- RAM máxima del proceso: 3,44 GiB.
- Dispositivo: CPU, `float32`.
- Solapamiento de casos TRAIN/VALIDATION: 0.
- Solapamiento de casos entre primer, selección y calibración: 0.
- Filas de validation conservadas: 742/742.
- Oracle utilizado: no.
- TEST utilizado: no.
- Pipeline principal modificado: no.

## Conclusión

El formato compacto mejora sustancialmente la capacidad de Kev para recuperar
ATTACK: en una evaluación completa y no usada para ajustar decisiones detecta
46 de 98 casos, por lo que existe señal real y `Attack F1 > 0`.

El resultado sigue siendo insuficiente como detector definitivo. La precisión
de ATTACK es sólo 0,246 porque produce 141 falsos positivos. La siguiente
comparación útil es el baseline supervisado CPU de TF-IDF de palabras y
caracteres con regresión logística o Linear SVM, entrenado con todo TRAIN. Esto
permitirá saber si un modelo sencillo adaptado a CasiMedicos supera a Kev antes
de invertir en otro Transformer.
