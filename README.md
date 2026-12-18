# SVM vs. QSVM: Análisis experimental de ventajas y limitaciones del aprendizaje automático cuántico

## Descripción del proyecto

Este proyecto presenta un análisis comparativo entre las máquinas de vectores de soporte clásicas (SVM) y las máquinas de vectores de soporte con kernel cuántico (QSVM), con el propósito de investigar las posibles ventajas de la computación cuántica en problemas de clasificación.

Se evalúan el rendimiento predictivo, la eficiencia computacional y la escalabilidad de ambos modelos utilizando conjuntos de datos reales y sintéticos. Adicionalmente, se realizan experimentos sobre hardware cuántico real mediante IBM Quantum Platform.

## Pregunta de investigación

¿Bajo qué condiciones los kernels cuánticos pueden ofrecer ventajas predictivas frente a los kernels clásicos y cuál es el coste computacional asociado a su implementación?

## Objetivos

- Comparar el rendimiento predictivo de un SVM clásico y un QSVM.
- Analizar la complejidad computacional y los tiempos de ejecución.
- Evaluar la escalabilidad de ambos modelos.
- Estudiar la influencia del entrelazamiento y la profundidad de los circuitos cuánticos.
- Identificar escenarios favorables para el aprendizaje automático cuántico.
- Analizar el efecto del ruido en hardware cuántico real.

## Tecnologías utilizadas

- Python
- Qiskit
- Qiskit Machine Learning
- Qiskit IBM Runtime
- IBM Quantum Platform
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Jupyter Notebook

## Conjuntos de datos

### 1. Default of Credit Card Clients

Dataset obtenido del [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), que contiene información financiera y demográfica de clientes de tarjetas de crédito en Taiwán.

El objetivo consiste en predecir el incumplimiento de las obligaciones crediticias de los clientes.

| Característica | Descripción |
|---|---|
| Observaciones | 30.000 |
| Variables predictoras originales | 23 |
| Variables seleccionadas | 4 |
| Tipo de problema | Clasificación binaria |
| Cumplimiento | 77,88 % |
| Incumplimiento | 22,12 % |

Mediante análisis exploratorio e ingeniería de características se seleccionaron cuatro indicadores financieros:

- `meses_en_mora`: frecuencia de retrasos en los pagos.
- `tendencia_mora`: evolución temporal de la morosidad.
- `utilizacion_maxima`: proporción máxima del crédito utilizado.
- `pago_promedio`: promedio de los pagos realizados.

### 2. Ad Hoc Dataset

Conjunto de datos sintético generado mediante Qiskit Machine Learning, cuya estructura está relacionada con la representación de características mediante circuitos cuánticos.

Su incorporación permite estudiar escenarios favorables para los kernels cuánticos y contrastar los resultados obtenidos sobre datos reales.

## Metodología

### Análisis exploratorio de datos (EDA)

- Exploración y comprensión de las variables.
- Análisis de correlaciones.
- Ingeniería y selección de características.
- Tratamiento del desbalance mediante ponderación de clases.
- División estratificada de los datos.
- Estandarización de las características.

### Implementación del SVM clásico

Se implementó un clasificador SVM utilizando un kernel de función de base radial (RBF).

$$
K(x_i,x_j)=\exp(-\gamma\|x_i-x_j\|^2)
$$

La matriz del kernel se calculó explícitamente para evaluar de manera independiente su coste computacional y facilitar la comparación con el modelo cuántico.

### Implementación del QSVM

Se implementó un modelo híbrido cuántico-clásico mediante circuitos cuánticos parametrizados que permiten transformar las características clásicas en estados cuánticos.

$$
|\phi(x)\rangle=U_{\phi}(x)|0\rangle^{\otimes n}
$$

La similitud entre las observaciones se calculó mediante la fidelidad entre estados cuánticos.

$$
K_Q(x_i,x_j)=|\langle\phi(x_i)|\phi(x_j)\rangle|^2
$$

Posteriormente, la matriz del kernel cuántico se utilizó como entrada de un clasificador SVM clásico con kernel precalculado.

### Arquitectura del modelo

```text
                Datos de entrada
                       │
                       ▼
                Preprocesamiento
                       │
           ┌───────────┴───────────┐
           ▼                       ▼
      SVM clásico                 QSVM
           │                       │
           ▼                       ▼
       Kernel RBF          Quantum Feature Map
           │                       │
           │                       ▼
           │               Cálculo de fidelidad
           │                       │
           ▼                       ▼
    Matriz de kernel        Matriz de kernel
           │                       │
           ▼                       ▼
          SVC                     SVC
           │                       │
           └───────────┬───────────┘
                       ▼
            Evaluación comparativa
```

## Experimentos realizados

| Experimento | Propósito |
|---|---|
| Comparación inicial SVM vs. QSVM | Establecer una referencia de rendimiento |
| Escalabilidad | Evaluar el comportamiento al aumentar el tamaño de entrenamiento |
| Entrelazamiento | Comparar diferentes conexiones entre qubits |
| Profundidad del circuito | Estudiar el efecto del número de repeticiones |
| Optimización de hiperparámetros | Mejorar el rendimiento predictivo |
| Dataset sintético Ad Hoc | Identificar escenarios favorables al kernel cuántico |
| Hardware cuántico real | Evaluar las diferencias entre simulación y ejecución física |

## Métricas de evaluación

### Rendimiento predictivo

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision
- Matriz de confusión

### Rendimiento computacional

- Tiempo de construcción del kernel.
- Tiempo de entrenamiento.
- Tiempo de predicción.
- Tiempo de transpilación.
- Tiempo total de ejecución.
- Memoria utilizada por las matrices del kernel.
- Número de vectores de soporte.
- Profundidad del circuito.
- Número de qubits y compuertas cuánticas.

## Resultados experimentales

### 1. Escalabilidad

Se realizaron 40 entrenamientos utilizando cuatro tamaños de muestra y cinco semillas aleatorias para cada modelo.

| Clientes de entrenamiento | SVM clásico | QSVM |
|---:|---:|---:|
| 320 | 67,10 % | 65,54 % |
| 640 | 67,38 % | 65,95 % |
| 1.280 | 67,64 % | 66,89 % |
| 2.560 | 68,02 % | 67,41 % |

Los resultados corresponden al promedio de Balanced Accuracy.

Se observó una reducción de la diferencia de rendimiento entre ambos modelos conforme aumentó el tamaño del conjunto de entrenamiento.

### 2. Evaluación del modelo inicial

La evaluación final del experimento inicial se realizó sobre 5.920 clientes reservados para prueba.

| Métrica | SVM clásico | QSVM |
|---|---:|---:|
| Balanced Accuracy | 69,89 % | 69,26 % |
| Precision | 46,99 % | 46,77 % |
| Recall | 58,52 % | 56,91 % |
| F1-score | 52,13 % | 51,34 % |
| ROC-AUC | 75,19 % | 73,79 % |
| Average Precision | 46,27 % | 43,62 % |

### 3. Influencia del entrelazamiento

| Feature Map | Profundidad | Compuertas CX | Balanced Accuracy |
|---|---:|---:|---:|
| ZFeatureMap | 2 | 0 | 71,04 % |
| ZZFeatureMap lineal | 11 | 6 | 67,92 % |
| ZZFeatureMap circular | 14 | 8 | 66,68 % |
| ZZFeatureMap completo | 17 | 12 | 67,87 % |

Los resultados de validación muestran que incrementar las conexiones entre qubits no garantiza una mejora en el rendimiento predictivo.

### 4. Optimización de hiperparámetros

Se evaluaron 36 configuraciones por familia de clasificadores y conjunto de datos mediante validación cruzada estratificada de tres pliegues.

| Dataset | SVM clásico | QSVM |
|---|---:|---:|
| Default of Credit Card Clients | 69,24 % | **69,63 %** |
| Ad Hoc | 90,91 % | **100,00 %** |

Los valores corresponden a Balanced Accuracy bajo el protocolo experimental de optimización.

En el conjunto sintético Ad Hoc, el QSVM obtuvo una ventaja predictiva de **9,09 puntos porcentuales** sobre el SVM clásico.

En el conjunto crediticio, el QSVM optimizado superó al modelo clásico en cuatro de las cinco semillas evaluadas, con una ventaja promedio de 0,09 puntos porcentuales. Esta diferencia es pequeña y sensible a la muestra seleccionada.

### 5. Rendimiento computacional

Para el experimento inicial con 2.560 clientes de entrenamiento se obtuvieron los siguientes tiempos medianos:

| Recurso | SVM clásico | QSVM simulado |
|---|---:|---:|
| Tiempo de entrenamiento | 0,235 s | 2,637 s |
| Tiempo total con validación | 0,288 s | 3,580 s |
| Memoria del kernel | 50 MiB | 50 MiB |

El entrenamiento del QSVM simulado requirió aproximadamente 11 veces más tiempo que el SVM clásico en esta configuración.

## Experimentación en hardware cuántico real

Se realizaron pruebas mediante IBM Quantum Platform para contrastar las fidelidades teóricas con las obtenidas en un procesador cuántico físico.

| Parámetro | Configuración |
|---|---|
| Backend | `ibm_kingston` |
| Feature Map | ZZFeatureMap |
| Entrelazamiento | Lineal |
| Qubits utilizados | 4 |
| Circuitos ejecutados | 6 |
| Shots por circuito | 512 |
| Mediciones totales | 3.072 |
| Profundidad transpilada | 71 |
| Job ID | `dcioaq9kg2os73ejv9kg` |

### Comparación de fidelidades

| Par de estados | Simulación ideal | IBM Kingston |
|---|---:|---:|
| AA | 100,00 % | 92,97 % |
| AB | 77,92 % | 68,16 % |
| AC | 6,78 % | 7,81 % |
| BB | 100,00 % | 93,95 % |
| BC | 2,54 % | 1,56 % |
| CC | 100,00 % | 93,55 % |

Se obtuvo un error absoluto medio de 5,22 puntos porcentuales entre las fidelidades ideales y experimentales.

La ejecución física permitió estudiar seis entradas del kernel cuántico y observar las desviaciones asociadas al ruido del hardware y al número finito de mediciones. El entrenamiento completo de los clasificadores se realizó mediante simulación local.

## Estructura del proyecto

```text
SVM-vs-QSVM/
├── proyecto.ipynb
├── experimentos.ipynb
├── escalabilidad.ipynb
├── Informe_experimental.pdf
└── README.md
```

| Archivo | Descripción |
|---|---|
| [proyecto.ipynb](proyecto.ipynb) | Análisis exploratorio, ingeniería de características, implementación de los modelos y evaluación inicial. |
| [experimentos.ipynb](experimentos.ipynb) | Experimentos adicionales, optimización de hiperparámetros, dataset sintético y resultados de IBM Quantum. |
| [escalabilidad.ipynb](escalabilidad.ipynb) | Análisis complementario de escalabilidad y rendimiento computacional. |
| [Informe_experimental.pdf](Informe_experimental.pdf) | Informe académico de los resultados del experimento inicial. |

## Instalación y ejecución

### 1. Clonar el repositorio

```bash
git clone https://github.com/malec01/SVM-vs-QSVM.git
cd SVM-vs-QSVM
```

### 2. Crear un entorno virtual

```bash
python -m venv .venv
```

### 3. Activar el entorno virtual

**Windows**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux y macOS**

```bash
source .venv/bin/activate
```

### 4. Instalar las dependencias

```bash
pip install numpy pandas matplotlib seaborn scikit-learn ucimlrepo jupyter ipykernel pylatexenc threadpoolctl
```

```bash
pip install qiskit==2.6.3
```

Para generar nuevamente los datos sintéticos o ejecutar circuitos adicionales en IBM Quantum:

```bash
pip install qiskit-machine-learning==0.9.1 qiskit-ibm-runtime==0.52.1
```

### 5. Ejecutar los notebooks

```bash
jupyter notebook
```

Se recomienda ejecutar los archivos en el siguiente orden:

1. `proyecto.ipynb`
2. `escalabilidad.ipynb`
3. `experimentos.ipynb`

Los resultados experimentales de IBM Quantum y los datos sintéticos se encuentran almacenados en el notebook correspondiente, permitiendo su análisis sin consumir tiempo adicional de procesamiento cuántico.

Para realizar nuevas ejecuciones sobre hardware físico se requiere una cuenta activa en IBM Quantum Platform.

## Conclusiones

Los resultados evidencian que el rendimiento de los kernels cuánticos depende de la estructura de los datos, la estrategia de codificación, la arquitectura del circuito y la configuración de los hiperparámetros.

En el conjunto de datos crediticio, ambos modelos presentaron un rendimiento predictivo similar. En el conjunto sintético Ad Hoc, el QSVM consiguió clasificar correctamente todas las observaciones de prueba, evidenciando una ventaja predictiva en un escenario favorable a su representación matemática.

Adicionalmente, los experimentos realizados en hardware cuántico real permitieron estudiar las limitaciones asociadas al ruido y a la ejecución física de circuitos cuánticos.

El proyecto demuestra el potencial del aprendizaje automático cuántico en escenarios específicos de clasificación. Sin embargo, los resultados obtenidos no permiten establecer una ventaja computacional cuántica general frente a los algoritmos clásicos.

## Trabajo futuro

- Evaluar circuitos cuánticos con un mayor número de qubits.
- Explorar nuevas estrategias de codificación de datos.
- Implementar técnicas de mitigación de errores.
- Evaluar otros conjuntos de datos reales.
- Construir matrices de kernel completas utilizando hardware cuántico real.
- Estudiar la relación entre profundidad, expresividad y generalización de los modelos cuánticos.

## Referencias

- [UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- [IBM Quantum Platform](https://quantum.cloud.ibm.com/)
- [Qiskit Documentation](https://quantum.cloud.ibm.com/docs/)
- [Qiskit Machine Learning](https://qiskit-community.github.io/qiskit-machine-learning/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Havlíček et al. (2019). Supervised learning with quantum-enhanced feature spaces. Nature.](https://doi.org/10.1038/s41586-019-0980-2)

---

Proyecto académico desarrollado en el marco de la asignatura de Computación Cuántica.

**Autora:** [@malec01](https://github.com/malec01)