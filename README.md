# ECG Arrhythmia Classification

**Autores:** Amaia Santesteban Nedderhoff · Pablo Cano Plasencia

---

## Descripción del proyecto

Este proyecto implementa un pipeline completo de clasificación automática de arritmias cardiacas a partir de señales ECG, usando la **base de datos MIT-BIH Arrhythmia** (48 grabaciones de 30 minutos, 360 Hz, dos derivaciones). El objetivo es detectar y caracterizar latidos anómalos siguiendo el estándar clínico **AAMI EC57**, evaluado con el protocolo inter-paciente más exigente de la literatura.

Se comparan dos representaciones de la señal:

| Enfoque | Notebook | Modelo | Descripción |
|---|---|---|---|
| Scalogram (CWT) | `03` | ResNet18 + RR branch | Imagen tiempo-frecuencia de cada latido → red convolucional preentrenada |
| Señal 1D raw | `04` | ECGNet1D + RR branch | Ventana de 250 muestras directa → CNN 1D entrenada desde cero |

Ambos modelos comparten exactamente el mismo protocolo de evaluación, por lo que sus resultados son **directamente comparables**.

---

## Flujo de notebooks

Los notebooks están diseñados para leerse en orden. Cada uno construye sobre el anterior:

```
01_exploratory_data_analysis.ipynb
    │  Exploración de la base de datos MIT-BIH: distribución de clases,
    │  morfología de señales, estadísticas por registro.
    ▼
02_preprocessing_visualization.ipynb
    │  Visualización del pipeline de preprocesado (filtros, detección QRS).
    │  Incluye un clasificador MLP prototipo con split INTRA-paciente
    │  (resultado 98.3% — NO comparable con notebooks 03/04, ver aviso).
    ▼
03_scalogram_modeling.ipynb
    │  Pipeline completo: scalograma CWT → ResNet18 + features RR →
    │  pipeline de dos etapas (binario + 3 clases) con split INTER-paciente.
    ▼
04_1d_cnn_modeling.ipynb
       Pipeline idéntico pero con CNN 1D sobre señal cruda.
       Comparativa final con el enfoque scalogram.
```

> **Nota importante:** El split inter-paciente (DS1/DS2, de Chazal et al. 2004) usado en los notebooks 03 y 04 es **mucho más riguroso** que el split aleatorio usado en el notebook 02. Los resultados de los notebooks 03 y 04 son los resultados principales del proyecto.

---

## Clases AAMI EC57

| Clase | Nombre | Descripción | Frecuencia en MIT-BIH |
|---|---|---|---|
| **N** | Normal | Latido sinusal normal | ~88% |
| **S** | Supraventricular | Extrasístole supraventricular (QRS casi normal, ritmo prematuro) | ~2% |
| **V** | Ventricular | Extrasístole ventricular (QRS ancho y aberrante) | ~7% |
| **F** | Fusión | Latido de fusión (N + V simultáneos) | ~1% |
| **Q** | Desconocido | Marcapasos / no clasificable | <0.1% |

---

## Resultados

### Detección binaria (Normal vs Arritmia) — DS2, inter-paciente

| Modelo | Accuracy | Arritmia Se | Arritmia F1 |
|---|---|---|---|
| Scalogram + ResNet18 | 82.7% | 56.3% | 0.416 |
| **1D-CNN (threshold=0.95)** | **78.6%** | **75.3%** | **0.436** |

> Se = Sensibilidad: % de arritmias reales que el modelo detecta. La 1D-CNN detecta 20 puntos más con mejor F1.

### Tipo de arritmia (N / V / S) — DS2, inter-paciente

| Clase | Scalogram Se | 1D-CNN Se | Scalogram F1 | 1D-CNN F1 |
|---|---|---|---|---|
| N (Normal) | 84.8% | **87.5%** | 0.896 | **0.930** |
| V (Ventricular) | 89.7% | **95.3%** | 0.552 | **0.597** |
| S (Supraventricular) | 7.2% | **19.8%** | 0.060 | **0.143** |

> La 1D-CNN gana en todas las clases. La clase S sigue siendo el mayor reto en ambos enfoques (ver discusión en notebooks 03 y 04).

---

## Por qué el 99.2% del paper no es un objetivo válido

Daydulo et al. (2023) — la fuente del método scalogram/CWT — reporta 99.2% en una **tarea diferente y más fácil**: 3 clases de grabación completa (no latido a latido), con un split aleatorio intra-paciente 80/20, en un conjunto de test balanceado artificialmente. Este proyecto usa el protocolo estándar inter-paciente DS1/DS2 (de Chazal et al., 2004), que es el benchmark de referencia para sistemas de clasificación de latidos comparables en la literatura. Ver sección de Discusión en el notebook 03 para más detalle.

---

## Estructura del repositorio

```
ECG-Arrhythmia-Classification/
├── data/
│   ├── raw/               # Grabaciones MIT-BIH (.atr/.dat/.hea) — excluidas de git
│   └── processed/         # Cache de scalogramas PNG (~3 GB) + results*.json — excluidos de git
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_preprocessing_visualization.ipynb
│   ├── 03_scalogram_modeling.ipynb
│   └── 04_1d_cnn_modeling.ipynb
├── src/
│   ├── download_data.py   # Descarga automática desde PhysioNet (~104 MB)
│   ├── preprocessing.py   # Filtros ECG + extracción de ventanas de latido
│   ├── labels.py          # Mapeo AAMI EC57, split DS1/DS2, build_beat_dataset()
│   ├── scalogram.py       # CWT → imagen RGB + compute_rr_features()
│   ├── dataset.py         # Dataset PyTorch para scalogramas (ImageFolder + RR)
│   ├── dataset_1d.py      # Dataset PyTorch para señal 1D (en memoria, sin cache)
│   ├── models.py          # ResNetWithRR (ResNet18 + rama MLP para features RR)
│   ├── models_1d.py       # ECGNet1D (5 bloques Conv1d + rama MLP para features RR)
│   └── train.py           # Bucle de entrenamiento, evaluate(), per_class_metrics()
└── requirements.txt
```

---

## Metodología

### 1. Adquisición de datos
`src/download_data.py` descarga los 48 registros MIT-BIH directamente desde PhysioNet (~104 MB).

### 2. Preprocesado de señal (`src/preprocessing.py`)
Cadena de filtros siguiendo Isin & Ozdalili (2017):
- Eliminación de componente DC (resta de la media)
- Filtro paso-bajo (media móvil, ventana 10 muestras)
- Filtro paso-alto Butterworth (orden 2, corte 0.5 Hz) — elimina deriva de línea base
- Filtro notch (60 Hz, Q=30) — elimina interferencia de red eléctrica

### 3. Etiquetado de latidos (`src/labels.py`)
Las posiciones de los picos R se toman directamente de las anotaciones de expertos MIT-BIH (no se re-detectan). Cada latido se etiqueta según el estándar AAMI EC57 (N/S/V/F/Q).

### 4. Split inter-paciente (`src/labels.py`)
Se sigue estrictamente el split de de Chazal et al. (2004):
- **DS1** (entrenamiento + validación): 22 registros
- **DS2** (test): 22 registros disjuntos — ningún paciente aparece en ambos conjuntos

### 5. Ventana de latido
Cada latido se extrae como una ventana de **250 muestras** centrada en el pico R (90 muestras antes + 160 después a 360 Hz ≈ 694 ms).

### 6. Features de intervalo RR (`src/scalogram.py`)
Cuatro escalares normalizados por latido que capturan el ritmo cardiaco:
- `pre_rr_local` / `pre_rr_global`: intervalo RR anterior normalizado por media local (ventana ±5 latidos) y global (por registro)
- `post_rr_local` / `post_rr_global`: intervalo RR posterior, misma normalización

Estas features son el discriminador principal de la clase S (Wang et al., 2021).

### 7. Modelos de clasificación

**Scalogram + ResNetWithRR** (`src/models.py`, notebook 03):
- La ventana se convierte en una imagen RGB 224×224 mediante CWT (wavelet Morlet cmor1.5-1.0, 64 escalas) y mapa de color jet
- ResNet18 preentrenado (ImageNet) extrae embedding de 512 dimensiones
- Rama MLP procesa los 4 features RR → 32 dimensiones
- Concatenación → clasificador lineal

**ECGNet1D + RR** (`src/models_1d.py`, notebook 04):
- La ventana cruda (250 muestras) se normaliza por media y desviación estándar locales
- 5 bloques Conv1d → BN → ReLU → MaxPool (canales: 1→32→64→128→256→256) + GlobalAvgPool → 256 dimensiones
- Rama MLP procesa los 4 features RR → 32 dimensiones
- Concatenación → clasificador lineal

### 8. Entrenamiento (`src/train.py`)
- Optimizador Adam con `ReduceLROnPlateau` (factor=0.5, paciencia=3 épocas)
- `WeightedRandomSampler`: cada batch es de clases equilibradas por oversampling
- Pesos de clase: raíz cuadrada de los pesos inversos de frecuencia, truncados a ×10 máximo (evita que la clase Q con solo 8 ejemplos domine la pérdida)
- Selección del mejor modelo por máxima accuracy de validación

### 9. Evaluación (`src/train.py`)
- Evaluación sobre DS2 completo (sin modificar distribución de clases)
- Métricas por clase: Sensibilidad (Se), Especificidad (Sp), Precisión (Pr), F1
- Optimización post-entrenamiento del threshold de clasificación para la clase Arritmia (Stage 1) y la clase S (Stage 2)
- Acelerador seleccionado automáticamente: CUDA → Intel XPU → CPU

---

## Instalación y ejecución

### Requisitos previos
- Python 3.10+
- GPU recomendada (CUDA o Intel Xe) para el entrenamiento de los notebooks 03 y 04

### Configuración del entorno

**Linux / macOS:**
```bash
python -m venv ECGvenv
source ECGvenv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv ECGvenv
.\ECGvenv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Descarga de datos
```bash
python src/download_data.py
```
Descarga ~104 MB en `data/raw/`.

### Ejecución de notebooks
Ejecutar en orden: `01` → `02` → `03` → `04`.

> **Advertencia sobre tiempos de cómputo:**
> - El notebook 03 genera un cache de ~100.000 imágenes scalogram PNG (~3 GB en `data/processed/`) la primera vez que se ejecuta con `REBUILD_CACHE = True`. Este proceso tarda **2–3 horas** en CPU o ~45 minutos en GPU. Las ejecuciones posteriores con `REBUILD_CACHE = False` (valor por defecto) reutilizan el cache existente.
> - El entrenamiento de los modelos tarda aproximadamente **15–30 minutos** por notebook en GPU.

---

## Referencias

1. **de Chazal, P. et al. (2004).** Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Transactions on Biomedical Engineering*, 51(7), 1196–1206.

2. **Daydulo, Y.D. et al. (2023).** Cardiac arrhythmia detection using deep learning approach and time frequency representation of ECG signals. *BioMedical Engineering OnLine*, 22(1). PMC10588016.

3. **Wang, T. et al. (2021).** ECG arrhythmia classification using a combination of residual and attentional mechanisms with a two-dimensional convolutional neural network. *Information Fusion*, 65, 174–183.

4. **Zhai, X. & Tin, C. (2018).** Automated ECG classification using dual heartbeat coupling based on convolutional neural network. *IEEE Access*, 6, 27465–27472.

5. **Hannun, A.Y. et al. (2019).** Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. *Nature Medicine*, 25, 65–69.

6. **Isin, A. & Ozdalili, S. (2017).** Cardiac arrhythmia detection using deep learning. *Procedia Computer Science*, 120, 268–275.
