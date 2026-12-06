D:\lung-nodule-research\
├── GEMINI.md                    # Reglas del agente (Harness)
├── pyrefly.toml                 # Verificación estática de tipos
├── pyproject.toml               # Configuración del paquete, pytest y ruff
├── requirements.txt
├── .gitignore
├── README.md                    # Resumen ejecutivo y estado del proyecto
├── configs/                     # Parámetros reproducibles (YAML/JSON)
│   └── preprocess.yaml          # Spacing 1x1x1, patch 64^3, ventana HU
├── docs/
│   ├── avance_tecnico.md        # Documento maestro vivo (base del futuro paper)
│   └── hitos/
│       ├── hito-1.md            # Especificación + resultados verificados
│       ├── hito-2.md
│       ├── hito-3.md
│       └── hito-4.md            # Se redacta ANTES de programar Hito 4
├── src/
│   └── lung_nodule/             # Código modular reutilizable
│       ├── io_dicom.py          # Carga CT, HU, XML y SOPInstanceUID
│       ├── resampling.py        # Remuestreo isotrópico 1x1x1 mm
│       ├── consensus.py         # Agrupación inter-lector y mapa suave 0..1
│       ├── patches.py           # Extracción 64x64x64 + sanity checks
│       └── metrics.py           # Dice, IoU, volumen, calibración
├── scripts/
│   ├── legacy_single_case/      # Tus scripts 01..08 intactos como referencia
│   └── run_batch_preprocess.py  # Nuevo orquestador batch (Hito 4)
├── tests/                       # Pruebas automáticas (pytest)
│   └── test_resampling.py       # Verifica conservación de volumen y ejes
├── experiments/                 # SOLO metadatos livianos (JSON/CSV) en Git
│   └── registry.csv             # Tabla de experimentos (modelo, seed, métricas)
├── data/                        # IGNORADO en Git
└── outputs/                     # IGNORADO en Git