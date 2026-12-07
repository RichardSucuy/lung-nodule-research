# GEMINI.md — Reglas del Proyecto (lung-nodule-research)

## 1. Entorno y Seguridad
- Usa SIEMPRE el intérprete de `lung-venv` (`lung-venv\Scripts\python.exe`).
- NUNCA modifiques, muevas ni borres archivos dentro de `data/raw/`.
- NUNCA subas a Git archivos de `data/`, `outputs/`, `models/` ni binarios `.npy/.dcm/.nii/.pt/.vtp/.stl`.
- Pide confirmación explícita antes de ejecutar `git commit`, `git push` o borrar archivos.

## 2. Invariantes Científicos (Obligatorios)
- Convención de ejes: SIEMPRE `(Z, Y, X)` en NumPy/PyTorch. Convierte a `(X, Y, Z)` únicamente al exportar mallas (PyVista/VTK/STL).
- Resampling: interpolación trilineal (`order=1`) para CT (HU) y vecino más cercano (`nearest`) para cualquier máscara binaria o de etiquetas.
- Reproducibilidad: fija semillas aleatorias en todo experimento y particiona train/val/test estrictamente **por paciente** (0 fuga de datos).
- Ningún parámetro mágico hardcodeado: usa `configs/*.yaml` o argumentos CLI.
- **Cero fuga de datos (data leakage):** los splits `train/val/test` se generan estrictamente a nivel de `patient_id` con semilla fija (`seed: 42`); nunca dividir nódulos del mismo paciente entre splits.
- **Mapa anatómico canónico (`uint8`):** `0=background`, `1=lung_arteries`, `2=lung_veins`, `3=lung_airways`, `4=lung_airways_wall`. Cualquier salida de TotalSegmentator debe verificarse y remapearse explícitamente a este esquema.
- **Higiene de negativos y experimentos:** todo parche negativo (`nonNodule`) debe verificar `0` vóxeles de cualquier nódulo positivo del paciente dentro del cubo `64³`; todo experimento futuro (Hito 6+) debe registrar semilla fija y métricas estratificadas (aislados vs. yuxtavasculares, sólidos vs. subsólidos).

## 3. Protocolo de Trabajo (Harness por Sub-Hito)
1. Lee primero `docs/hitos/hito-X.md` y `docs/avance_tecnico.md`.
2. Implementa cambios acotados y modulares dentro de `src/lung_nodule/` y `scripts/`.
3. Incluye o actualiza pruebas en `tests/` verificando shapes, rangos HU, conservación de volumen y ausencia de NaNs.
4. Antes de dar por terminada cualquier tarea, ejecuta obligatoriamente:
   - `.\lung-venv\Scripts\python.exe -m mypy src tests`
   - `.\lung-venv\Scripts\python.exe -m ruff check src scripts tests`
   - `.\lung-venv\Scripts\python.exe -m pytest -q`
5. Actualiza los resultados verificados en `docs/hitos/hito-X.md`, resume el hito en `docs/avance_tecnico.md` y actualiza `README.md` si aplica. *Nota: incluso en prompts acotados a módulos específicos, al pasar las pruebas siempre se debe actualizar la sección de Resultados en `docs/hitos/hito-X.md` y el estado en `docs/avance_tecnico.md`.*
6. Propón un commit semántico (`feat:`, `fix:`, `docs:`, `exp:`) describiendo el cambio y las métricas verificadas.