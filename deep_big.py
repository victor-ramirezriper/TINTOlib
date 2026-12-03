# -*- coding: utf-8 -*-
"""Evaluacion holdout (1 fold) de TINTOlib: salida estandar por dataset y arquitectura.

Instalar como C:\\EXP_TINTO\\deep_big.py. Requiere deep_learning_manager.py actualizado.
No modifica resultados anteriores ni mezcla ejecuciones distintas.
"""
import json
import re
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.project_config import IMAGE_DIR, RESULTS_DIR
from deep_learning_manager import DeepLearningPipelineManager, fijar_semillas

SEED = 42
EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.001
ARQUITECTURAS = ("ResNet18", "EfficientNet-B0", "ViT-Tiny")

# Campos medidos que comparten los exportadores y las graficas.
COLUMNAS = ["Metodo", "Metodo_TINTO", "Fold", "Total_Folds", "Validacion",
            "Arquitectura", "Accuracy", "F1_Score", "ROC_AUC", "Recall", "Precision",
            "Balanced_Accuracy", "Tiempo_Entrenamiento_s", "Tiempo_Clasificacion_s",
            "Tiempo_Evaluacion_s", "Tiempo_Total_s", "Tiempo_s", "Max_RAM_GB",
            "Avg_CPU_Percent", "Max_VRAM_GB", "GPU_Usage_%",
            "N_Train", "N_Validacion", "N_Test", "Seed"]


def nombre_dataset_desde_lote(lote):
    """Quita solo sufijos operativos, preservando el nombre real del dataset."""
    nombre = re.sub(r"_LOTE_?\d+.*$", "", str(lote), flags=re.I)
    nombre = re.sub(r"_LargeScale.*$", "", nombre, flags=re.I)
    return nombre


def carpeta_unica(nombre_dataset, arquitectura, timestamp=None):
    ahora = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base = Path(RESULTS_DIR) / nombre_dataset
    base.mkdir(parents=True, exist_ok=True)
    arq = re.sub(r"[^A-Za-z0-9_-]", "_", arquitectura)
    destino = base / f"{arq}_{ahora}"
    if destino.exists():
        raise FileExistsError(f"La ejecución ya existe; no se sobrescribirá: {destino}")
    destino.mkdir(parents=False, exist_ok=False)
    return destino


def _guardar_csv_atomico(df, ruta):
    temporal = ruta.with_name(ruta.name + ".tmp")
    df.to_csv(temporal, index=False, encoding="utf-8-sig")
    temporal.replace(ruta)


def _guardar_json_atomico(datos, ruta):
    temporal = ruta.with_name(ruta.name + ".tmp")
    with open(temporal, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False, allow_nan=False)
    temporal.replace(ruta)


def resultado_estandar(res, metodo, arquitectura):
    """Un método -> una única fila para el único fold holdout."""
    if not isinstance(res, dict):
        raise TypeError(f"{metodo}: el manager no devolvió diccionario")
    fila = dict(res)
    fila["Metodo"] = metodo.upper()
    fila["Metodo_TINTO"] = metodo.upper()
    fila["Fold"] = 1
    fila["Total_Folds"] = 1
    fila["Validacion"] = "Holdout"
    fila["Arquitectura"] = arquitectura
    fila["Seed"] = SEED
    fila["Tiempo_Evaluacion_s"] = fila.get("Tiempo_Clasificacion_s", np.nan)
    fila["Tiempo_s"] = fila.get("Tiempo_Total_s", np.nan)
    # No inventar métricas no calculadas: NaN (no 0 ni VRAM como GPU %).
    for clave in ("Recall", "Precision", "Balanced_Accuracy", "GPU_Usage_%"):
        fila.setdefault(clave, np.nan)
    for clave in COLUMNAS:
        fila.setdefault(clave, np.nan)
    return {k: fila[k] for k in COLUMNAS}


def guardar_progreso(carpeta, registros, parametros, fallos):
    """Persistencia tras cada método: permite recuperar resultados si falla el siguiente."""
    if registros:
        df = pd.DataFrame(registros, columns=COLUMNAS)
        # Ambos formatos: compatibilidad directa con los scripts de análisis.
        _guardar_csv_atomico(df, carpeta / "resultados_folds.csv")
        _guardar_csv_atomico(df, carpeta / "resumen_evaluacion_holdout.csv")
        # Numérico, sin cadenas como '85.0 ± 3.0'.
        _guardar_csv_atomico(df, carpeta / "resultados_resumen.csv")
    _guardar_json_atomico(parametros, carpeta / "experiment.json")
    _guardar_csv_atomico(pd.DataFrame(fallos, columns=["Metodo", "Error", "Detalle"]),
                         carpeta / "metodos_fallidos.csv")


def encontrar_metodos(ruta_imagenes):
    """Acepta EXP_X_TRAIN; elimina nombres repetidos y exige TEST correspondiente."""
    encontrados = {}
    for d in sorted(ruta_imagenes.iterdir(), key=lambda p: p.name.casefold()):
        if not d.is_dir():
            continue
        m = re.fullmatch(r"EXP_(.+)_TRAIN", d.name, flags=re.I)
        if m is None:
            continue
        nombre = m.group(1).upper()
        test = ruta_imagenes / f"EXP_{m.group(1)}_TEST"
        if not test.is_dir():
            print(f"[AVISO] {nombre}: falta la carpeta TEST; se omite")
            continue
        encontrados.setdefault(nombre, nombre)
    return sorted(encontrados)


def menu_interactivo_evaluacion():
    print("=" * 60)
    print("DEEP LEARNING - DATASETS GRANDES (HOLDOUT / 1 FOLD)")
    print("=" * 60)
    raiz = Path(IMAGE_DIR) / "Experimentos"
    if not raiz.is_dir():
        raise FileNotFoundError(f"No existe: {raiz}")
    lotes = sorted([p for p in raiz.iterdir() if p.is_dir()], key=lambda p: p.name.casefold())
    if not lotes:
        raise FileNotFoundError(f"No hay lotes en {raiz}")
    for i, lote in enumerate(lotes, 1):
        print(f"{i}. {lote.name}")
    seleccion = int(input("Número del lote: "))
    if not 1 <= seleccion <= len(lotes):
        raise ValueError("Lote fuera de rango")
    lote = lotes[seleccion - 1]
    ruta = lote / "Imagenes" if (lote / "Imagenes").is_dir() else lote
    metodos = encontrar_metodos(ruta)
    if not metodos:
        raise FileNotFoundError(f"No hay pares TRAIN/TEST válidos dentro de {ruta}")
    for i, metodo in enumerate(metodos, 1):
        print(f"{i}. {metodo}")
    print(f"{len(metodos) + 1}. TODOS LOS MÉTODOS")
    indice = int(input("Número de método: "))
    if indice == len(metodos) + 1:
        seleccionados = metodos
    elif 1 <= indice <= len(metodos):
        seleccionados = [metodos[indice - 1]]
    else:
        raise ValueError("Método fuera de rango")
    for i, arquitectura in enumerate(ARQUITECTURAS, 1):
        print(f"{i}. {arquitectura}")
    indice_red = int(input("Número de arquitectura: "))
    if not 1 <= indice_red <= len(ARQUITECTURAS):
        raise ValueError("Arquitectura fuera de rango")
    return lote.name, ruta, seleccionados, ARQUITECTURAS[indice_red - 1]


def ejecutar(lote, ruta_imagenes, metodos_a_evaluar, red_seleccionada):
    fijar_semillas(SEED)
    ruta_imagenes = Path(ruta_imagenes)
    dataset = nombre_dataset_desde_lote(lote)
    carpeta = carpeta_unica(dataset, red_seleccionada)
    manager = DeepLearningPipelineManager(
        red_seleccionada=red_seleccionada,
        epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE,
    )
    parametros = {
        "dataset_lote": lote, "dataset": dataset, "red_neuronal": red_seleccionada,
        "arquitectura": red_seleccionada, "validacion": "Holdout",
        "n_splits_kfold": 1, "total_folds": 1,
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "optimizer": "Adam", "loss_function": "CrossEntropyLoss (Weighted)",
        "estrategia_desbalanceo": "Class_Weights (Balanced)",
        "seed": SEED, "hardware_utilizado": manager.device.type,
        "fecha_ejecucion": datetime.now().isoformat(timespec="seconds"),
        "ruta_imagenes": str(ruta_imagenes),
        "metodos_evaluados": list(dict.fromkeys(metodos_a_evaluar)),
        "metodos_completados": [], "metodos_fallidos": [], "estado": "EN_PROGRESO",
        "formato_metricas": "Accuracy/F1/ROC_AUC en porcentaje; tiempos segundos; memorias GB",
    }
    registros, fallos = [], []
    guardar_progreso(carpeta, registros, parametros, fallos)
    print(f"\nResultados en: {carpeta}")
    try:
        for metodo in dict.fromkeys(metodos_a_evaluar):
            print(f"\n--- {red_seleccionada} / {metodo} ---")
            try:
                res = manager.entrenar_holdout_gran_escala(ruta_imagenes, metodo)
                fila = resultado_estandar(res, metodo, red_seleccionada)
                registros.append(fila)
                parametros["metodos_completados"].append(metodo)
                print(f"[OK] {metodo} | Accuracy={fila['Accuracy']} | F1={fila['F1_Score']}")
            except Exception as exc:
                fallos.append({"Metodo": metodo, "Error": str(exc), "Detalle": traceback.format_exc()})
                parametros["metodos_fallidos"].append(metodo)
                print(f"[ERROR] {metodo}: {exc}")
            finally:
                guardar_progreso(carpeta, registros, parametros, fallos)
    except BaseException:
        parametros["estado"] = "INTERRUMPIDO"
        guardar_progreso(carpeta, registros, parametros, fallos)
        raise
    parametros["estado"] = "COMPLETO" if not fallos and len(registros) == len(set(metodos_a_evaluar)) else "PARCIAL"
    parametros["fecha_fin"] = datetime.now().isoformat(timespec="seconds")
    guardar_progreso(carpeta, registros, parametros, fallos)
    print(f"\nEstado: {parametros['estado']} | {len(registros)} métodos correctos / {len(metodos_a_evaluar)} solicitados")
    print(f"Carpeta: {carpeta}")
    return carpeta


if __name__ == "__main__":
    lote, ruta, metodos, arquitectura = menu_interactivo_evaluacion()
    ejecutar(lote, ruta, metodos, arquitectura)
