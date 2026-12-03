import os
import time
import json
import random
import copy
import pandas as pd
import numpy as np
import warnings
from pathlib import Path, PureWindowsPath
from datetime import datetime

# Monitoreo de hardware
import psutil 

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import timm

from src.project_config import IMAGE_DIR, RESULTS_DIR

warnings.filterwarnings('ignore')

# ============================================================
# 0. CONFIGURACIÓN Y REPRODUCIBILIDAD
# ============================================================
def fijar_semillas(seed=42):
    """Fija la semilla en todas las librerías para garantizar reproducibilidad exacta."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ============================================================
# 1. DATASET PERSONALIZADO (OPTIMIZADO: CARGA EN RAM)
# ============================================================
class TintoDataset(Dataset):
    def __init__(self, folder_path, transform=None):
        self.folder_path = Path(folder_path)
        self.transform = transform
        
        ruta_etiquetas = self.folder_path / "etiquetas.csv"
        ruta_class = self.folder_path / "classification.csv"
        if not ruta_etiquetas.is_file() or not ruta_class.is_file():
            raise FileNotFoundError(f"Faltan etiquetas.csv o classification.csv en {self.folder_path}")

        df_etiquetas = pd.read_csv(ruta_etiquetas)
        df_class = pd.read_csv(ruta_class)
        if df_etiquetas.shape[1] != 1 or "images" not in df_class.columns:
            raise ValueError(f"Formato de etiquetas/classification incorrecto: {self.folder_path}")
        if len(df_etiquetas) != len(df_class):
            raise ValueError(f"Cantidad de etiquetas y rutas distinta: {self.folder_path}")
        self.labels = df_etiquetas.iloc[:, 0].to_numpy()
        if not np.issubdtype(self.labels.dtype, np.integer):
            raise ValueError("Las etiquetas deben estar codificadas como enteros")

        # La fila de classification.csv corresponde a la fila de etiquetas.csv.
        # Las subcarpetas 00/01 NO representan necesariamente las clases.
        self.image_files = []
        for ruta in df_class["images"]:
            if pd.isna(ruta):
                raise ValueError("Ruta de imagen vacía en classification.csv")
            partes = PureWindowsPath(str(ruta).replace("/", "\\")).parts
            if not partes or any(x in ("..", "") for x in partes):
                raise ValueError(f"Ruta inválida en classification.csv: {ruta}")
            archivo = self.folder_path.joinpath(*partes)
            if not archivo.is_file():
                raise FileNotFoundError(f"Imagen inexistente: {archivo}")
            self.image_files.append(archivo)
        if len(set(self.image_files)) != len(self.image_files):
            raise ValueError("Hay rutas de imágenes duplicadas en classification.csv")

        # CARGA PREVIA EN RAM 
        self.cached_images = []
        from PIL import Image
        for img_path in self.image_files:
            image = Image.open(img_path).convert('RGB')
            self.cached_images.append(image)

    def __len__(self):
        return len(self.cached_images)

    def __getitem__(self, idx):
        image = self.cached_images[idx]
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)

def seleccionar_experimento_y_red():
    carpeta_experimentos = Path(IMAGE_DIR) / "Experimentos"
    if not carpeta_experimentos.exists():
        print("No se encontró la carpeta de Experimentos.")
        exit()

    lotes = [d.name for d in carpeta_experimentos.iterdir() if d.is_dir()]
    print("="*60)
    print("SELECCIÓN DE DATOS Y RED NEURONAL")
    print("="*60)
    for i, lote in enumerate(lotes, 1):
        print(f"  {i}. {lote}")
    
    opcion_lote = int(input("\nSelecciona el Lote: ")) - 1
    lote_seleccionado = lotes[opcion_lote]
    ruta_lote = carpeta_experimentos / lote_seleccionado

    ruta_fold1 = ruta_lote / "FOLD_1" / "Imagenes"
    if not ruta_fold1.exists():
        print("Error: No se encontró la estructura de Folds dentro de este lote.")
        exit()

    metodos_generados = [d.name.replace("EXP_", "").replace("_TRAIN", "") 
                         for d in ruta_fold1.iterdir() if d.is_dir() and d.name.endswith("_TRAIN")]

    print("\nMétodos disponibles:")
    for i, met in enumerate(metodos_generados, 1):
        print(f"  {i}. {met}")
    print("  99. TODOS LOS MÉTODOS")

    opcion_met = int(input("\nSelecciona el método (99 para todos): "))
    metodos_a_evaluar = metodos_generados if opcion_met == 99 else [metodos_generados[opcion_met - 1]]

    redes_disponibles = ["ResNet18 (CNN)", "EfficientNet-B0 (CNN)", "ViT-Tiny (Transformer)"]
    print("\nArquitecturas de Redes:")
    for i, red in enumerate(redes_disponibles, 1):
        print(f"  {i}. {red}")
    
    opcion_red = int(input("\nSelecciona la arquitectura a usar: ")) - 1
    red_seleccionada = redes_disponibles[opcion_red]

    return lote_seleccionado, metodos_a_evaluar, red_seleccionada, ruta_lote

def inicializar_modelo(nombre_red, num_clases, device):
    if "ResNet18" in nombre_red:
        modelo = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        modelo.fc = nn.Linear(modelo.fc.in_features, num_clases)
    elif "EfficientNet-B0" in nombre_red:
        modelo = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        modelo.classifier[1] = nn.Linear(modelo.classifier[1].in_features, num_clases)
    elif "ViT-Tiny" in nombre_red:
        modelo = timm.create_model('vit_tiny_patch16_224', pretrained=True, num_classes=num_clases)
    return modelo.to(device)

def entrenar_kfold_por_carpetas(ruta_lote_base, metodo, red_seleccionada, n_splits=5, epochs=10, batch_size=32, lr=0.001):
    transformaciones = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    registro_folds = []
    registro_historial = []
    registro_predicciones = []

    print(f"\nIniciando Validación Cruzada ({n_splits} Folds) con {red_seleccionada} para {metodo} en {device.type.upper()}...")

    proceso = psutil.Process(os.getpid())

    for fold in range(1, n_splits + 1):
        print(f"   Procesando Fold {fold}/{n_splits}...")
        
        ruta_train = ruta_lote_base / f"FOLD_{fold}" / "Imagenes" / f"EXP_{metodo.upper()}_TRAIN"
        ruta_test = ruta_lote_base / f"FOLD_{fold}" / "Imagenes" / f"EXP_{metodo.upper()}_TEST"

        if not ruta_train.is_dir() or not ruta_test.is_dir():
            raise FileNotFoundError(f"Falta TRAIN o TEST del fold {fold}: {metodo}")

        dataset_train = TintoDataset(ruta_train, transform=transformaciones)
        dataset_test = TintoDataset(ruta_test, transform=transformaciones)

        clases_unicas = np.unique(dataset_train.labels)
        num_clases = len(clases_unicas)
        if not np.array_equal(clases_unicas, np.arange(num_clases)):
            raise ValueError("Etiquetas TRAIN deben ser enteros consecutivos desde 0")
        if not np.isin(dataset_test.labels, clases_unicas).all():
            raise ValueError("TEST contiene clases no presentes en TRAIN")
        indices_train, indices_val = train_test_split(
            np.arange(len(dataset_train)), test_size=0.2, random_state=42,
            stratify=dataset_train.labels)
        train_subset = Subset(dataset_train, indices_train)
        val_subset = Subset(dataset_train, indices_val)
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0,
    pin_memory=True)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0,
    pin_memory=True)
        test_loader = DataLoader(dataset_test, batch_size=batch_size, shuffle=False,  num_workers=0, 
    pin_memory=True)

        modelo = inicializar_modelo(red_seleccionada, num_clases, device)
        
        # ========================================================
        # CÁLCULO DE PESOS DE CLASE (Mitigación justa de desbalanceo)
        # ========================================================
        pesos_clase = compute_class_weight('balanced', classes=clases_unicas, y=dataset_train.labels[indices_train])
        pesos_tensor = torch.tensor(pesos_clase, dtype=torch.float).to(device)
        
        criterio = nn.CrossEntropyLoss(weight=pesos_tensor)
        optimizador = optim.Adam(modelo.parameters(), lr=lr)

        inicio_train = time.perf_counter()
        
        max_ram_fold = 0
        cpu_percents = []
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)

        mejor_val_loss = float("inf")
        mejores_pesos = None
        for epoch in range(epochs):
            modelo.train()
            train_loss_acum = 0.0
            
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizador.zero_grad()
                outputs = modelo(inputs)
                loss = criterio(outputs, labels)
                loss.backward()
                optimizador.step()
                train_loss_acum += loss.item() * inputs.size(0)
                
                meminfo = proceso.memory_info()
                max_ram_fold = max(max_ram_fold, meminfo.rss / (1024 ** 3))
                cpu_percents.append(proceso.cpu_percent(interval=None))

            train_loss = train_loss_acum / len(train_subset)

            modelo.eval()
            val_loss_acum = 0.0
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = modelo(inputs)
                    loss = criterio(outputs, labels)
                    val_loss_acum += loss.item() * inputs.size(0)
            
            val_loss = val_loss_acum / len(val_subset)
            if val_loss < mejor_val_loss:
                mejor_val_loss = val_loss
                mejores_pesos = copy.deepcopy(modelo.state_dict())

            registro_historial.append({
                "Metodo": metodo,
                "Fold": fold,
                "Epoch": epoch + 1,
                "Train_Loss": round(train_loss, 4),
                "Val_Loss": round(val_loss, 4)
            })

        tiempo_train_fold = time.perf_counter() - inicio_train
        modelo.load_state_dict(mejores_pesos)

        avg_cpu_fold = sum(cpu_percents) / len(cpu_percents) if cpu_percents else 0
        max_vram_fold = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == 'cuda' else 0

        inicio_eval = time.perf_counter()
        modelo.eval()
        y_true, y_pred, y_proba = [], [], []
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                outputs = modelo(inputs)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())
                y_proba.extend(probs.cpu().numpy())

        tiempo_eval_fold = time.perf_counter() - inicio_eval

        y_true, y_pred, y_proba = np.array(y_true), np.array(y_pred), np.array(y_proba)

        for yt, yp in zip(y_true, y_pred):
            registro_predicciones.append({
                "Metodo": metodo,
                "Fold": fold,
                "y_true": int(yt),
                "y_pred": int(yp)
            })

        acc = accuracy_score(y_true, y_pred) * 100
        f1 = f1_score(y_true, y_pred, average='macro') * 100
        
        try:
            if num_clases == 2:
                roc = roc_auc_score(y_true, y_proba[:, 1]) * 100
            else:
                roc = roc_auc_score(y_true, y_proba, multi_class='ovr', average='macro') * 100
        except ValueError:
            roc = np.nan

        registro_folds.append({
            "Metodo": metodo,
            "Fold": fold,
            "Accuracy": acc,
            "F1_Score": f1,
            "ROC_AUC": roc,
            "Tiempo_Entrenamiento_s": tiempo_train_fold,
            "Tiempo_Evaluacion_s": tiempo_eval_fold,
            "Max_RAM_GB": max_ram_fold,
            "Avg_CPU_Percent": avg_cpu_fold,
            "Max_VRAM_GB": max_vram_fold
        })

    if not registro_folds:
        raise ValueError("No se procesaron folds válidos.")

    df_folds = pd.DataFrame(registro_folds)
    
    resultados_agrupados = {
        "Accuracy_Mean": df_folds["Accuracy"].mean(),
        "Accuracy_Std": df_folds["Accuracy"].std(),
        "F1_Score_Mean": df_folds["F1_Score"].mean(),
        "F1_Score_Std": df_folds["F1_Score"].std(),
        "ROC_AUC_Mean": df_folds["ROC_AUC"].mean(),
        "ROC_AUC_Std": df_folds["ROC_AUC"].std(),
        "Tiempo_Train_Mean": df_folds["Tiempo_Entrenamiento_s"].mean(),
        "Tiempo_Eval_Mean": df_folds["Tiempo_Evaluacion_s"].mean(),
        "Max_RAM_Mean": df_folds["Max_RAM_GB"].mean(),
        "Avg_CPU_Mean": df_folds["Avg_CPU_Percent"].mean(),
        "Max_VRAM_Mean": df_folds["Max_VRAM_GB"].mean()
    }
    
    return resultados_agrupados, registro_folds, registro_historial, registro_predicciones

def guardar_ecosistema_resultados(lote, red_seleccionada, metodos, df_resumen, lista_folds, lista_historial, lista_predicciones, parametros):
    nombre_dataset = lote.split("_LOTE_")[0]
    nombre_red_limpio = red_seleccionada.split(' ')[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    carpeta_base = RESULTS_DIR / nombre_dataset / f"{nombre_red_limpio}_{timestamp}"
    carpeta_base.mkdir(parents=True, exist_ok=True)
    
    pd.DataFrame(df_resumen).to_csv(carpeta_base / "resultados_resumen.csv", index=False)
    pd.DataFrame(lista_folds).to_csv(carpeta_base / "resultados_folds.csv", index=False)
    pd.DataFrame(lista_historial).to_csv(carpeta_base / "historial_entrenamiento.csv", index=False)
    
    if lista_predicciones:
        pd.DataFrame(lista_predicciones).to_csv(carpeta_base / "predicciones_folds.csv", index=False)
    
    with open(carpeta_base / "experiment.json", "w") as json_file:
        json.dump(parametros, json_file, indent=4)
        
    print(f"\nEcosistema de resultados guardado exitosamente en: {carpeta_base}")


if __name__ == "__main__":
    fijar_semillas(42)  
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    lote, metodos, red_seleccionada, ruta_lote = seleccionar_experimento_y_red()
    
    PARAMETROS_EXP = {
        "dataset_lote": lote,
        "red_neuronal": red_seleccionada,
        "hardware_utilizado": "GPU (CUDA)" if torch.cuda.is_available() else "CPU",
        "estrategia_desbalanceo": "Class_Weights (Balanced)",
        "fecha_ejecucion": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_splits_kfold": 5,
        "epochs": 10,
        "batch_size": 32,  # <--- CONFIGURADO EN 32
        "learning_rate": 0.001,
        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss (Weighted)",
        "seed": 42,
        "metodos_evaluados": metodos
    }

    print("\n" + "="*60)
    print(f"PROCESANDO LOTE: {lote}")
    print(f"ARQUITECTURA: {red_seleccionada}")
    print(f"HARDWARE: {PARAMETROS_EXP['hardware_utilizado']}")
    print(f"ESTRATEGIA DESBALANCEO: {PARAMETROS_EXP['estrategia_desbalanceo']}")
    print("="*60)

    resumen_total = []
    folds_totales = []
    historial_total = []
    predicciones_totales = []

    for metodo in metodos:
        print(f"\n--- Evaluando método: {metodo} ---")
        try:
            res_agrupados, res_folds, res_historial, res_preds = entrenar_kfold_por_carpetas(
                ruta_lote, metodo, red_seleccionada, 
                n_splits=PARAMETROS_EXP["n_splits_kfold"], 
                epochs=PARAMETROS_EXP["epochs"],
                batch_size=PARAMETROS_EXP["batch_size"],
                lr=PARAMETROS_EXP["learning_rate"]
            )
            
            folds_totales.extend(res_folds)
            historial_total.extend(res_historial)
            predicciones_totales.extend(res_preds)
            
            fila_resumen = {
                "Metodo_TINTO": metodo,
                "Accuracy": f"{res_agrupados['Accuracy_Mean']:.2f} ± {res_agrupados['Accuracy_Std']:.2f}",
                "F1_Score": f"{res_agrupados['F1_Score_Mean']:.2f} ± {res_agrupados['F1_Score_Std']:.2f}",
                "ROC_AUC": f"{res_agrupados['ROC_AUC_Mean']:.2f} ± {res_agrupados['ROC_AUC_Std']:.2f}",
                "Tiempo_Train_s": round(res_agrupados['Tiempo_Train_Mean'], 2),
                "Tiempo_Eval_s": round(res_agrupados['Tiempo_Eval_Mean'], 2),
                "RAM_GB": round(res_agrupados['Max_RAM_Mean'], 2),
                "CPU_Usage_%": round(res_agrupados['Avg_CPU_Mean'], 2),
                "VRAM_GB": round(res_agrupados['Max_VRAM_Mean'], 2)
            }
            resumen_total.append(fila_resumen)
            
            print(f"Resultados {metodo}: Acc={fila_resumen['Accuracy']}% | F1={fila_resumen['F1_Score']}% | ROC={fila_resumen['ROC_AUC']}% | RAM={fila_resumen['RAM_GB']}GB")
            
        except Exception as e:
            print(f" Error crítico evaluando {metodo}: {e}")

    if resumen_total:
        guardar_ecosistema_resultados(
            lote, red_seleccionada, metodos, 
            resumen_total, folds_totales, historial_total, predicciones_totales, PARAMETROS_EXP
        )
    
    print("\nPROCESO FINALIZADO.")  