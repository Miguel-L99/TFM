import pandas as pd
from imblearn.under_sampling import RandomUnderSampler

# ==============================================================================
# CONFIGURACIÓN DE RUTAS Y COLUMNAS
# ==============================================================================

ruta_csv_original = "dataset_MEGA_1_6M_features.csv" 
ruta_csv_balanceado = "dataset_def_balanceado.csv"
columna_objetivo = "etiqueta" 

# ==============================================================================
# 1. CARGA DEL DATASET ORIGINAL
# ==============================================================================
print(f"[+] Cargando el dataset masivo desde: {ruta_csv_original}...")

df_original = pd.read_csv(ruta_csv_original)

print(f"    -> Dimensiones originales: {df_original.shape[0]} filas y {df_original.shape[1]} columnas.")
print("[+] Distribución original de clases:")
print(df_original[columna_objetivo].value_counts())

# ==============================================================================
# 2. BALANCEO DE CLASES PRESERVANDO TODAS LAS COLUMNAS
# ==============================================================================
print("\n[+] Aplicando submuestreo aleatorio (Random Undersampling 1:1)...")


y = df_original[columna_objetivo]


undersampler = RandomUnderSampler(sampling_strategy='majority', random_state=42)
df_balanceado, _ = undersampler.fit_resample(df_original, y)

print(f"    -> Dimensiones finales: {df_balanceado.shape[0]} filas y {df_balanceado.shape[1]} columnas.")
print("[+] Nueva distribución balanceada de clases:")
print(df_balanceado[columna_objetivo].value_counts())


print("\n[+] Muestra de control de las primeras filas del nuevo dataset:")
print(df_balanceado[['id_imagen', 'generador', columna_objetivo]].head())

# ==============================================================================
# 3. EXPORTACIÓN AL NUEVO ARCHIVO CSV
# ==============================================================================
print(f"\n[+] Exportando el nuevo subconjunto balanceado a: {ruta_csv_balanceado}...")

df_balanceado.to_csv(ruta_csv_balanceado, index=False)

