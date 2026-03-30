import pandas as pd
import os

# Percorsi
input_csv = 'dataset_csv/meso_subtyping.csv'
output_csv = 'dataset_csv/meso_subtyping_fixed.csv'

# 1. Carica il CSV
df = pd.read_csv(input_csv)
print(f"File caricato. Totale righe: {len(df)}")
print(f"Classi originali trovate: {df['label'].unique()}")

# 2. Definisci la mappa (Modifica qui se vuoi cambiare l'ordine)
# E = Epithelioid, S = Sarcomatoid, B = Biphasic
label_map = {
    'E': 0,
    'S': 1,
    'B': 2
}

# 3. Funzione di conversione sicura
def map_label(val):
    val = str(val).strip() # Rimuove spazi extra
    if val in label_map:
        return label_map[val]
    try:
        # Se è già un numero, lo teniamo
        return int(val)
    except:
        print(f"ATTENZIONE: Valore '{val}' non riconosciuto! Verrà rimosso.")
        return -1

# 4. Applica la conversione
df['label'] = df['label'].apply(map_label)

# 5. Rimuove eventuali errori (-1)
df = df[df['label'] != -1]

# 6. Salva il nuovo file
df.to_csv(output_csv, index=False)

print("------------------------------------------------")
print(f"Classi convertite: {df['label'].unique()}")
print(f"Nuovo file salvato in: {output_csv}")
print("Ricordati di aggiornare il file .slurm!")