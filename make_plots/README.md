# Methylation Plot Script

`make_methylation_plot.py` genera un PDF a una pagina da:

- matrice sparsa `.npz`;
- posizioni genomiche `.npy`;
- cromosoma passato da terminale.

Comando usato per il plot corrente:

```bash
/home/tommaso/anaconda3/bin/python make_methylation_plot.py matrix.npz c_pos.npy chr10 --output methylation_plot.pdf
```

## Scelte Attuali

Lo script ora:

- produce una sola pagina;
- usa solo colonne/posizioni che hanno almeno una read mappata;
- non disegna marker o barre rosse verticali;
- usa viola per tracce e chiamate non metilate;
- usa nero per chiamate metilate;
- mantiene la soglia `likelihood > 0.85`.

La matrice contiene valori in scala 0-255; lo script li normalizza a 0-1 prima di applicare la soglia.

## Argomenti

Argomenti obbligatori:

```text
matrix      matrice sparsa .npz
positions   array .npy delle posizioni
chrom       label del cromosoma, per esempio chr10
```

Opzioni:

```text
--output      PDF di output
--threshold   soglia di metilazione, default 0.85
--max-reads   numero di corsie visuali nel pannello read, default 36
--max-bins    bin per le tracce aggregate, default 500
```

Esempio:

```bash
/home/tommaso/anaconda3/bin/python make_methylation_plot.py matrix.npz c_pos.npy chr10 \
  --output methylation_plot.pdf \
  --threshold 0.85 \
  --max-reads 36 \
  --max-bins 500
```

## Pannelli Del Plot

### Pannello Superiore: Read

Ogni corsia contiene una o piu' read impacchettate se non si sovrappongono sullo stesso asse X.

Per ogni read:

- la linea grigia e' l'estensione tra prima e ultima posizione osservata;
- ogni pallino e' una chiamata presente nella matrice sparsa;
- pallino nero = `likelihood > 0.85`, quindi metilato;
- pallino viola = `likelihood <= 0.85`, quindi non metilato.

Questo pannello usa solo posizioni mappate. Le grandi regioni senza nessuna read non occupano spazio utile nel plot.

### Pannello Centrale: Likelihood Media

Mostra la likelihood media di metilazione per bin.

Per ogni bin:

```text
media dei valori osservati in quel bin
```

La traccia e' viola e leggermente lisciata per evitare rumore eccessivo su una pagina sola.

### Pannello Inferiore: Frazione Metilata

Mostra la frazione di chiamate metilate per bin:

```text
numero di valori > 0.85 / numero totale di valori osservati
```

Le barrette chiare in basso indicano la copertura relativa del bin.

## Flusso Del Codice

### 1. `parse_args()`

Legge:

```bash
matrix positions chrom
```

e le opzioni `--output`, `--threshold`, `--max-reads`, `--max-bins`.

### 2. `load_sparse_npz()`

Legge `matrix.npz` senza SciPy, trattandolo come archivio ZIP.

Il file contiene:

- `data.npy`;
- `indices.npy`;
- `indptr.npy`;
- `shape.npy`;
- `format.npy`.

Nel dato attuale il formato e' CSC:

```text
indptr[col] : indptr[col + 1]  -> valori della colonna
indices[...]                   -> read presenti in quella colonna
data[...]                      -> likelihood
```

### 3. `mapped_position_region()`

Trova le colonne con almeno una read mappata.

Nel caso CSC usa:

```python
np.flatnonzero(np.diff(matrix.indptr) > 0)
```

Questo evita di plottare milioni di posizioni vuote.

### 4. `sub_rows()`

Ricostruisce le read nella regione mappata.

Restituisce elementi del tipo:

```python
(read_id, cols, values)
```

dove `cols` sono colonne locali dentro il plot e `values` sono likelihood normalizzate.

### 5. `pack_reads()`

Impacchetta le read nel pannello superiore.

Invece di disegnare una sola read per riga, mette piu' read sulla stessa corsia se non si sovrappongono. Questo rende leggibile il range completo in una pagina.

`--max-reads` controlla il numero di corsie, non il numero totale di read impacchettate.

### 6. `binned_column_stats()`

Calcola su tutti i dati:

- likelihood media;
- frazione metilata;
- copertura.

Lo fa per bin, perche' il plot finale ha una risoluzione fisica limitata.

### 7. `smooth()`

Liscia le tracce aggregate.

La likelihood media usa uno smoothing leggero. La frazione metilata usa una media mobile piu' larga.

### 8. `Canvas`

Piccolo renderer PDF scritto a mano.

Disegna:

- linee;
- rettangoli;
- cerchi;
- polilinee;
- testo.

Serve a evitare Matplotlib/SciPy e il problema OpenMP.

### 9. `draw_page()`

Disegna la pagina:

1. estrae le read;
2. impacchetta le read in corsie;
3. calcola le statistiche binned;
4. disegna asse genomico;
5. disegna pannello read;
6. disegna pannello likelihood media;
7. disegna pannello frazione metilata.

### 10. `write_pdf()`

Scrive il PDF vettoriale finale usando oggetti PDF base e compressione `zlib`.

## Colori

Nel codice:

```python
PURPLE = "#7e22ce"
LIGHT_PURPLE = "#a855f7"
```

Uso:

- nero: chiamate metilate;
- viola chiaro: chiamate non metilate;
- viola scuro: tracce aggregate.

Non ci sono piu' barre rosse verticali.
