# Meth_parsing_from_BAM

## Contratto per `parallelize_MethMetrics`

`parallelize_MethMetrics` (in `meth_parser.py`) esegue una funzione `fn(case, control, **fn_kwargs)` a chunk paralleli sul bed, parsando i BAM di case/control un chunk alla volta e passando a `fn` due `Meth_metrics` con `.parsing_res` popolato solo per gli intervalli di quel chunk.

Perché possa essere usata con `parallelize_MethMetrics`, `fn` deve rispettare:

- **Firma**: `fn(case: Meth_metrics, control: Meth_metrics, **kwargs)`.
- **Ritorno leggero**: `fn` deve ritornare solo dati leggeri derivati (array numerici, figure matplotlib, scalari) — **non deve ritornare né salvare altrove riferimenti diretti a `case.parsing_res` / `control.parsing_res`** (o a singoli `Interval_infos` al loro interno). `parallelize_MethMetrics` libera la RAM di ogni chunk contando sul fatto che, una volta che `fn` è tornata, non esistano più riferimenti alle matrici sparse pesanti di quel chunk. Se `fn` conserva un riferimento (es. lo mette in una variabile globale, in un attributo esterno, o lo include nel proprio return), quella memoria non viene mai rilasciata e il vantaggio del chunking sparisce.
- **Aggregate dedicata**: dato che `fn` viene chiamata una volta per chunk, non sul bed intero, ogni statistica che dipende dall'insieme completo degli intervalli (es. correzione per test multipli su tutti i p-value) **non va calcolata dentro `fn`**, ma va spostata in una funzione `aggregate_<fn>` che riceve la lista dei risultati grezzi di tutti i chunk e completa il calcolo una sola volta, sull'unione. Esempio: `Deltabetas_vs_cov` / `aggregate_deltabetas_vs_cov` in `plotv2.py`.

## TODO
- Spiegazione delle funzioni principali (`meth_parser.py`, `plotv2.py`, `meth_stats.py`)
- Strutture dati (`Interval_infos`, `Meth_metrics`) e formato dei valori di metilazione (0 / 1-255 / 256)
