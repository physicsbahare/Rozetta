# Rozetta: transport energy vulnerability pilot

Public VISTA 2024/25 analysis for Greater Melbourne and Geelong. Keep all raw and linked survey records on the server; commit code only. Each run writes a unique, compact ZIP containing aggregate outputs, audit, input hashes, software versions, commit ID, assumptions and log, including on analytical failure. No system zip command required.

## Vertecs

With the existing Python environment (pandas and NumPy), run:

```bash
cd /mnt/E_202/Rozetta
[ -d repo/.git ] || git clone https://github.com/physicsbahare/Rozetta.git repo
git -C repo pull --ff-only
python -u repo/scripts/vista_pilot.py --root /mnt/E_202/Rozetta
```

Upload the `RESULT ZIP` printed at completion for review. Existing raw files must be in `data/raw/`: households.csv, persons.csv, trips.csv, journey_to_work.csv. Previous runs are not overwritten. The script does not download or change the input data.

## Interpretation

- Journey-weighted summaries are not worker or household prevalence. Work-from-home is separately person-weighted. The household income bands are gross, not equivalised.
- Illustrative petrol scenarios use AUD 1.90/L by default and 6, 8, 10 and 12 L/100km; these are assumptions, not historical prices or observed vehicle fuel types. Driver-stage distances are checked against the journey total before use. No annualisation, actual fuel expenditure or passenger cost allocation.
- The exploratory screen (30 households, Kish effective n 20, and 90% weighted stage coverage for costs) is not an official VISTA reliability or variance standard. No causal or VTU inference.
- Next: validate the outputs on real records, establish historical prices, survey variance and confidence intervals; only then publish results.

Source: https://opendata.transport.vic.gov.au/dataset/victorian-integrated-survey-of-travel-and-activity-vista
