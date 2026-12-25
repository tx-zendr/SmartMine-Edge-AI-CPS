# Third-Party Notices & Licensing

## Project Code License

- The repository includes an existing `LICENSE` file containing Apache License, Version 2.0 text (with an unfilled appendix copyright placeholder retained verbatim from initial repository creation). Review and complete the copyright notice line before formal external release if required by your institution.

## Third-Party Datasets (Excluded from Public Repository)

Do **not** commit external datasets to Git. Users wishing to run full local validation must acquire each dataset under its respective terms:

1. **Sulzer CFG-42 Dewatering Centrifuge SCADA Dataset:** Published under **CC BY 4.0** (Zenodo record `17885723`, DOI `10.5281/zenodo.17885723`).
2. **Komatsu PC-1250 TBF Supporting Reference Workbook (`pone.0236128.s001.xlsx`):** Published under **CC BY 4.0** (PLOS ONE, DOI `10.1371/journal.pone.0236128`).
3. **PHM Society 2022 Rock Drill & 2023 Gearbox Vibration Datasets:** Competition/research releases from the PHM Society (`phmsociety.org`); competition license text is not bundled here—check upstream organizer terms before redistribution.
4. **Open-Pit Haulage Dispatch Workbooks (`Dataset Before.xlsx`, `Dataset After.xlsx`) & Coal Fuel Shift Workbook:** Access-controlled; haulage logs contain operator identifiers and are withheld from public distribution.

## Third-Party Python Packages

- Core dependencies (`Django`, `FastAPI`, `LightGBM`, `scikit-learn`, `SciPy`, `SimPy`, `SHAP`, `pyarrow`, `pytest`, etc.) are listed in `requirements.txt` and `requirements-lock.txt` and remain governed by their respective open-source licenses.
- `openmines` (`0.2.0`) is an optional external simulator dependency for `tests/test_openmines_resource_optimization.py`.
