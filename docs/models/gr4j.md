# GR4J Model

GR4J (Genie Rural a 4 parametres Journalier) is a daily lumped rainfall-runoff model with four free parameters. It combines a production store, a routing store, and two unit hydrographs (UH1/UH2) for routing.

- Registered name: `gr4j` (see `MODEL_DICT`)
- Parameters: 4
- Routing: unit hydrographs + nonlinear routing store

## Routing and warmup

[INRAE's GR4J description](https://webgr.inrae.fr/outils/modeles-hydrologiques/modele-hydrologique-journalier-gr4j)
splits the water available for routing (Pr, including percolation) between
two unit hydrographs. For 10 mm of Pr, 9 mm passes through UH1 and the
routing store, and 1 mm passes through UH2 on the direct branch. These
fractions apply before groundwater exchange. The two branches have
different delays, so the fractions of outlet flow can vary each day.

`gr4j(..., warmup_length=n)` simulates the entire input in one run and
omits the first `n` days of streamflow and production-store evaporation.
This preserves delayed runoff from the warmup period. The two levels
returned by `return_state=True` do not include pending hydrograph flows.

## API Reference

::: hydromodel.models.gr4j
