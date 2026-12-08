This is a working list, kept apart from the research log (which is reporting only).

# Next steps

1. **Get negative evidence.** Cut Sentinel-1 tiles at the same locations on dates with no reported spill and run the trained models on them. Count false alarms per tile. This cannot be done from the cloud session used so far (no access to the Sentinel-1 archive, no credentials) and needs the NGA-Spill preprocessing to be matched (calibration, speckle filtering, terrain correction, clipping, projection, tiling), which is undocumented (limitation 1). Order of work: get the preprocessing description from the curator, then download from the Copernicus Data Space or ASF (free account), process, run. Meanwhile `rescore.py` gives a weak proxy on near-empty tiles (see README, label audit and robustness), and the authors may already hold oil-free patches.
2. **Contact the data curator** (Lukumon Lateef; ORCID 0000-0003-2383-5820, per the record). Not sent yet (no way to email at the moment); the questions are kept here so they can be sent later: how were masks made, how were images calibrated/cropped, band order, is the code repository available, are there oil-free patches. Also mention the work, since the dataset is CC BY and the team may want to collaborate or review.
3. **Audit labels.** Start with the 21 pairs carrying two or more flags in `results/label_audit_candidates.csv`, then the rest of the flagged list; check against NOSDRA reports or optical imagery. This needs a person looking at images, so it is not done yet. Decide whether to relabel or drop.
4. **Multi-seed** the final configuration (SegFormer, fusion) to put error bars on the headline.
5. **Detection-level metric**: fraction of slicks (connected components) found, and false components per tile.
6. Only then consider SAR/marine pretraining.

See also: `analysis/rescore.py` re-scores saved predictions with doubtful tiles left out and counts false alarms on near-empty tiles (README, "Label audit and robustness"). The documentation set was split so the research log holds reporting only; this file is the working list and can be deleted if not wanted.
