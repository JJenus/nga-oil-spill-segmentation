# Draft email to the NGA-Spill data curator

To: Lukumon Olaitan Lateef (listed as data curator on the Zenodo record; find a contact address from the record or the ORCID page, I have not verified one)
Subject: NGA-Spill (Zenodo 20111599): questions on how the masks were made

Dear Dr Lateef,

Thank you for releasing NGA-Spill (doi:10.5281/zenodo.20111599). I am using it for a study of oil-spill segmentation in the Niger Delta with U-Net, DeepLabV3+ and SegFormer, and I will cite the record.

With leak-free spatial cross-validation I get a pooled IoU of about 0.85 on held-out places and dates. Before I report this, I would like to be sure what the masks represent, and a few things are not in the record. Could you help with these?

1. How were the masks produced (manual annotation, a backscatter threshold, a model, or a mix)? Were they checked against NOSDRA reports or optical images?
2. Some tiles are labelled mostly as oil (22 tiles above 50%). Are these large spills, or can calm-water areas be included? Examples: 2686_2016_02_16 (73%), 2719_2016_02_16 (93%), 1233_2016_12_19 (73%).
3. Tile 2687 (dates 2016-02-16 and 2016-06-03) has labels along a dark strip at the image edge on both dates. Is this a real, repeated spill or a permanent water feature? Tile 1577_2015_10_07 has a sharp-edged rectangular dark patch labelled as oil; is that a known artifact?
4. Which band is band 1: VV or VH? Which processing was used (calibration, speckle filter, terrain correction, any clipping or scaling, tiling)?
5. Do you hold oil-free patches or look-alike patches (low wind, algae, river plumes) from the same area? I currently have no negative examples, so I cannot measure false alarms.
6. The record points to github.com/Surv-Lukmon/spillsense, which returns 404. Is the code available?

I can send you the full list of tiles I find questionable (`results/label_audit_candidates.csv`), along with my results, if that is useful to the team.

Kind regards,
JJenus
