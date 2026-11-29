Encoder Training:

- Use all one-handed gestures from ASL Citizen; provides wide array of gestures promising for oneshot gesture detection
- Drop the 150 "one-handed" signs that signers actually sign with two hands (918 signs left) j n                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               n
- Splits:

  - Train: 802 signs; 40 signers (ASL Citizen's 35 + 5 of its 11 test signers, who recorded the full vocabulary)
  - Val: 50 signs; 5 signers (the 6th has no one-handed clip left)
  - Test: 50 signs; 6 signers
- Mirror left-handed signers so the dominant hand is always on the same side
- Average over 3 seeds
- Checkpoint: highest 20-way accuracy on the validation pool (per seed)
- Figures:

  - Training curve with selected checkpoint
  - (If space) t-SNE map of gestures

Encoder Classification Evaluation:

- Measure 5-way, 10-way, 20-way accuracy on test signs compared to baselines:

  - Raw features
  - DTW
  - Classifier trained on 50 test signs (upperbound)
- 95% bootstrap CI on every accuracy
- Figures:

  - Table of accuracy vs. number of ways per method
- Test transfer to other datasets:

  - Zenodo 5-way, 10-way, 20-way accross all classes
  - IPN Hands: 5-way, 10-way across all 12 classes (not including static pointing)
  - Same methods as above (raw, DTW, encoder, ceiling classifier per dataset, cross-validated by person)
  - IPN per-gesture accuracy, encoder vs. DTW (shows the throws)

Encoder Detection Evaluation:

- Run detection on IPN's continous test set recordings with all 12 gestures registered; report metrics:

  - F1
  - False positives per minute
- Tune similarity threshold with train set recordings: maximize F1 (same as DTW)
- Background loss weight: try 0.1, 0.3, 1.0; pick by F1 on train set recordings; reuse it for the IPN-trained encoder
- Compare methods:

  - DTW
  - Encoder without background loss
  - Encoder with background loss
  - Encoder trained with IPN gestures
  - Encoder trained with IPN gestures and background loss
- Figures:

  - Table:
    - F1, precision, recall, FP/min, detection timing per method
  - Recall vs. FP/min curve per method (threshold sweep), chosen threshold marked
  - (Appendix) per-gesture recall per method

Ablations (only if time):

- Number of training signs: ~100, 300, 802; same test pool; small figure of accuracy vs. number of signs
- Pooling: mean vs. segments=3; one table row
