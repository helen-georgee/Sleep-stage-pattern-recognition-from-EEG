# Sleep Stage Classification from EEG

A machine learning project that predicts the sleep stage of a 30-second EEG segment using the **Sleep-EDF Expanded** dataset.

**Classes (5):** `W` (awake), `N1` (drowsy), `N2` (light sleep), `N3` (deep sleep), `REM`

## Results

Tested with **leave-one-person-out** cross-validation: each person is held out as the test set while the model trains on the other nine.

| Model | Features | Accuracy | Macro F1 | N1 F1 |
|---|---|---|---|---|
| Random Forest | 5 (band power) | 0.72 | 0.64 | 0.29 |
| Random Forest | 10 (band power + shape) | 0.77 | 0.68 | 0.32 |
| Gradient Boosting | 10 (band power + shape) | 0.76 | 0.69 | 0.38 |

- N2 and N3 are classified best (about 82-84% of epochs correct).
- N1 is the hardest stage (40% correct); it is short, rare, and easily confused with REM and W.
- Most important features: beta power, sigma power (sleep spindles), signal strength (std) and jaggedness.

## Dataset

[Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/) (sleep-cassette) from PhysioNet.

- First night of **10 people**, single EEG channel **Fpz-Cz**, 100 Hz
- **9,913 epochs** of 30 seconds (3,000 samples each)
- Class counts: W 1,760 | N1 764 | N2 4,312 | N3 1,483 | REM 1,594

The data is downloaded automatically by the notebook (about 478 MB). It is not stored in this repository.

## Pipeline

1. **Load** the `.edf` signals and the expert hypnogram labels with MNE
2. **Clean labels:** merge stages 3 and 4 into N3, rename R to REM, drop unscored epochs
3. **Trim** each recording to the sleep period plus 30 minutes on each side (avoids a dataset dominated by daytime wake)
4. **Epoch** the signal into 30-second segments
5. **Extract features** per epoch:
   - Relative band power: delta, theta, alpha, sigma, beta (Welch's method)
   - Shape features: standard deviation, peak-to-peak range, skewness, kurtosis, jaggedness
6. **Train and evaluate** Random Forest and Gradient Boosting with leave-one-person-out testing
7. **Analyse** with classification reports, a normalized confusion matrix, feature importance and box plots

## Challenges and solutions

| Problem | Solution |
|---|---|
| Siena dataset is for seizures and has no sleep stage labels | Switched to Sleep-EDF Expanded |
| Class imbalance (long wake periods, rare N1) | Trimmed recordings, `class_weight="balanced"`, reported macro F1 |
| Inflated 85% accuracy from testing on the same night | Added more people and leave-one-person-out testing |
| Band power alone separated stages poorly | Added signal shape features (accuracy 0.72 to 0.77) |
| Slow download | Saved processed data to Google Drive as `.npz` |

## Repository contents

| File | Description |
|---|---|
| `sleep_stage_classification.ipynb` | Full notebook: data loading, preprocessing, features, models, evaluation |
| `sleep_stage_project_summary.pdf` | Two-page summary of the project, key functions and problems solved |

## How to run

1. Open the notebook in [Google Colab](https://colab.research.google.com/)
2. Install the dependency in the first cell:
   ```python
   !pip install mne
   ```
3. Run the cells in order. The download step takes a while (about 38 minutes on a slow connection).
4. Optional: the notebook mounts Google Drive to save the processed epochs so you don't repeat the download.

**Libraries:** `mne`, `numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`

## Limitations and future work

- Only 10 people, one night each, one EEG channel
- Possible improvements: more subjects, the second channel (Pz-Oz), features from neighbouring epochs (sleep stages follow a sequence), and a CNN on the raw signal

## Author

Add your name here.
