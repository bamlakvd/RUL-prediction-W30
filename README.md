# RUL Prediction W30

A deep-learning case study that classifies turbofan engine health into remaining useful life (RUL) stages using NASA's C-MAPSS FD001 dataset. W30 refers to the 30-cycle input window; the notebook predicts stages rather than a continuous RUL value.

## Data and labels

The notebook downloads and unpacks the NASA turbofan degradation simulation dataset, then uses train_FD001.txt, test_FD001.txt and RUL_FD001.txt. The dataset is not bundled in this repository.

The three classes are Healthy (RUL > 100 cycles), Degrading (31-100 cycles) and Near failure (30 cycles or fewer).

## Method

The training engines are split 80/20 at the engine level for training and validation. After feature selection, 17 features are MinMax-scaled and arranged into 30-cycle windows. Class weights address imbalance. The notebook compares two MLPs and two LSTMs with early stopping, then selects a model using validation metrics.

## Saved results

In the saved notebook outputs, the selected baseline MLP has a validation macro-F1 of 0.8464 and near-failure recall of 0.9613. Its saved test confusion matrix shows 79 of 100 correct predictions and 25 of 25 near-failure cases detected. These numbers describe that saved run and split.

## Run the notebook

Open `RUL pridiction_W30.ipynb` in Google Colab and run the cells in order. The data-loading cell needs internet access and downloads the dataset into `/content/dataset`. The notebook uses NumPy, pandas, Matplotlib, TensorFlow, Keras and scikit-learn. For a local Jupyter environment, adapt the `/content` paths and download commands as needed.

## License

The repository is licensed under the MIT License; see `LICENSE`.
