# ANN Lab Experiments

| # | Experiment | Dataset | Script |
|---|---|---|---|
| 1 | Handwritten digit recognition | MNIST | `experiment1/mnist_ann_keras.py` (+ `mnist_ann_numpy.py`, ANN from scratch) |
| 2 | Spam classification | SMS Spam Collection | `experiment2/spam_ann.py` |
| 3 | House price prediction | California Housing | `experiment3/house_price_ann.py` |
| 4 | Multiclass flower classification | Iris | `experiment4/iris_ann.py` |
| 5 | Hidden layers and hyperparameters | Breast Cancer Wisconsin | `experiment5/hyperparam_ann.py` |

## Run
Open Google Colab, upload a script (or paste it into a cell) and run. TensorFlow, scikit-learn, pandas and matplotlib are preinstalled there.
Locally: `pip install tensorflow scikit-learn pandas matplotlib seaborn` then `python <script>.py`.
Datasets download automatically (MNIST via Keras, California Housing/Iris/Breast Cancer via scikit-learn, SMS data from `sms.tsv` or GitHub).
Results vary slightly between runs because of random weight initialisation.
