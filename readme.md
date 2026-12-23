# Predict Machine Maintenance

A model that warns before a machine fails, based on temperature, speed, torque and tool wear.

Updated: December 2026

## Start

You need Python 3.12 or newer.

```bash
git clone https://github.com/Aneifer/predict_machine_maintenance.git
cd predict_machine_maintenance
pip install -r requirements-dev.txt

python src/data_loader.py          # download the data
python src/data_preprocessing.py   # calculate power, overstrain and temperature difference
python src/train_model.py          # train and evaluate the model
pytest
```

Rate your own measurements with `python src/monitor.py measurements.csv`. The file needs the sensor columns of the dataset. The output shows the failure risk, the alarm and the violated rules for the 20 machines with the highest risk.

`eda/eda.ipynb` explores the data with charts.

## Data

The [AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C) (UCI Machine Learning Repository, CC BY 4.0) contains 10,000 simulated measurements, 339 of them with a failure. The data are artificial: three of the five failure types follow fixed rules.

## Result

2,000 measurements were kept out of the training, 68 of them with a failure.

| | Failures found | False alarms |
|---|---|---|
| Model | 56 of 68 | 3 |
| The three known rules | 57 of 68 | 0 |

- The model learned the rules from the data without knowing them. It found 29 of 29 heat failures, 12 of 13 power failures and 16 of 16 overstrain failures. Some machines have two of them at once.
- It does not beat the rules. Where the limits are known, simple rules are the better choice. A model is useful where nobody knows them.
- Neither can predict tool wear failures (1 of 10 found) and random failures. In this dataset, their exact time is random.
- With other splits of the data, the model finds between 65 and 88 % of the failures.

All values are in [reports/metrics.json](reports/metrics.json).

## License

MIT, see [LICENSE](LICENSE).
