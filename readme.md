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
