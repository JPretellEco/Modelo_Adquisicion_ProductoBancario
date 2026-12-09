.PHONY: data features train predict plots all clean

PYTHON = python

data:
	$(PYTHON) -m prueba_tecnica_ds.dataset

features: data
	$(PYTHON) -m prueba_tecnica_ds.features

train: features
	$(PYTHON) -m prueba_tecnica_ds.modeling.train

predict: train
	$(PYTHON) -m prueba_tecnica_ds.modeling.predict

plots: predict
	$(PYTHON) -m prueba_tecnica_ds.plots

all: plots

clean:
	rm -f data/interim/*.parquet data/processed/*.parquet models/*.joblib reports/*.csv reports/figures/*.png