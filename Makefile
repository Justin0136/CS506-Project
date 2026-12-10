# Run all commands from the repository root.

PYTHON ?= python
PIP ?= $(PYTHON) -m pip

.PHONY: help install clean-data prepare build train test level2 all

# Display available commands
help:
	@echo "CS506 Project Commands"
	@echo "make install     - Install Python dependencies"
	@echo "make clean-data  - Clean and combine raw ADS datasets (current + archive)"
	@echo "make prepare     - Create train/validation/test splits"
	@echo "make build       - Run cleaning and data preparation"
	@echo "make train       - Build data and train the main models"
	@echo "make test        - Run automated tests"
	@echo "make level2      - Run level 2 workflow"
	@echo "make all         - Run the complete project workflow"

# Install project dependencies
install:
	$(PIP) install -r requirements.txt

# Step 1: Clean raw ADS datasets
clean-data:
	$(PYTHON) scripts/clean_ads.py

# Step 2: Create temporal train/validation/test splits
prepare: clean-data
	$(PYTHON) scripts/prepare_ads_model.py

# Build processed datasets
build: prepare

# Step 3: Train and evaluate the main models
train: build
	$(PYTHON) scripts/ensemble_injury_model.py

# Run automated tests
test:
	$(PYTHON) -m pytest tests/ -v

# The Level 2 classifier also reads the cleaned ADS data.
data/processed/ads_model.csv: scripts/clean_ads.py data/raw/ADS_archive.csv data/raw/ADS_current.csv
	$(MAKE) clean-data

level2: data/processed/ads_model.csv
	$(PYTHON) scripts/lv2cleaning.py
	$(PYTHON) scripts/lv2_ads_classifier.py

# Run the complete workflow with plots
all:
	$(MAKE) install
	$(MAKE) train
	$(MAKE) test
	$(MAKE) level2
	$(PYTHON) scripts/eda_injury_rates.py
	$(PYTHON) scripts/eda_time_trends.py
	$(PYTHON) scripts/crash_with_comparisons.py
	$(PYTHON) scripts/crash_with_injury.py
	$(PYTHON) scripts/train_injury_models.py
	$(PYTHON) scripts/feature_experiments.py
	$(PYTHON) scripts/train_models.py
	$(PYTHON) scripts/city_driver_experiments.py
	$(PYTHON) scripts/compare_model_ideas.py
	$(PYTHON) scripts/eda_injury_correlations.py
