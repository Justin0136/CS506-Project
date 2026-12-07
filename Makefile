# Run all commands from the repository root.

PYTHON ?= python
PIP ?= $(PYTHON) -m pip

.PHONY: help install clean-data prepare build train test all

# Display available commands
help:
	@echo "CS506 Project Commands"
	@echo "make install     - Install Python dependencies"
	@echo "make clean-data  - Clean and combine raw ADS datasets (current + archive)"
	@echo "make prepare     - Create train/validation/test splits"
	@echo "make build       - Run cleaning and data preparation"
	@echo "make train       - Build data and train the main models"
	@echo "make test        - Run automated tests"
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

# Run the complete workflow sequentially
all:
	$(MAKE) install
	$(MAKE) train
	$(MAKE) test
