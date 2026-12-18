# =============
# Configuration
# =============

POETRY := poetry
PYTHON_VERSION := python3
PYTHON := $(POETRY) run python3
DESIQSO := src/desiqso
DEBUG := src/debug

# ==================
# Project management
# ==================

# Initial project setup
setup:
	$(POETRY) config virtualenvs.in-project true
	$(POETRY) env use $(PYTHON_VERSION)
	$(POETRY) install

# Install project command
install:
	$(POETRY) install

# Completely reset the Poetry environment
reset:
	$(POETRY) env remove --all
	$(POETRY) config virtualenvs.in-project true
	$(POETRY) env use $(PYTHON_VERSION)
	$(POETRY) install

# =========
# Utilities
# =========

# Run test code
test:
	$(PYTHON) $(DESIQSO)/utils/test.py

# ========
# Debuging
# ========

.PHONY: debug
debug:
	$(PYTHON) $(DEBUG)/run_debug.py

# ================
# Data acquisition 
# ================

.PHONY: download
download:
	$(PYTHON) $(DESIQSO)/pipelines/run_download.py

# =================================
# Data processing and visualization
# =================================

.PHONY: generate-synthetic-profiles plot-spectra spectra-stacker

generate-synthetic-profiles:
	$(PYTHON) $(DESIQSO)/pipelines/run_synthetic_profiles.py

plot-spectra:
	$(PYTHON) $(DESIQSO)/pipelines/run_spectra_plotter.py

spectra-stacker:
	$(PYTHON) $(DESIQSO)/pipelines/run_spectra_stacker.py

# ====================
# Statistical analysis
# ====================

.PHONY: plot-statistics sample-statistics

plot-statistics:
	$(PYTHON) $(DESIQSO)/pipelines/run_statistics_plotter.py

sample-statistics:
	$(PYTHON) $(DESIQSO)/pipelines/run_sample_statistics.py

# ===================
# Scientific analysis
# ===================

.PHONY: completeness-analysis physical-analysis export-results run-analysis

completeness-analysis:
	$(PYTHON) $(DESIQSO)/pipelines/run_completeness.py

physical-analysis:
	$(PYTHON) $(DESIQSO)/pipelines/run_physical_analysis.py

run-analysis:
	$(PYTHON) $(DESIQSO)/pipelines/run_analysis.py

run-cog:
	$(PYTHON) $(DESIQSO)/pipelines/run_curve_of_growth.py

# ======
# Export
# ======

.PHONY: export-results
export-results:
	$(PYTHON) $(DESIQSO)/pipelines/run_export.py

# ====
# Help
# ====

.PHONY: help

help:
	@echo "Available project commands:"
	@echo ""
	@echo "Project management:"
	@echo "  make setup                     Initialise project"
	@echo "  make install                   Install dependencies"
	@echo "  make reset                     Reset Poetry environment"
	@echo ""
	@echo "Utilities:"
	@echo "  make test                      Run tests"
	@echo "  make run-debug                 Run debug analysis"
	@echo ""
	@echo "Data processing:"
	@echo "  make download                  Download spectra"
	@echo "  make generate-synthetic-profiles"
	@echo "  make plot-spectra"
	@echo "  make spectra-stacker"
	@echo ""
	@echo "Scientific analysis:"
	@echo "  make plot-statistics"
	@echo "  make sample-statistics"
	@echo "  make run-cog"
	@echo "  make run-mock-analysis"
	@echo "  make completeness-analysis"
	@echo "  make physical-analysis"
	@echo "  make run-analysis"
	@echo ""
	@echo "Export:"
	@echo "  make export-results"
