"""
Configuration module for Global Emissions & Energy Machine Learning Pipeline.
Defines paths, feature schemas, hyperparameters, and directory structures.
"""

from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "Global commsion data set.csv"

# Output directories
OUTPUT_DIR = BASE_DIR / "outputs"
DATA_DIR = OUTPUT_DIR / "data"
MODELS_DIR = OUTPUT_DIR / "models"
PLOTS_DIR = OUTPUT_DIR / "plots"
METRICS_DIR = OUTPUT_DIR / "metrics"
REPORTS_DIR = OUTPUT_DIR / "reports"

# Ensure directories exist
for folder in [OUTPUT_DIR, DATA_DIR, MODELS_DIR, PLOTS_DIR, METRICS_DIR, REPORTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Random Seed for reproducibility
RANDOM_STATE = 42

# Analysis Temporal Scope
START_YEAR = 2000
END_YEAR = 2024
TEST_SPLIT_YEAR = 2020  # Out-of-time evaluation: train <= 2019, test >= 2020

# Target Variables
TARGET_REGRESSION = "greenhouse_gas_emissions"  # Million tonnes CO2 equivalent (MtCO2e)
TARGET_CLASSIFICATION = "high_carbon_intensity"  # Binary indicator: grid carbon intensity > threshold

# Classification threshold (gCO2/kWh) - IEA benchmark for carbon-intensive grids
CARBON_INTENSITY_THRESHOLD = 450.0

# Base numerical features related to energy generation and fuel mix
RAW_FEATURE_COLUMNS = [
    # Demographics and economy
    "population",
    # Electricity Generation totals and per capita
    "electricity_generation",
    "electricity_demand",
    "per_capita_electricity",
    "electricity_demand_per_capita",
    # Fossil fuels
    "fossil_electricity",
    "fossil_elec_per_capita",
    "fossil_share_elec",
    "coal_electricity",
    "coal_elec_per_capita",
    "coal_share_elec",
    "gas_electricity",
    "gas_elec_per_capita",
    "gas_share_elec",
    "oil_electricity",
    "oil_elec_per_capita",
    "oil_share_elec",
    # Clean and Renewable Energy
    "renewables_electricity",
    "renewables_elec_per_capita",
    "renewables_share_elec",
    "hydro_electricity",
    "hydro_elec_per_capita",
    "hydro_share_elec",
    "solar_electricity",
    "solar_elec_per_capita",
    "solar_share_elec",
    "wind_electricity",
    "wind_elec_per_capita",
    "wind_share_elec",
    "nuclear_electricity",
    "nuclear_elec_per_capita",
    "nuclear_share_elec",
    "biofuel_electricity",
    "biofuel_elec_per_capita",
    "biofuel_share_elec",
    "other_renewable_electricity",
    "low_carbon_electricity",
    "low_carbon_share_elec",
    # Grid & consumption indicators
    "net_elec_imports",
    "net_elec_imports_share_demand",
    "primary_energy_consumption",
    "energy_per_capita",
    "energy_cons_change_twh",
]

# Informational / Identifiers
META_COLUMNS = [
    "country",
    "iso_code",
    "year"
]

