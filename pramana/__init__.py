"""PRAMANA: Predictive Reasoning with Agronomic Multi-Agent Numerical Assessment.

A multi-agent agronomic verification framework for reliable crop-yield prediction.
Extension of: Hoque et al., "Incorporating Meteorological Data and Pesticide
Information to Forecast Crop Yields Using Machine Learning", IEEE Access 12 (2024),
DOI 10.1109/ACCESS.2024.3383309.

Package layout
--------------
pramana.data        loading, cleaning and integrating the public datasets
pramana.models      base-paper reproduction and the yield models (baseline / enhanced)
pramana.agents      Soil, Weather, Crop Requirement, Historical Evidence and Yield agents
pramana.engine      the verification engine (consistency score + ACCEPT/REVIEW/FLAG)
pramana.evaluation  scenario generation, metrics, ablation and sensitivity analysis
pramana.web         web application: database, verification service, API (frontend/ is its interface)
"""

__version__ = "1.0.0"
