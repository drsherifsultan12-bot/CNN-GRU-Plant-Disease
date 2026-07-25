import tensorflow as tf
from preprocessing import Config
from model import create_cnn_gru_model

# NOTE: only gru_units is actually wired into create_cnn_gru_model().
# Bidirectional/two-layer/alternate-traversal variants shown in paper
# Section 5.7.1/5.7.3 (Tables 14/19) are NOT implemented in model.py and
# would need dedicated model-building code to reproduce; listing them here
# without an implementation would silently misreport results, so this
# script only sweeps the hidden-size dimension it can actually build.
def run_ablation_study():
    gru_unit_options = [64, 128, 256]

    print("Running GRU hidden-size ablation (paper Section 5.7.3)...")
    for units in gru_unit_options:
        model = create_cnn_gru_model(gru_units=units)
        print(f"GRU hidden units={units} | Total Params: {model.count_params():,}")

if __name__ == "__main__":
    run_ablation_study()
