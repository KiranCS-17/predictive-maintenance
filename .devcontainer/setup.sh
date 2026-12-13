#!/usr/bin/env bash
# Runs once when the codespace is created: install the pinned libraries and make sure a loadable model exists.
set -euo pipefail

pip install --user -r requirements.txt

# A model pickled with a different scikit-learn version raises InconsistentVersionWarning (a UserWarning);
# treat that, or a missing model, as "rebuild the model with the pipeline".
if python -W error::UserWarning -c "import joblib; joblib.load('models/best_model.joblib')" 2>/dev/null; then
    echo "Model models/best_model.joblib loads cleanly."
else
    echo "Model missing or built with other library versions - rebuilding it with the ML pipeline."
    python pipeline/validate_data.py
    python pipeline/prepare_data.py
    python pipeline/train_model.py
fi
python backend/test_api.py
