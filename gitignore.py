from pathlib import Path

gitignore_content = """# ==========================================================
# Python
# ==========================================================
__pycache__/
*.py[cod]
*$py.class
*.so

# Virtual environments
.venv/
venv/
env/
ENV/

# Python packaging
build/
dist/
*.egg-info/
.eggs/
pip-wheel-metadata/

# IDEs
.vscode/
.idea/
*.iml

# Jupyter
.ipynb_checkpoints/

# Logs
logs/
*.log
tensorboard_logs/

# Testing
.pytest_cache/
.coverage
htmlcov/

# OS Files
.DS_Store
Thumbs.db

# Temporary files
*.tmp
*.bak
*.swp

# Outputs
outputs/
predictions/

!outputs/.gitkeep
!predictions/.gitkeep

# Training history
history.csv
history.json

# Generated plots
plots/
!plots/.gitkeep

# Cache
.cache/

# Large datasets
dataset/
datasets/
PlantVillage/
PlantDoc/

# Environment variables
.env

# NOTE:
# Do NOT ignore *.keras or *.h5
# so pretrained weights can be uploaded.
"""

Path(".gitignore").write_text(gitignore_content, encoding="utf-8")

print(".gitignore created successfully.")