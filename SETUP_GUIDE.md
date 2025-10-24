# 🚀 Setup Guide for PRC 2025 Challenge - Ultimate Fuel Predictor

## 📋 Prerequisites

Before starting, ensure you have:
- Python 3.8 or higher installed
- PowerShell or Command Prompt access
- At least 4GB of free disk space
- Internet connection for downloading packages

## 🔧 Step-by-Step Setup Instructions


### Step 1: Create Virtual Environment

Create a new virtual environment named `prc_env`:

```powershell
python -m venv prc_env
```

### Step 2: Activate Virtual Environment

Activate the virtual environment:

```powershell
# For PowerShell
.\prc_env\Scripts\Activate.ps1

# If you get execution policy error, run this first:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Then try activation again
.\prc_env\Scripts\Activate.ps1
```

You should see `(prc_env)` at the beginning of your command prompt, indicating the virtual environment is active.

### Step 3: Upgrade pip

Ensure you have the latest version of pip:

```powershell
python -m pip install --upgrade pip
```

### Step 4: Install Core Dependencies

Install the essential packages in the following order:

#### 4.1 Core Scientific Computing
```powershell
pip install numpy==1.24.3
pip install pandas==2.0.3
pip install scipy==1.11.1
```

#### 4.2 Machine Learning Libraries
```powershell
pip install scikit-learn==1.3.0
pip install joblib==1.3.1
```

#### 4.3 Advanced ML Libraries
```powershell
pip install xgboost==1.7.6
pip install lightgbm==4.0.0
pip install catboost==1.2
```

#### 4.4 Deep Learning (PyTorch)
```powershell
# For CPU-only version (recommended for most users)
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cpu

# For GPU version (if you have CUDA-compatible GPU)
# pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
```

#### 4.5 Hyperparameter Optimization
```powershell
pip install optuna==3.2.0
pip install bayesian-optimization==1.4.3
```

#### 4.6 Data Visualization
```powershell
pip install matplotlib==3.7.2
pip install seaborn==0.12.2
pip install plotly==5.15.0
```

#### 4.7 Data I/O
```powershell
pip install pyarrow==12.0.1
pip install fastparquet==2023.7.0
```

#### 4.8 Additional Utilities
```powershell
pip install tqdm==4.65.0
pip install psutil==5.9.5
```

### Step 5: Create Requirements File

Create a requirements.txt file for future use:

```powershell
pip freeze > requirements.txt
```

### Step 6: Verify Installation

Test that all major libraries are working:

```powershell
python -c "import numpy, pandas, sklearn, xgboost, lightgbm, catboost, torch, optuna, matplotlib, seaborn, plotly; print('All libraries imported successfully!')"
```

## 🎯 Quick Installation (Alternative Method)

If you prefer a single command installation, you can create and use this requirements.txt:

### Create requirements.txt file:

```powershell
# Create the requirements file
@"
numpy==1.24.3
pandas==2.0.3
scipy==1.11.1
scikit-learn==1.3.0
joblib==1.3.1
xgboost==1.7.6
lightgbm==4.0.0
catboost==1.2
torch==2.0.1
torchvision==0.15.2
torchaudio==2.0.2
optuna==3.2.0
bayesian-optimization==1.4.3
matplotlib==3.7.2
seaborn==0.12.2
plotly==5.15.0
pyarrow==12.0.1
fastparquet==2023.7.0
tqdm==4.65.0
psutil==5.9.5
"@ | Out-File -FilePath requirements.txt -Encoding utf8
```

### Install all at once:

```powershell
pip install -r requirements.txt
```

## 🧪 Test the Installation

Run a quick test to ensure everything is working:

```powershell
python -c "
import sys
print(f'Python version: {sys.version}')
print('Testing imports...')

try:
    import numpy as np
    print('✓ NumPy:', np.__version__)
    
    import pandas as pd
    print('✓ Pandas:', pd.__version__)
    
    import sklearn
    print('✓ Scikit-learn:', sklearn.__version__)
    
    import xgboost as xgb
    print('✓ XGBoost:', xgb.__version__)
    
    import lightgbm as lgb
    print('✓ LightGBM:', lgb.__version__)
    
    import catboost as cb
    print('✓ CatBoost:', cb.__version__)
    
    import torch
    print('✓ PyTorch:', torch.__version__)
    
    import optuna
    print('✓ Optuna:', optuna.__version__)
    
    import matplotlib
    print('✓ Matplotlib:', matplotlib.__version__)
    
    import plotly
    print('✓ Plotly:', plotly.__version__)
    
    print('\n🎉 All libraries installed successfully!')
    
except ImportError as e:
    print(f'❌ Import error: {e}')
"
```

## 🚀 Ready to Run!

Once installation is complete, you can run the pipeline:

### Quick Test Run:
```powershell
python run_ultimate_pipeline.py --mode train --quick
```

### Full Pipeline:
```powershell
python run_ultimate_pipeline.py --mode full --comprehensive
```

## 🔧 Troubleshooting

### Common Issues and Solutions:

#### 1. PowerShell Execution Policy Error
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

#### 2. pip is not recognized
```powershell
python -m pip install --upgrade pip
```

#### 3. Virtual environment not activating
```powershell
# Try using the full path
Prc_challange\prc_env\Scripts\Activate.ps1
```

#### 4. Package installation fails
```powershell
# Try installing with --user flag
pip install --user package_name

# Or upgrade pip first
python -m pip install --upgrade pip
```

#### 5. Memory issues during installation
```powershell
# Install packages one by one instead of all at once
# Use --no-cache-dir flag
pip install --no-cache-dir package_name
```

## 📊 System Requirements

### Minimum Requirements:
- **RAM**: 8GB (16GB recommended)
- **Storage**: 4GB free space
- **CPU**: Multi-core processor (4+ cores recommended)
- **Python**: 3.8 or higher

### Recommended for Best Performance:
- **RAM**: 16GB or more
- **Storage**: SSD with 10GB+ free space
- **CPU**: 8+ cores
- **GPU**: CUDA-compatible (optional, for deep learning acceleration)

