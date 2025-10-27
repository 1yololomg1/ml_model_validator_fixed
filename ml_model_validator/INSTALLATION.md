# Installation Guide - ML Model Validator

## System Requirements

- **Python**: 3.8 or higher
- **Operating System**: Windows 10/11, macOS 10.14+, or Linux (Ubuntu 20.04+)
- **RAM**: 2GB minimum, 4GB recommended
- **Disk Space**: 100MB for application + dependencies

## Installation Methods

### Method 1: Quick Install (Recommended)

**For Windows:**
```cmd
# 1. Ensure Python 3.8+ is installed
python --version

# 2. Navigate to application directory
cd path\to\ml_model_validator

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run application
python main.py
```

**For Mac/Linux:**
```bash
# 1. Ensure Python 3.8+ is installed
python3 --version

# 2. Navigate to application directory
cd /path/to/ml_model_validator

# 3. Install dependencies
pip3 install -r requirements.txt

# 4. Run application
python3 main.py
```

### Method 2: Virtual Environment (Best Practice)

**Windows:**
```cmd
# Create virtual environment
python -m venv venv

# Activate virtual environment
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run application
python main.py

# When done, deactivate
deactivate
```

**Mac/Linux:**
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip3 install -r requirements.txt

# Run application
python3 main.py

# When done, deactivate
deactivate
```

## Verifying Installation

### 1. Check Python Version
```bash
python --version
# Should show: Python 3.8.x or higher
```

### 2. Check Dependencies
```bash
pip list
# Should show: pandas, numpy, scipy, matplotlib, seaborn, openpyxl
```

### 3. Test Run
```bash
python main.py
# Application window should open
```

### 4. Test with Sample Data
1. Click "Browse..."
2. Select `sample_data_binary.csv`
3. Click "Analyze Model"
4. Results should appear in tabs

## Troubleshooting

### Issue: "python: command not found"

**Solution:**
- Ensure Python is installed and in PATH
- Windows: Download from https://python.org (check "Add to PATH" during install)
- Mac: `brew install python3`
- Linux: `sudo apt-get install python3`

### Issue: "No module named 'tkinter'"

**Solution:**
- **Windows/Mac**: Tkinter included with Python
- **Ubuntu/Debian**: `sudo apt-get install python3-tk`
- **Fedora**: `sudo dnf install python3-tkinter`
- **Arch**: `sudo pacman -S tk`

### Issue: "pip: command not found"

**Solution:**
```bash
# Windows
python -m ensurepip --upgrade

# Mac/Linux
python3 -m ensurepip --upgrade
```

### Issue: "Permission denied" when installing

**Solution:**
```bash
# Use --user flag
pip install --user -r requirements.txt

# Or use virtual environment (recommended)
```

### Issue: Dependencies fail to install

**Solution:**
```bash
# Upgrade pip first
pip install --upgrade pip

# Then install dependencies
pip install -r requirements.txt
```

### Issue: Application won't start

**Check:**
1. Python version: `python --version` (must be 3.8+)
2. Dependencies installed: `pip list`
3. Log file: `~/.ml_validator/ml_validator.log`
4. Error message in console

**Common fixes:**
```bash
# Reinstall dependencies
pip uninstall -y pandas numpy scipy matplotlib seaborn openpyxl
pip install -r requirements.txt

# Clear cache
rm -rf ~/.ml_validator/cache/

# Try with clean virtual environment
```

## Platform-Specific Notes

### Windows

**Recommended Python Installation:**
- Download from https://python.org
- Check "Add Python to PATH" during installation
- Use Command Prompt or PowerShell

**Running:**
```cmd
# Double-click run.bat
# Or
python main.py
```

### macOS

**Install Python via Homebrew:**
```bash
brew install python@3.11
```

**Running:**
```bash
# Make script executable
chmod +x run.sh
./run.sh

# Or directly
python3 main.py
```

### Linux

**Ubuntu/Debian:**
```bash
# Install Python and pip
sudo apt-get update
sudo apt-get install python3 python3-pip python3-tk

# Install dependencies
pip3 install -r requirements.txt

# Run
python3 main.py
```

**Fedora:**
```bash
sudo dnf install python3 python3-pip python3-tkinter
pip3 install -r requirements.txt
python3 main.py
```

## Post-Installation

### 1. Test with Sample Data

Try both included sample files:
- `sample_data_binary.csv` - Binary classification (2 classes)
- `sample_data_multiclass.csv` - Multi-class classification (3 classes)

### 2. Check Log Files

Log location: `~/.ml_validator/ml_validator.log`
```bash
# View log
cat ~/.ml_validator/ml_validator.log

# Watch log in real-time (Linux/Mac)
tail -f ~/.ml_validator/ml_validator.log
```

### 3. Prepare Your Data

Format your Excel/CSV file:
```
Actual,Predicted,Count
Class1,Class1,50
Class1,Class2,10
Class2,Class1,5
Class2,Class2,35
```

## Updating

To update dependencies:
```bash
pip install --upgrade -r requirements.txt
```

## Uninstalling

### Remove Application
```bash
# Delete application directory
rm -rf /path/to/ml_model_validator
```

### Remove User Data
```bash
# Remove logs and cache
rm -rf ~/.ml_validator
```

### Remove Dependencies (if using virtual environment)
```bash
# Just delete the venv folder
rm -rf venv
```

## Getting Help

If installation fails:

1. **Check Python version**: Must be 3.8+
2. **Check pip**: Ensure pip is working
3. **Review log**: `~/.ml_validator/ml_validator.log`
4. **Test dependencies individually**:
   ```bash
   python -c "import pandas; print('pandas OK')"
   python -c "import numpy; print('numpy OK')"
   python -c "import scipy; print('scipy OK')"
   python -c "import matplotlib; print('matplotlib OK')"
   python -c "import seaborn; print('seaborn OK')"
   python -c "import tkinter; print('tkinter OK')"
   ```

## Success Checklist

✅ Python 3.8+ installed  
✅ All dependencies installed  
✅ Application starts without errors  
✅ Sample data loads successfully  
✅ Analysis completes and shows results  
✅ No errors in log file  

**You're ready to validate ML models!**
