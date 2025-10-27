#!/bin/bash

echo "Starting ML Model Validator..."
echo

python3 main.py

if [ $? -ne 0 ]; then
    echo
    echo "Error: Application failed to start"
    echo "Please ensure Python 3.8+ and all dependencies are installed"
    echo "Run: pip3 install -r requirements.txt"
    read -p "Press enter to continue..."
fi
