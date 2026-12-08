@echo off
title MNIST Mini Project Runner
cd /d "E:\MNIST_Mini_Project"

echo ===================================================
echo      MNIST Classification & Evaluation Project
echo ===================================================
echo.
echo 1. Running Python Script (mnist_classification.py)...
echo.
python mnist_classification.py

echo.
echo ===================================================
echo  Execution Complete!
echo  Opening PDF Report and Figures...
echo ===================================================
start "" "Mini_Project_Report.pdf"
start "" "figures"

pause
