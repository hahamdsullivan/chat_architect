@echo off
REM NBC 2016 RAG System - Quick Start Script

echo ========================================
echo NBC 2016 RAG System
echo ========================================

echo.
echo This script will:
echo   1. Start Docker services (Qdrant + Neo4j)
echo   2. Run ingestion (limited to 5 batches for testing)
echo   3. Start the FastAPI server
echo   4. Open the Streamlit UI
echo.

set /p confirm="Continue? (Y/N): "
if /i not "%confirm%"=="Y" exit /b 1

echo.
echo [1/4] Starting Docker services...
docker-compose up -d
if errorlevel 1 (
    echo Failed to start Docker services. Make sure Docker is running.
    exit /b 1
)
echo Waiting for services to be ready...
timeout /t 10 /nobreak > nul

echo.
echo [2/4] Installing dependencies (if needed)...
pip install -q -r requirements.txt

echo.
echo [3/4] Running ingestion (5 batches for demo)...
python scripts/ingest.py --batch-limit 5
if errorlevel 1 (
    echo Ingestion failed. Check logs above.
    exit /b 1
)

echo.
echo [4/4] Starting API and UI...
echo   API:  http://localhost:8000
echo   Docs: http://localhost:8000/docs
echo   UI:   http://localhost:8501
echo.

REM Start API in background
start "NBC API" python api.py

REM Wait a moment for API to start
timeout /t 3 /nobreak > nul

REM Open Streamlit
start "" streamlit run ui.py --server.port 8501

echo Done! Open http://localhost:8501 in your browser.
echo Press Ctrl+C in this window to stop all services.

pause
