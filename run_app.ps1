
# Script to run the LTR Web Application

# 1. Start Backend (in a new window to see logs)
Write-Host "Starting Backend Service..."
Start-Process -FilePath "python" -ArgumentList "-m uvicorn app:app --reload --port 8000" -WorkingDirectory "webapp\backend"

# 2. Start Frontend (in a new window to keep it alive)
Write-Host "Starting Frontend Client..."
Start-Process -FilePath "npm" -ArgumentList "run dev" -WorkingDirectory "webapp\frontend"

Write-Host "---------------------------------------------------"
Write-Host "Application Launched!"
Write-Host "Backend API: http://localhost:8000"
Write-Host "Frontend UI: http://localhost:5173"
Write-Host "---------------------------------------------------"
Write-Host "If the browser doesn't open, please visit the Frontend UI URL manually."
