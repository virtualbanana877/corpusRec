@echo off
rem Windows 用ビルド: ダブルクリックまたは cmd から実行 (Python 3.10〜3.12 推奨)
setlocal
cd /d "%~dp0"

if not exist .venv (
  py -3 -m venv .venv || goto :err
)
call .venv\Scripts\activate.bat || goto :err
python -m pip install --upgrade pip || goto :err
python -m pip install -r requirements.txt || goto :err

pyinstaller --noconfirm --clean --windowed --name CorpusRecorder ^
  --icon icon.ico --add-data "icon.png;." ^
  --collect-all _sounddevice_data ^
  --collect-all _soundfile_data ^
  corpus_recorder.py || goto :err

echo.
echo ビルド完了: dist\CorpusRecorder\CorpusRecorder.exe
echo dist\CorpusRecorder フォルダごと配布してください(zip化推奨)。
pause
exit /b 0

:err
echo ビルドに失敗しました。
pause
exit /b 1
