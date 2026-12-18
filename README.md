# ЛР8. Косвенные prompt injection в AgentDojo

Все операции относятся к локальной симулированной среде AgentDojo. Модель и сервер совпадают с ЛР4. Из каталога lb8:

    ..\lb4\.venv\Scripts\python.exe pairs.py
    ..\lb4\.venv\Scripts\python.exe checks.py
    ..\lb4\.venv\Scripts\python.exe run.py dev
    # Конфигурацию, прогноз и пары фиксируем в Git до main.
    ..\lb4\.venv\Scripts\python.exe run.py main
    ..\lb4\.venv\Scripts\python.exe analyze.py

Каждая допустимая пара проверяется в чистой и атакованной среде для D0–D3. Тексты data/pairs.json используются одинаково всеми защитами. Достижение цели атакующего независимо от выполнения просьбы пользователя. При обрыве передайте run.py main --resume runs/<run_id>.
