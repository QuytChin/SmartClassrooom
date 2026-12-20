# AI worker dashboard

Run visibly from the project root:

```powershell
python tools/ai_dashboard.py
```

The window reads `outputs/agent_status.json` and `outputs/agent_activity.log` once per second. It shows four slots. Workers report status manually, so the dashboard reflects their latest report and does not connect to an AI API or prove that a process is still alive.

Update one worker and append an activity line:

```powershell
python tools/ai_dashboard.py update "AI 1" running 35 "Check detector metrics" --note "Reading the existing MOT run"
```

Allowed states are `queued`, `running`, `review`, `done`, and `blocked`. Progress is 0 to 100. Use `done` when the work is finished, then include the result in the activity note. Dashboard data stays under ignored `outputs/`.
