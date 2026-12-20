"""Local, manually reported status dashboard for Codex workers."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tkinter as tk
from tkinter import ttk

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "outputs" / "agent_status.json"
ACTIVITY = ROOT / "outputs" / "agent_activity.log"
STATUS_DIR = ROOT / "outputs" / "agents"
ALLOWED = {"queued", "running", "review", "done", "blocked"}
AGENTS = tuple(f"AI {i}" for i in range(1, 5))


def update(agent, state, task, progress, note):
    if agent not in AGENTS:
        raise ValueError("Agent must be AI 1 through AI 4")
    if state not in ALLOWED or type(progress) is not int or not 0 <= progress <= 100:
        raise ValueError("Invalid state or progress")
    if not isinstance(task, str) or not isinstance(note, str):
        raise ValueError("Task and note must be text")
    STATUS_DIR.mkdir(parents=True, exist_ok=True)
    updated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    entry = {"name": agent, "status": state, "task": task[:200],
             "progress": progress, "note": note[:300], "updated": updated}
    path = STATUS_DIR / f"AI_{agent[-1]}.json"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    # Each worker owns its own append-only log, so concurrent updates cannot clobber it.
    with (STATUS_DIR / f"AI_{agent[-1]}.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{updated} | {agent} | {state} | {note[:300]}\n")


class Dashboard:
    def __init__(self, root):
        self.root = root
        root.title("SmartClassroom · AI worker dashboard")
        root.geometry("900x600")
        root.minsize(720, 450)
        ttk.Label(root, text="SmartClassroom · AI đang chạy", font=("Segoe UI", 18, "bold")).pack(anchor="w", padx=16, pady=(14, 4))
        ttk.Label(root, text="Trạng thái do từng worker ghi vào file local, tự làm mới mỗi giây.").pack(anchor="w", padx=16, pady=(0, 12))
        self.cards = {}
        for i in range(1, 5):
            box = ttk.LabelFrame(root, text=f"AI {i}", padding=8)
            box.pack(fill="x", padx=16, pady=4)
            status = ttk.Label(box, text="queued · 0%", width=22)
            status.grid(row=0, column=0, sticky="w")
            bar = ttk.Progressbar(box, maximum=100, length=180)
            bar.grid(row=0, column=1, padx=8)
            task = ttk.Label(box, text="Chưa nhận việc", wraplength=500)
            task.grid(row=0, column=2, sticky="w")
            box.columnconfigure(2, weight=1)
            note = ttk.Label(box, text="", foreground="#555")
            note.grid(row=1, column=2, sticky="w")
            self.cards[f"AI {i}"] = status, bar, task, note
        ttk.Label(root, text="Nhật ký hoạt động", font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=16, pady=(12, 3))
        self.log = tk.Text(root, height=9, state="disabled", wrap="word")
        self.log.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        self.refresh()

    def refresh(self):
        try:
            lines = []
            for agent in AGENTS:
                status, bar, task, note = self.cards[agent]
                path = STATUS_DIR / f"AI_{agent[-1]}.json"
                item = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
                    "status": "queued", "progress": 0, "task": "Chưa nhận việc",
                    "note": "Chưa có lần cập nhật từ worker."}
                if (item.get("name", agent) != agent or item.get("status") not in ALLOWED
                        or type(item.get("progress")) is not int
                        or not 0 <= item["progress"] <= 100
                        or not isinstance(item.get("task", ""), str)
                        or not isinstance(item.get("note", ""), str)):
                    raise ValueError(f"Trạng thái {agent} không hợp lệ")
                age = "chưa báo cáo"
                if item.get("updated"):
                    then = datetime.fromisoformat(item["updated"])
                    if then.tzinfo is None:
                        raise ValueError("Timestamp không có timezone")
                    age = f"{max(0, int((datetime.now(timezone.utc)-then).total_seconds()))}s trước"
                status.configure(text=f"{item['status']} · {item['progress']}% · {age}")
                bar["value"] = item["progress"]
                task.configure(text=item["task"][:200])
                note.configure(text=item["note"][:300])
                log_path = STATUS_DIR / f"AI_{agent[-1]}.log"
                if log_path.exists():
                    lines.extend(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:])
            if lines:
                lines.sort()
                lines = lines[-40:]
                self.log.configure(state="normal")
                self.log.delete("1.0", "end")
                self.log.insert("end", "\n".join(lines))
                self.log.see("end")
                self.log.configure(state="disabled")
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            self.root.title(f"SmartClassroom · chờ trạng thái: {exc}")
        self.root.after(1000, self.refresh)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    cmd = sub.add_parser("update")
    cmd.add_argument("agent", choices=[f"AI {i}" for i in range(1, 5)])
    cmd.add_argument("status", choices=sorted(ALLOWED))
    cmd.add_argument("progress", type=int)
    cmd.add_argument("task")
    cmd.add_argument("--note", default="")
    args = parser.parse_args()
    if args.command == "update":
        update(args.agent, args.status, args.task, args.progress, args.note)
        return
    root = tk.Tk()
    Dashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
