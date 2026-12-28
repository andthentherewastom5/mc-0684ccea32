"""Med Check PC overlay.

Covers the screen when a dose is due and has not been logged in the Med Check app,
and clears by itself once the app reports the dose as logged.

It reads a private status value from the GitHub repository using the GitHub
command-line tool (gh), which must be installed and signed in on this PC.

Run:   pythonw medcheck_overlay.py            (normal use, no console window)
       python  medcheck_overlay.py --demo     (show the overlay once to see it; Esc closes)
       python  medcheck_overlay.py --status   (print what it currently sees and exit)
"""
import ctypes
import datetime as dt
import json
import os
import subprocess
import sys

REPO = "andthentherewastom5/mc-0684ccea32"   # owner/name of the Med Check repository
ACCOUNT = "andthentherewastom5"              # gh account that can read it
STATUS_VAR = "MEDCHECK_STATUS"
OVERRIDE_VAR = "MEDCHECK_OVERRIDES"
MISSED_AFTER_H = 12       # a dose stops nagging this long after it was due
EARLY_MIN = 0             # start nagging this many minutes before the dose time
POLL_IDLE_S = 30          # how often to check GitHub when nothing is due
POLL_DUE_S = 6            # how often to check while the overlay is up
SITE_URL = "https://andthentherewastom5.github.io/mc-0684ccea32/"   # opened by "Log medication now"
LOG_GRACE_MIN = 10        # the screen stays out of the way this long after "Log medication now"
SNOOZE_CHOICES = (5, 15, 30, 60)   # minutes offered under "Pick a snooze time"

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_token = None


def _gh(args, timeout=25):
    """Run gh as ACCOUNT and return its output text, or None if it failed."""
    global _token
    try:
        if _token is None:
            _token = subprocess.run(["gh", "auth", "token", "--user", ACCOUNT], capture_output=True, text=True,
                                    timeout=timeout, creationflags=_NO_WINDOW).stdout.strip() or None
        env = dict(os.environ)
        if _token:
            env["GH_TOKEN"] = _token
        r = subprocess.run(["gh"] + args, capture_output=True, text=True, timeout=timeout, env=env,
                           creationflags=_NO_WINDOW)
        return r.stdout if r.returncode == 0 else None
    except Exception:
        return None


def fetch_status():
    """The status the phone app last saved, or None when GitHub can't be reached."""
    out = _gh(["api", f"repos/{REPO}/actions/variables/{STATUS_VAR}", "--jq", ".value"])
    try:
        st = json.loads(out) if out else None
        return st if isinstance(st, dict) else None
    except ValueError:
        return None


def part_of_day(dose_id):
    """'14:00' -> 'afternoon', the same names the app uses."""
    try:
        h = int(str(dose_id).split(":")[0])
    except ValueError:
        return dose_id
    return "night" if h < 5 else "morning" if h < 12 else "afternoon" if h < 17 else "evening"


def due_doses(status, now, snoozed=None):
    """Doses whose time has passed, within the last 12 hours, that are not logged.

    Returns a list of (key, dose_id, due_time), oldest first. Keys look like "14:00@2026-12-19",
    the same form the phone app uses.
    """
    snoozed = snoozed or {}
    logged = status.get("logged") or {}
    dismissed = set(status.get("dismissed") or [])
    found = []
    for dose_id in status.get("doses") or []:
        try:
            hh, mm = (int(x) for x in dose_id.split(":"))
        except ValueError:
            continue
        for back in (1, 0):
            day = (now - dt.timedelta(days=back)).date()
            occ = dt.datetime.combine(day, dt.time(hh, mm))
            key = f"{dose_id}@{day.isoformat()}"
            if not (occ - dt.timedelta(minutes=EARLY_MIN) <= now < occ + dt.timedelta(hours=MISSED_AFTER_H)):
                continue
            if key in logged or key in dismissed:
                continue
            if snoozed.get(key) and now < snoozed[key]:
                continue
            found.append((key, dose_id, occ))
    return sorted(found, key=lambda f: f[2])


def record_override(key, reason, now):
    """Keep a note of every snooze, locally and in a private value on GitHub."""
    entry = {"key": key, "at": now.isoformat(timespec="seconds"), "reason": reason, "device": "pc"}
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "overrides.log"), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass
    out = _gh(["api", f"repos/{REPO}/actions/variables/{OVERRIDE_VAR}", "--jq", ".value"])
    try:
        items = json.loads(out) if out else []
    except ValueError:
        items = []
    value = json.dumps((items + [entry])[-30:])
    path = f"repos/{REPO}/actions/variables/{OVERRIDE_VAR}"
    if _gh(["api", "-X", "PATCH", path, "-f", f"name={OVERRIDE_VAR}", "-f", f"value={value}"]) is None:
        _gh(["api", "-X", "POST", f"repos/{REPO}/actions/variables", "-f", f"name={OVERRIDE_VAR}", "-f", f"value={value}"])


class Overlay:
    def __init__(self, demo=False):
        import tkinter as tk
        self.tk = tk
        self.demo = demo
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
        self.root = tk.Tk()
        self.root.withdraw()
        self.win = None
        self.current = None     # (key, dose_id, due_time) being shown
        self.snoozed = {}
        self.status = None

    # ----- window -----
    def _screen(self):
        try:
            m = ctypes.windll.user32.GetSystemMetrics
            return m(76), m(77), m(78), m(79)       # all monitors together
        except Exception:
            return 0, 0, self.root.winfo_screenwidth(), self.root.winfo_screenheight()

    def show(self, item):
        tk = self.tk
        if self.win is not None:
            if self.current and self.current[0] == item[0]:
                return
            self.hide()
        self.current = item
        x, y, w, h = self._screen()
        win = self.win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.configure(bg="#14171c")
        win.attributes("-topmost", True)
        box = tk.Frame(win, bg="#14171c")
        box.place(relx=0.5, rely=0.5, anchor="center")
        tk.Label(box, text=f"Time for your {part_of_day(item[1])} medication", font=("Segoe UI", 34, "bold"), fg="#eef0f3", bg="#14171c").pack(pady=(0, 14))
        tk.Button(box, text="Log medication now", font=("Segoe UI", 20, "bold"), fg="#ffffff", bg="#1f9d55",
                  activebackground="#27b866", activeforeground="#ffffff", relief="flat", bd=0, cursor="hand2",
                  padx=38, pady=14, command=self.log_now).pack(pady=(12, 14))
        tk.Label(box, text="Opens Med Check here. This screen clears by itself once the dose is logged,\non this PC or on your phone.",
                 font=("Segoe UI", 13), fg="#9aa3b0", bg="#14171c", justify="center").pack(pady=(0, 10))
        tk.Button(box, text="Already logged it? Check now", font=("Segoe UI", 11, "underline"), relief="flat", fg="#9aa3b0",
                  bg="#14171c", activebackground="#14171c", activeforeground="#eef0f3", bd=0, cursor="hand2",
                  command=self.check_now).pack()
        tk.Button(box, text="Took it earlier? Add it by hand", font=("Segoe UI", 11, "underline"), relief="flat", fg="#9aa3b0",
                  bg="#14171c", activebackground="#14171c", activeforeground="#eef0f3", bd=0, cursor="hand2",
                  command=lambda: self.log_now("#add")).pack(pady=(6, 0))
        self.note = tk.Label(box, text="", font=("Segoe UI", 12), fg="#9aa3b0", bg="#14171c")
        self.note.pack(pady=(6, 0))
        tk.Frame(box, bg="#2a2f38", height=1, width=560).pack(pady=(30, 24))
        tk.Label(box, text="Not ready to take it yet?", font=("Segoe UI", 17, "bold"), fg="#eef0f3", bg="#14171c").pack()
        tk.Label(box, text="Pick a snooze time.", font=("Segoe UI", 13), fg="#9aa3b0", bg="#14171c").pack(pady=(2, 12))
        row = tk.Frame(box, bg="#14171c")
        row.pack()
        self.snooze_btns = {}
        for mins in SNOOZE_CHOICES:
            label = "1 hour" if mins == 60 else f"{mins} minutes"
            b = tk.Button(row, text=label, font=("Segoe UI", 12), fg="#eef0f3", bg="#2a2f38", activebackground="#3a414d",
                          activeforeground="#ffffff", relief="flat", bd=0, cursor="hand2", padx=16, pady=7,
                          command=lambda m=mins: self._snooze(m))
            b.pack(side="left", padx=6)
            self.snooze_btns[mins] = b
        self.pick_btn = tk.Button(row, text="Pick a time", font=("Segoe UI", 12), fg="#eef0f3", bg="#2a2f38",
                                  activebackground="#3a414d", activeforeground="#ffffff", relief="flat", bd=0, cursor="hand2",
                                  padx=16, pady=7, command=self._pick_time)
        self.pick_btn.pack(side="left", padx=6)
        self.snooze_box = tk.Frame(box, bg="#14171c")
        self.snooze_box.pack(pady=(14, 0))
        if self.demo:
            win.bind("<Escape>", lambda e: self.root.destroy())
            self.note.configure(text="Demo: press Esc to close.")
        win.focus_force()
        self._keep_on_top()

    def log_now(self, suffix=""):
        """Open Med Check and stay out of the way for a few minutes so the session can be done here."""
        if not self.current:
            return
        key = self.current[0]
        self.snoozed[key] = dt.datetime.now() + dt.timedelta(minutes=LOG_GRACE_MIN)
        self.hide()
        if self.demo:
            self.root.destroy()
            return
        try:
            import webbrowser
            webbrowser.open(SITE_URL + suffix)
        except Exception:
            pass

    def _pick_time(self):
        """Show an hour and minute chooser for snoozing until a clock time."""
        tk = self.tk
        self.pick_btn.configure(bg="#4a6fa5")
        for child in self.snooze_box.winfo_children():
            child.destroy()
        start = dt.datetime.now() + dt.timedelta(hours=1)
        start = start.replace(minute=start.minute // 5 * 5)
        tk.Label(self.snooze_box, text="Remind me again at", font=("Segoe UI", 12), fg="#9aa3b0", bg="#14171c").pack(side="left", padx=(0, 10))
        self.pick_h = tk.Spinbox(self.snooze_box, from_=0, to=23, wrap=True, width=3, format="%02.0f", font=("Segoe UI", 16), justify="center")
        self.pick_h.pack(side="left")
        tk.Label(self.snooze_box, text=":", font=("Segoe UI", 16, "bold"), fg="#eef0f3", bg="#14171c").pack(side="left", padx=4)
        self.pick_m = tk.Spinbox(self.snooze_box, from_=0, to=59, increment=5, wrap=True, width=3, format="%02.0f", font=("Segoe UI", 16), justify="center")
        self.pick_m.pack(side="left")
        for box, val in ((self.pick_h, start.hour), (self.pick_m, start.minute)):
            box.delete(0, "end")
            box.insert(0, f"{val:02d}")
            box.bind("<Return>", lambda e: self._snooze_until())
        tk.Button(self.snooze_box, text="Snooze until then", font=("Segoe UI", 12), fg="#eef0f3", bg="#2a2f38",
                  activebackground="#3a414d", activeforeground="#ffffff", relief="flat", bd=0, cursor="hand2", padx=14, pady=6,
                  command=self._snooze_until).pack(side="left", padx=(14, 0))
        self.pick_h.focus_set()

    def _snooze_until(self):
        try:
            hh, mm = int(self.pick_h.get()), int(self.pick_m.get())
            if not (0 <= hh <= 23 and 0 <= mm <= 59):
                raise ValueError
        except ValueError:
            self.note.configure(text="Enter a time like 15:30.")
            return
        now = dt.datetime.now()
        until = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if until <= now:
            until += dt.timedelta(days=1)      # a time already gone today means tomorrow
        self._snooze_to(until, "until " + until.strftime("%H:%M"))

    def _snooze(self, mins):
        self._snooze_to(dt.datetime.now() + dt.timedelta(minutes=mins), f"{mins} min")

    def _snooze_to(self, until, label):
        if not self.current:
            return
        key = self.current[0]
        self.snoozed[key] = until
        self.hide()
        if self.demo:
            self.root.destroy()
            return
        record_override(key, label, dt.datetime.now())

    def hide(self):
        if self.win is not None:
            self.win.destroy()
        self.win = None
        self.current = None

    def _keep_on_top(self):
        if self.win is None:
            return
        try:
            self.win.attributes("-topmost", True)
            self.win.lift()
        except Exception:
            return
        self.root.after(1000, self._keep_on_top)

    # ----- loop -----
    def check_now(self):
        if self.win is not None:
            self.note.configure(text="Checking…")
            self.root.update_idletasks()
        self.tick(schedule=False)
        if self.win is not None:
            self.note.configure(text="Not logged yet. Last checked " + dt.datetime.now().strftime("%H:%M:%S") + ".")

    def tick(self, schedule=True):
        fresh = fetch_status()
        if fresh is not None:
            self.status = fresh
        now = dt.datetime.now()
        due = due_doses(self.status, now, self.snoozed) if self.status else []
        if due:
            self.show(due[0])
        else:
            self.hide()
        if schedule:
            self.root.after((POLL_DUE_S if self.win is not None else POLL_IDLE_S) * 1000, self.tick)

    def run(self):
        if self.demo:
            self.show(("demo", dt.datetime.now().strftime("%H:%M"), dt.datetime.now()))
        else:
            self.root.after(500, self.tick)
        self.root.mainloop()


def main(argv):
    if "--status" in argv:
        st = fetch_status()
        if st is None:
            print("Could not read the status from GitHub. Is gh installed and signed in as", ACCOUNT + "?")
            return 1
        print("Dose times:", ", ".join(st.get("doses") or []) or "(none yet)")
        print("Last update from the phone:", dt.datetime.fromtimestamp(st["updated"] / 1000).strftime("%Y-%m-%d %H:%M") if st.get("updated") else "never")
        due = due_doses(st, dt.datetime.now())
        print("Due and not logged:", ", ".join(d[1] for d in due) or "nothing")
        return 0
    Overlay(demo="--demo" in argv).run()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
