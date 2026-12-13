"""Desktop GUI for AI310/CS361 Project 23: Faculty Timetable Scheduling.
Run with: python gui.py (from this folder) or use run_gui.bat in the project root.
"""
from __future__ import annotations

import csv
import os
import queue
import random
import threading
import traceback
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
import sys
for folder in (HERE, ROOT / "Data Model", ROOT / "MA"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from dataset_io import load_json
from GA_dataset import create_initial_population, get_ga_resources, get_valid_combinations
from evaluator import TimetableEvaluator
from GA_engine import GeneticAlgorithm
from MA_engine import MemeticAlgorithm

DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]


class TimetableGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Faculty Timetable Scheduler | Project 23")
        self.root.geometry("1180x760")
        self.root.minsize(980, 650)
        self.root.configure(bg="#f3f6fb")
        self.results = {}
        self.current_result = None
        self.events = queue.Queue()
        self._style()
        self._build()
        self.root.after(120, self._poll_events)

    def _style(self):
        s = ttk.Style()
        try: s.theme_use("clam")
        except tk.TclError: pass
        s.configure("TFrame", background="#f3f6fb")
        s.configure("Card.TFrame", background="white")
        s.configure("TLabel", background="#f3f6fb", foreground="#1f2937", font=("Segoe UI", 10))
        s.configure("Title.TLabel", font=("Segoe UI", 20, "bold"), foreground="#14213d")
        s.configure("Sub.TLabel", font=("Segoe UI", 10), foreground="#64748b")
        s.configure("CardTitle.TLabel", background="white", font=("Segoe UI", 10, "bold"), foreground="#475569")
        s.configure("Metric.TLabel", background="white", font=("Segoe UI", 19, "bold"), foreground="#14213d")
        s.configure("Accent.TButton", font=("Segoe UI", 10, "bold"), padding=(15, 9))
        s.map("Accent.TButton", background=[("active", "#1d4ed8"), ("!disabled", "#2563eb")], foreground=[("!disabled", "white")])
        s.configure("Treeview", rowheight=28, font=("Segoe UI", 9), background="white", fieldbackground="white")
        s.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build(self):
        header = ttk.Frame(self.root, padding=(22, 18, 22, 10))
        header.pack(fill="x")
        ttk.Label(header, text="Faculty Timetable Scheduler", style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text="AI310 / CS361 • Project 23 • Genetic Algorithm + Memetic Algorithm", style="Sub.TLabel").pack(anchor="w", pady=(3, 0))

        controls = ttk.LabelFrame(self.root, text="Run settings", padding=12)
        controls.pack(fill="x", padx=22, pady=(4, 12))
        self.dataset_var = tk.StringVar(value="small.json")
        self.algorithm_var = tk.StringVar(value="Compare GA & MA")
        self.population_var = tk.StringVar(value="30")
        self.generations_var = tk.StringVar(value="60")
        self.local_var = tk.StringVar(value="5")
        self.seed_var = tk.StringVar(value="42")

        def field(parent, label, var, values=None, width=15):
            box = ttk.Frame(parent)
            box.pack(side="left", padx=(0, 16))
            ttk.Label(box, text=label).pack(anchor="w", pady=(0, 4))
            if values:
                w = ttk.Combobox(box, textvariable=var, values=values, state="readonly", width=width)
            else:
                w = ttk.Entry(box, textvariable=var, width=width)
            w.pack()
            return w

        field(controls, "Dataset", self.dataset_var, ["small.json", "medium.json", "large.json", "comp01.json"], 17)
        field(controls, "Algorithm", self.algorithm_var, ["Compare GA & MA", "Genetic Algorithm (GA)", "Memetic Algorithm (MA)"], 24)
        field(controls, "Population", self.population_var, width=9)
        field(controls, "Generations", self.generations_var, width=9)
        field(controls, "MA local-search steps", self.local_var, width=10)
        field(controls, "Random seed", self.seed_var, width=8)
        self.run_btn = ttk.Button(controls, text="▶  Generate timetable", style="Accent.TButton", command=self.start_run)
        self.run_btn.pack(side="right", padx=(5, 0), pady=(17, 0))

        self.status_var = tk.StringVar(value="Ready. Choose settings and generate a timetable.")
        status = ttk.Frame(self.root, padding=(22, 0, 22, 8))
        status.pack(fill="x")
        ttk.Label(status, textvariable=self.status_var, style="Sub.TLabel").pack(side="left")
        self.progress = ttk.Progressbar(status, mode="indeterminate", length=190)
        self.progress.pack(side="right")

        metrics = ttk.Frame(self.root, padding=(22, 0, 22, 12))
        metrics.pack(fill="x")
        self.metric_vars = {}
        for key, label in [("hard", "Hard conflicts"), ("soft", "Soft violations"), ("fitness", "Fitness"), ("runtime", "Runtime (sec)")]:
            card = ttk.Frame(metrics, style="Card.TFrame", padding=13)
            card.pack(side="left", fill="x", expand=True, padx=(0, 10))
            ttk.Label(card, text=label, style="CardTitle.TLabel").pack(anchor="w")
            var = tk.StringVar(value="—")
            ttk.Label(card, textvariable=var, style="Metric.TLabel").pack(anchor="w", pady=(5, 0))
            self.metric_vars[key] = var

        body = ttk.Frame(self.root, padding=(22, 0, 22, 18))
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(body, width=285)
        right.pack(side="right", fill="y", padx=(12, 0))
        right.pack_propagate(False)

        top = ttk.Frame(left)
        top.pack(fill="x", pady=(0, 6))
        ttk.Label(top, text="Generated timetable", font=("Segoe UI", 12, "bold")).pack(side="left")
        self.method_var = tk.StringVar(value="GA")
        self.method_combo = ttk.Combobox(top, textvariable=self.method_var, values=["GA", "MA"], state="readonly", width=8)
        self.method_combo.pack(side="right")
        self.method_combo.bind("<<ComboboxSelected>>", lambda _e: self.show_method())
        self.day_var = tk.StringVar(value="All days")
        self.day_combo = ttk.Combobox(top, textvariable=self.day_var, values=["All days"] + DAYS, state="readonly", width=13)
        self.day_combo.pack(side="right", padx=8)
        self.day_combo.bind("<<ComboboxSelected>>", lambda _e: self.show_method())

        table_frame = ttk.Frame(left)
        table_frame.pack(fill="both", expand=True)
        cols = ("day", "time", "course", "lecturer", "group", "room", "students", "capacity")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings")
        headings = {"day":"Day", "time":"Time slot", "course":"Course", "lecturer":"Lecturer", "group":"Student group", "room":"Room", "students":"Students", "capacity":"Room capacity"}
        widths = {"day":90, "time":80, "course":90, "lecturer":90, "group":105, "room":65, "students":70, "capacity":90}
        for c in cols:
            self.tree.heading(c, text=headings[c])
            self.tree.column(c, width=widths[c], anchor="center")
        sy = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        sx = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sy.grid(row=0, column=1, sticky="ns")
        sx.grid(row=1, column=0, sticky="ew")
        table_frame.rowconfigure(0, weight=1); table_frame.columnconfigure(0, weight=1)

        ttk.Label(right, text="Run comparison", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 7))
        self.summary = tk.Text(right, height=13, wrap="word", font=("Segoe UI", 9), relief="flat", bg="white", padx=10, pady=10)
        self.summary.pack(fill="x")
        self.summary.insert("1.0", "GA and MA results will appear here after the run.\n\nMA = GA + local search.")
        self.summary.configure(state="disabled")
        ttk.Label(right, text="Generation progress", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(15, 7))
        self.chart_canvas = None
        self.chart_ax = None
        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            fig = Figure(figsize=(3.0, 2.8), dpi=90)
            self.chart_ax = fig.add_subplot(111)
            self.chart_canvas = FigureCanvasTkAgg(fig, master=right)
            self.chart_canvas.get_tk_widget().pack(fill="both", expand=True)
            self.chart_ax.set_title("Convergence: best fitness")
            self.chart_ax.set_xlabel("Generation")
            self.chart_ax.set_ylabel("Fitness")
            self.chart_ax.grid(True, alpha=0.25)
            self.chart_canvas.draw()
        except Exception:
            self.chart_canvas = None
            self.history = tk.Text(right, height=12, wrap="none", font=("Consolas", 8), relief="flat", bg="white", padx=10, pady=10)
            self.history.pack(fill="both", expand=True)
            self.history.insert("1.0", "Best fitness by generation\nMatplotlib is not installed.")
            self.history.configure(state="disabled")

        footer = ttk.Frame(self.root, padding=(22, 0, 22, 12))
        footer.pack(fill="x")
        ttk.Button(footer, text="Export displayed timetable (CSV)", command=self.export_csv).pack(side="left")
        ttk.Button(footer, text="Clear results", command=self.clear).pack(side="left", padx=8)
        ttk.Label(footer, text="Tip: start with small.json, population 30, generations 60.", style="Sub.TLabel").pack(side="right")

    def start_run(self):
        try:
            pop = int(self.population_var.get()); gens = int(self.generations_var.get())
            steps = int(self.local_var.get()); seed = int(self.seed_var.get())
            if pop < 4 or gens < 1 or steps < 0: raise ValueError
        except ValueError:
            messagebox.showerror("Invalid settings", "Population must be at least 4; generations at least 1; local-search steps 0 or more; seed must be an integer.")
            return
        dataset_path = ROOT / "Data Model" / "data" / self.dataset_var.get()
        if not dataset_path.exists():
            messagebox.showerror("Dataset not found", f"Could not find: {dataset_path}")
            return
        self.run_btn.configure(state="disabled")
        self.progress.start(10)
        self.status_var.set("Running algorithms… this may take a little while for larger datasets.")
        args = (str(dataset_path), self.algorithm_var.get(), pop, gens, steps, seed)
        threading.Thread(target=self._worker, args=args, daemon=True).start()

    def _worker(self, dataset_path, mode, pop_size, generations, local_steps, seed):
        try:
            dataset = load_json(dataset_path)
            course_sizes = {str(c.id): int(c.num_students) for c in dataset.courses}
            room_capacities = {str(r.id): int(r.capacity) for r in dataset.rooms}
            course_min_days = {str(c.id): int(getattr(c, "min_distinct_days", 1)) for c in dataset.courses}
            evaluator = TimetableEvaluator(
                get_valid_combinations(dataset),
                course_sizes=course_sizes,
                room_capacities=room_capacities,
                forbidden_slots=dataset.forbidden_slots,
                course_min_days=course_min_days,
            )
            days, timeslots, room_ids = get_ga_resources(dataset)
            outputs = {}
            methods = ["GA", "MA"] if mode == "Compare GA & MA" else (["GA"] if "Genetic" in mode else ["MA"])
            for method in methods:
                random.seed(seed)
                initial = create_initial_population(dataset, pop_size)
                common = dict(evaluator=evaluator, initial_population=initial, days=days,
                              timeslots=timeslots, room_ids=room_ids,
                              selection_name="Tournament", crossover_name="Uniform",
                              mutation_name="Random", generations=generations, patience=max(10, generations // 3))
                if method == "GA":
                    algorithm = GeneticAlgorithm(**common)
                else:
                    suitable_room_ids = {
                        course_id: [str(r.id) for r in dataset.rooms if int(r.capacity) >= size]
                        for course_id, size in course_sizes.items()
                    }
                    algorithm = MemeticAlgorithm(**common, local_search_steps=local_steps,
                                                 local_search_rate=0.5, neighbours_per_step=8,
                                                 use_delta_evaluation=False)
                    algorithm.suitable_room_ids = suitable_room_ids
                result = algorithm.run()
                outputs[method] = result
            self.events.put(("success", dataset, outputs))
        except Exception:
            self.events.put(("error", traceback.format_exc()))

    def _poll_events(self):
        try:
            while True:
                item = self.events.get_nowait()
                if item[0] == "success":
                    _, dataset, outputs = item
                    self.dataset = dataset
                    self.results = outputs
                    preferred = "MA" if "MA" in outputs else "GA"
                    self.method_var.set(preferred)
                    self.method_combo.configure(values=list(outputs.keys()))
                    self.day_var.set("All days")
                    self.show_method()
                    self._show_summary()
                    self.status_var.set(f"Finished successfully • {dataset.name} • {sum(len(r['best_solution']) for r in outputs.values())} scheduled lecture events")
                else:
                    self.status_var.set("Run failed. See error details.")
                    messagebox.showerror("Execution error", item[1])
                self.progress.stop()
                self.run_btn.configure(state="normal")
        except queue.Empty:
            pass
        self.root.after(120, self._poll_events)

    def show_method(self):
        method = self.method_var.get()
        if method not in self.results: return
        result = self.results[method]
        self.current_result = result
        for row in self.tree.get_children(): self.tree.delete(row)
        day_filter = self.day_var.get()
        genes = sorted(result["best_solution"], key=lambda g: (g.day, g.timeslot, g.course_id))
        for g in genes:
            day = DAYS[g.day] if g.day < len(DAYS) else f"Day {g.day + 1}"
            if day_filter != "All days" and day_filter != day: continue
            course_size = next((c.num_students for c in self.dataset.courses if str(c.id) == str(g.course_id)), 0)
            room_capacity = next((r.capacity for r in self.dataset.rooms if str(r.id) == str(g.room_id)), 0)
            self.tree.insert("", "end", values=(day, f"Slot {g.timeslot + 1}", g.course_id, g.lecturer_id, g.batch_id, g.room_id, course_size, room_capacity))
        self.metric_vars["hard"].set(str(result["hard_violations"]))
        self.metric_vars["soft"].set(str(result["soft_violations"]))
        self.metric_vars["fitness"].set(f"{result['best_fitness']:.5f}")
        self.metric_vars["runtime"].set(f"{result['runtime']:.2f}")
        self._show_history(result)

    def _show_summary(self):
        lines = []
        for name, r in self.results.items():
            lines += [f"{name}", f"  Hard conflicts: {r['hard_violations']}", f"  Soft violations: {r['soft_violations']}",
                      f"  Fitness: {r['best_fitness']:.6f}", f"  Runtime: {r['runtime']:.2f}s", f"  Generations: {r['generations']}"]
            if name == "MA":
                lines.append(f"  Local-search improvements: {r.get('local_search_improvements', 0)}")
            lines.append("")
        if "GA" in self.results and "MA" in self.results:
            ga, ma = self.results["GA"], self.results["MA"]
            winner = "MA" if (ma["hard_violations"], ma["soft_violations"]) < (ga["hard_violations"], ga["soft_violations"]) else "GA / tie"
            lines.append(f"Better violation score: {winner}")
        self.summary.configure(state="normal"); self.summary.delete("1.0", "end"); self.summary.insert("1.0", "\n".join(lines)); self.summary.configure(state="disabled")

    def _show_history(self, result):
        if self.chart_ax is not None:
            self.chart_ax.clear()
            for name, data in self.results.items():
                values = data.get("best_history", [])
                if values:
                    self.chart_ax.plot(range(1, len(values) + 1), values, label=name)
            self.chart_ax.set_title("GA vs MA convergence" if len(self.results) > 1 else f"{self.method_var.get()} convergence")
            self.chart_ax.set_xlabel("Generation")
            self.chart_ax.set_ylabel("Best fitness")
            self.chart_ax.grid(True, alpha=0.25)
            if len(self.results) > 1:
                self.chart_ax.legend()
            self.chart_canvas.draw_idle()
        elif hasattr(self, "history"):
            vals = result.get("best_history", [])
            lines = ["Gen     Best fitness"] + [f"{i+1:>3}     {v:.6f}" for i, v in enumerate(vals)]
            self.history.configure(state="normal"); self.history.delete("1.0", "end"); self.history.insert("1.0", "\n".join(lines)); self.history.configure(state="disabled")

    def export_csv(self):
        if not self.current_result:
            messagebox.showinfo("No timetable", "Run an algorithm first."); return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")], initialfile=f"timetable_{self.method_var.get().lower()}.csv")
        if not path: return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["Day", "Time slot", "Course", "Lecturer", "Student group", "Room", "Students", "Room capacity"])
            for g in sorted(self.current_result["best_solution"], key=lambda x:(x.day,x.timeslot)):
                day = DAYS[g.day] if g.day < len(DAYS) else f"Day {g.day+1}"
                course_size = next((c.num_students for c in self.dataset.courses if str(c.id) == str(g.course_id)), 0)
                room_capacity = next((r.capacity for r in self.dataset.rooms if str(r.id) == str(g.room_id)), 0)
                w.writerow([day, g.timeslot+1, g.course_id, g.lecturer_id, g.batch_id, g.room_id, course_size, room_capacity])
        messagebox.showinfo("Export complete", f"Saved timetable to:\n{path}")

    def clear(self):
        self.results = {}; self.current_result = None
        for row in self.tree.get_children(): self.tree.delete(row)
        for var in self.metric_vars.values(): var.set("—")
        self.status_var.set("Results cleared.")
        self.method_combo.configure(values=["GA", "MA"])


def main():
    root = tk.Tk()
    TimetableGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
