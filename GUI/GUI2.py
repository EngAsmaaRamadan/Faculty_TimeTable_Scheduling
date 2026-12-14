import traceback
import os
import sys
import threading
import matplotlib
import queue
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
# --- make the sibling folders importable ------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "GA"))
sys.path.insert(0, os.path.join(ROOT, "MA"))
sys.path.insert(0, os.path.join(ROOT, "Data Model"))

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

sys.path.append(str(ROOT_DIR / "Data Model"))
sys.path.append(str(ROOT_DIR / "MA"))
sys.path.append(str(ROOT_DIR / "GA"))

# --- matplotlib: MUST select TkAgg before importing any backend ------

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# --- the team's backend -----------------------------------------------
import GA_dataset
from GA_dataset import (
    load_ga_dataset, create_initial_population,
    get_ga_resources, get_valid_combinations, get_conflicting_pairs
)
from evaluator import TimetableEvaluator
from GA_engine import GeneticAlgorithm
from MA_engine import MemeticAlgorithm
from GA_operators import SELECTION_METHODS, CROSSOVER_METHODS, MUTATION_METHODS
from generator import generate_dataset
import baseline

DATA_DIR = os.path.join(ROOT, "Data Model", "data")
DATASETS = {
    "small": os.path.join(DATA_DIR, "small.json"),
    "medium": os.path.join(DATA_DIR, "medium.json"),
    "large": os.path.join(DATA_DIR, "large.json"),
    "comp01": os.path.join(DATA_DIR, "comp01.json"),
}

RESULT_COLUMNS = [
    "Selection", "Crossover", "Mutation", "Generations",
    "Runtime", "Fitness", "Hard", "Soft",
]

# ----------------------------------------------------------------------
# 1. WORKER THREAD (Prevents GUI Freezing)
# ----------------------------------------------------------------------
result_queue = queue.Queue()
stop_event = threading.Event()

class WorkerThread(threading.Thread):
    def __init__(self, mode, config):
        super().__init__(daemon=True)
        self.mode = mode  # "single", "all", or "compare"
        self.config = config

    def run(self):
        try:
            if self.mode == "single":
                self.run_single()
            elif self.mode == "all":
                self.run_all()
            elif self.mode == "compare":
                self.run_comparison()
        except Exception:
            error_details = traceback.format_exc()
            result_queue.put(("error", error_details))
            stop_event.is_set()

    def _setup_backend(self):
        if self.config["dataset_name"] == "custom":
            dataset = generate_dataset(
                n_courses=self.config["in_courses"],
                n_lecturers=self.config["in_lecturers"],
                n_rooms=self.config["in_rooms"],
                n_groups=self.config["in_groups"],
                seed=42
            )
        else:
            GA_dataset.DATASET_FILE = self.config["dataset_file"]
            dataset = load_ga_dataset()

        days, timeslots, room_ids = get_ga_resources(dataset)

        # Build a COMPLETE evaluator (matches run_GA.py)
        evaluator = TimetableEvaluator(
            valid_combinations=get_valid_combinations(dataset),
            course_sizes={str(c.id): int(c.num_students) for c in dataset.courses},
            room_capacities={str(r.id): int(r.capacity) for r in dataset.rooms},
            forbidden_slots=dataset.forbidden_slots,
            course_min_days={str(c.id): int(getattr(c, "min_distinct_days", 1))
                for c in dataset.courses},
            conflicting_pairs=get_conflicting_pairs(dataset),
        )

        population = create_initial_population(dataset, self.config["population_size"])

        suitable_rooms = {}
        for course in dataset.courses:
            course_id = str(course.id)
            size = int(course.num_students)
            suitable_rooms[course_id] = [
                str(r.id) for r in dataset.rooms if int(r.capacity) >= size
            ]

        return dataset, days, timeslots, room_ids, evaluator, population, suitable_rooms

    def run_single(self):
        dataset, days, timeslots, room_ids, evaluator, population, suitable_rooms = self._setup_backend()

        common = dict(
            evaluator=evaluator, initial_population=population,
            days=days, timeslots=timeslots, room_ids=room_ids,
            selection_name=self.config["selection"],
            crossover_name=self.config["crossover"],
            mutation_name=self.config["mutation"],
            crossover_rate=self.config["crossover_rate"],
            generations=self.config["generations"],
            mutation_rate=self.config["mutation_rate"],
            patience=self.config["patience"],
            suitable_rooms=suitable_rooms
        )

        if self.config["algorithm"] == "MA":
            algorithm = MemeticAlgorithm(
                local_search_steps=self.config["ls_steps"],
                local_search_rate=self.config["ls_rate"],
               #neighbours_per_step=self.config["ls_neighbours"],
                neighbours_per_step=8,

              use_delta_evaluation=False,
                **common
            )
        else:
            algorithm = GeneticAlgorithm(**common)

        result = algorithm.run(stop_event=stop_event)
        result["_dataset"] = dataset
        result.setdefault("algorithm", self.config["algorithm"])

        result_queue.put(("single", result))

    def run_all(self):
        dataset, days, timeslots, room_ids, evaluator, population, suitable_rooms = self._setup_backend()

        AlgorithmClass = MemeticAlgorithm if self.config["algorithm"] == "MA" else GeneticAlgorithm

        extra_kwargs = {}
        if self.config["algorithm"] == "MA":
            extra_kwargs = dict(
                local_search_steps=self.config["ls_steps"],
                local_search_rate=self.config["ls_rate"],
               # neighbours_per_step=self.config["ls_neighbours"],
                neighbours_per_step=8,

               # use_delta_evaluation=True
                use_delta_evaluation=False
            )

        total = len(SELECTION_METHODS) * len(CROSSOVER_METHODS) * len(MUTATION_METHODS)
        counter = 0
        results = []

        for sel in SELECTION_METHODS:
            if stop_event.is_set():
                result_queue.put(("all_done", results))
                return
            for xov in CROSSOVER_METHODS:
                for mut in MUTATION_METHODS:
                    if stop_event.is_set():
                        result_queue.put(("all_done", results))
                        return
                    counter += 1
                    algo = AlgorithmClass(
                        evaluator=evaluator, initial_population=population,
                        days=days, timeslots=timeslots, room_ids=room_ids,
                        selection_name=sel, crossover_name=xov, mutation_name=mut,
                        crossover_rate=self.config["crossover_rate"],
                        generations=self.config["generations"],
                        mutation_rate=self.config["mutation_rate"],
                        patience=self.config["patience"],
                        suitable_rooms=suitable_rooms,
                        **extra_kwargs
                    )

                    result = algo.run()
                    result["_dataset"] = dataset
                    result.setdefault("algorithm", self.config["algorithm"])
                    results.append(result)

                    result_queue.put(("experiment", counter, total, result))

        result_queue.put(("all_done", results))

    def run_comparison(self):
        """Runs GA and MA only on the chosen dataset and returns a summary."""
        dataset, days, timeslots, room_ids, evaluator, population, suitable_rooms = (
            self._setup_backend()
        )

        # 1. GA
        ga = GeneticAlgorithm(
            evaluator=evaluator, initial_population=population,
            days=days, timeslots=timeslots, room_ids=room_ids,
            selection_name=self.config["selection"],
            crossover_name=self.config["crossover"],
            mutation_name=self.config["mutation"],
            crossover_rate=self.config["crossover_rate"],
            generations=self.config["generations"],
            mutation_rate=self.config["mutation_rate"],
            patience=self.config["patience"],

            suitable_rooms=suitable_rooms
        )
        ga_res = ga.run()

        # 2. MA
        ma = MemeticAlgorithm(
            evaluator=evaluator, initial_population=population,
            days=days, timeslots=timeslots, room_ids=room_ids,
            selection_name=self.config["selection"],
            crossover_name=self.config["crossover"],
            mutation_name=self.config["mutation"],
            crossover_rate=self.config["crossover_rate"],# <___>
            generations=self.config["generations"],
            mutation_rate=self.config["mutation_rate"],  # <___>
            patience=self.config["patience"],# <___>
            local_search_steps=self.config["ls_steps"],
            local_search_rate=self.config["ls_rate"],  # <___>
            neighbours_per_step=8,  # <___>
            use_delta_evaluation=False, # <___>


            suitable_rooms=suitable_rooms
        )
        ma_res = ma.run()

        comp_results = []

        # Add GA
        comp_results.append((
            "GA",
            ga_res["selection"],
            ga_res["crossover"],
            ga_res["mutation"],
            f"{ga_res['runtime']:.2f}",
            f"{ga_res['best_fitness']:.6f}",
            str(ga_res['hard_violations']),
            str(ga_res['soft_violations'])
        ))

        # Add MA
        comp_results.append((
            "MA",
            ma_res["selection"],
            ma_res["crossover"],
            ma_res["mutation"],
            f"{ma_res['runtime']:.2f}",
            f"{ma_res['best_fitness']:.6f}",
            str(ma_res['hard_violations']),
            str(ma_res['soft_violations'])
        ))

        result_queue.put(("comparison_done", comp_results))

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Timetable - GA / MA")
        self.root.geometry("1500x850")

        self.controls = ttk.Frame(self.root, padding=10)
        self.controls.pack(side="left", fill="y")

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(side="left", fill="both", expand=True, padx=6, pady=6)

        self.tab_timetable = ttk.Frame(self.notebook, padding=6)
        self.tab_results = ttk.Frame(self.notebook, padding=6)
        self.tab_convergence = ttk.Frame(self.notebook, padding=6)

        self.notebook.add(self.tab_timetable, text="Timetable")
        self.notebook.add(self.tab_results, text="Results table")
        self.notebook.add(self.tab_convergence, text="Convergence")

        self._build_controls()
        self._build_timetable_tab()
        self._build_results_tab()
        self._build_chart()

    def _lock_column_resize(self, event):
        return "break"

    def _build_controls(self):
        row = 0
        self.algo_box = self._combo("Algorithm", ["GA", "MA"], row); row += 1
        self.algo_box.bind("<<ComboboxSelected>>", self._on_algo_change)

        self.data_box = self._combo("Dataset", list(DATASETS) + ["custom"], row); row += 1
        self.data_box.bind("<<ComboboxSelected>>", self._toggle_custom_data)

        self.in_courses_spin = self._spin("Num Courses", 5, 100, 20, row); row += 1
        self.in_lecturers_spin = self._spin("Num Lecturers", 5, 50, 10, row); row += 1
        self.in_rooms_spin = self._spin("Num Rooms", 1, 20, 5, row); row += 1
        self.in_groups_spin = self._spin("Num Groups", 1, 50, 8, row); row += 1
        self._toggle_custom_data()

        self.sel_box = self._combo("Selection", list(SELECTION_METHODS), row); row += 1
        self.xover_box = self._combo("Crossover", list(CROSSOVER_METHODS), row); row += 1
        self.mut_box = self._combo("Mutation", list(MUTATION_METHODS), row); row += 1

        self.pop_spin = self._spin("Population", 4, 500, 50, row); row += 1
        self.gen_spin = self._spin("Generations", 1, 5000, 200, row); row += 1
        self.patience_spin = self._spin("Patience", 1, 500, 40, row); row += 1
        self.xrate_spin = self._spin("Crossover rate", 0.0, 1.0, 0.85, row, step=0.05); row += 1
        self.mrate_spin = self._spin("Mutation rate", 0.0, 1.0, 0.05, row, step=0.01); row += 1

        self.ls_steps_spin = self._spin("LS steps (MA)", 0, 200, 50, row); row += 1
        self.ls_rate_spin = self._spin("LS rate (MA)", 0.0, 1.0, 0.5, row, step=0.05); row += 1

        # BUTTONS
        self.run_btn = ttk.Button(self.controls, text="Run once", command=self._on_run)
        self.stop_btn = ttk.Button(self.controls, text="⏹ Stop Run", command=self._on_stop, state="disabled")
        self.stop_btn.grid(row=row, column=0, columnspan=2, pady=(0, 8), sticky="ew"); row += 1
        self.run_btn.grid(row=row, column=0, columnspan=2, pady=(14, 4), sticky="ew"); row += 1

        self.run_all_btn = ttk.Button(self.controls, text="Run all 36", command=self._on_run_all)
        self.run_all_btn.grid(row=row, column=0, columnspan=2, pady=(0, 4), sticky="ew"); row += 1

        self.compare_btn = ttk.Button(self.controls, text="Run Full Comparison Table", command=self._on_run_compare)
        self.compare_btn.grid(row=row, column=0, columnspan=2, pady=(0, 8), sticky="ew"); row += 1

        self.status = tk.Label(self.controls, text="Idle", justify="left", wraplength=210)
        self.status.grid(row=row, column=0, columnspan=2, sticky="w")

        self._on_algo_change()

    def _combo(self, label, values, row):
        tk.Label(self.controls, text=label).grid(row=row, column=0, sticky="w", pady=4)
        cb = ttk.Combobox(self.controls, values=values, state="readonly", width=18)
        cb.set(values[0])
        cb.grid(row=row, column=1, sticky="ew")
        return cb

    def _spin(self, label, lo, hi, default, row, step=1):
        tk.Label(self.controls, text=label).grid(row=row, column=0, sticky="w", pady=4)
        sp = tk.Spinbox(self.controls, from_=lo, to=hi, increment=step, width=18)
        sp.delete(0, "end")
        sp.insert(0, str(default))
        sp.grid(row=row, column=1, sticky="ew")
        return sp

    def _toggle_custom_data(self, event=None):
        state = "normal" if self.data_box.get() == "custom" else "disabled"
        for w in (self.in_courses_spin, self.in_lecturers_spin, self.in_rooms_spin, self.in_groups_spin):
            w.config(state=state)

    def _on_algo_change(self, event=None):
        state = "normal" if self.algo_box.get() == "MA" else "disabled"
        for w in (self.ls_steps_spin, self.ls_rate_spin):#, self.ls_neigh_spin):
            w.config(state=state)
    def _on_stop(self):
        stop_event.set()
        self.status.config(text="Stopping... (finishing current generation)")
        self.stop_btn.config(state="disabled")
    # ------------------------------------------------------------------
    # Timetable Tab
    # ------------------------------------------------------------------
    def _build_timetable_tab(self):
        tk.Label(self.tab_timetable, text="Timetable", font=("TkDefaultFont", 14, "bold"), fg="#34495e").pack(anchor="w", pady=(0, 10))
        self.canvas_frame = tk.Frame(self.tab_timetable)
        self.canvas_frame.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(self.canvas_frame, bg="#ffffff", highlightthickness=0)

        ysb = ttk.Scrollbar(self.canvas_frame, orient="vertical", command=self.canvas.yview)
        xsb = ttk.Scrollbar(self.canvas_frame, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)

        self.canvas.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        xsb.grid(row=1, column=0, sticky="ew")
        self.canvas_frame.rowconfigure(0, weight=1)
        self.canvas_frame.columnconfigure(0, weight=1)

        self.grid_frame = tk.Frame(self.canvas, bg="#ffffff")
        self.canvas_window = self.canvas.create_window((0, 0), window=self.grid_frame, anchor="nw")
        self.grid_frame.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind("<Shift-MouseWheel>", self._on_shift_mousewheel)

    def _show_timetable(self, result):
        ds = result["_dataset"]
        genes = result["best_solution"]
        n_slots = ds.slots_per_day

        for widget in self.grid_frame.winfo_children():
            widget.destroy()

        header_bg = "#34495e"
        header_fg = "#ffffff"
        row_odd = "#ffffff"
        row_even = "#ecf0f1"

        tk.Label(self.grid_frame, text="Day", bg=header_bg, fg=header_fg, font=("TkDefaultFont", 11, "bold"), relief="solid", bd=1).grid(row=0, column=0, sticky="nsew", ipadx=10, ipady=10)
        for s in range(n_slots):
            tk.Label(self.grid_frame, text=f"Slot {s}", bg=header_bg, fg=header_fg, font=("TkDefaultFont", 11, "bold"), relief="solid", bd=1).grid(row=0, column=s + 1, sticky="nsew", ipadx=10, ipady=10)

        grid_data = {}
        for g in genes:
            grid_data.setdefault((g.day, g.timeslot), []).append(f"{g.course_id}\n{g.lecturer_id}\n{g.room_id}")

        for d in range(ds.days):
            bg_color = row_even if d % 2 == 0 else row_odd
            tk.Label(self.grid_frame, text=f"Day {d}", bg=bg_color, font=("TkDefaultFont", 11, "bold"), relief="solid", bd=1).grid(row=d + 1, column=0, sticky="nsew", ipadx=5, ipady=10)

            for s in range(n_slots):
                lectures = grid_data.get((d, s), [])
                text = "\n──────\n".join(lectures) if lectures else "-"
                lbl = tk.Label(self.grid_frame, text=text, bg=bg_color, font=("Consolas", 9), relief="solid", bd=1, justify="center")
                lbl.grid(row=d + 1, column=s + 1, sticky="nsew", ipadx=5, ipady=5)

        for i in range(n_slots + 1):
            self.grid_frame.columnconfigure(i, weight=1)

        self.grid_frame.update_idletasks()
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    # ------------------------------------------------------------------
    # Results Tab
    # ------------------------------------------------------------------
    def _build_results_tab(self):
        tk.Label(self.tab_results, text="Results table", font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        self.results_table = ttk.Treeview(self.tab_results, columns=RESULT_COLUMNS, show="headings", height=20)
        self.results_table.bind("<Button-1>", self._lock_column_resize, add="+")

        widths = {"Selection": 110, "Crossover": 110, "Mutation": 110, "Generations": 100, "Runtime": 100, "Fitness": 110, "Hard": 60, "Soft": 60}
        for col in RESULT_COLUMNS:
            self.results_table.heading(col, text=col)
            self.results_table.column(col, width=widths[col], stretch=False, anchor="center")

        ysb = ttk.Scrollbar(self.tab_results, orient="vertical", command=self.results_table.yview)
        xsb = ttk.Scrollbar(self.tab_results, orient="horizontal", command=self.results_table.xview)
        self.results_table.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        self.results_table.pack(side="top", fill="both", expand=True)
        ysb.pack(side="right", fill="y")
        xsb.pack(side="bottom", fill="x")

    def _clear_results_table(self):
        self.results_table.delete(*self.results_table.get_children())

    def _append_result_row(self, result):
        vals = (
            result.get("selection", "-"), result.get("crossover", "-"), result.get("mutation", "-"),
            str(result.get("generations", "-")), f"{result.get('runtime', 0):.4f}",
            f"{result.get('best_fitness', 0):.6f}", str(result.get("hard_violations", 0)), str(result.get("soft_violations", 0))
        )
        item = self.results_table.insert("", "end", values=vals)
        self.results_table.see(item)

    # ------------------------------------------------------------------
    # Convergence Tab
    # ------------------------------------------------------------------
    def _build_chart(self):
        tk.Label(self.tab_convergence, text="Convergence", font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        self.fig = Figure(figsize=(5, 4))
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("Generation")
        self.ax.set_ylabel("Fitness")
        self.ax.set_title("Run to see convergence")
        self.ax.grid(True, alpha=0.3)
        self.canvas_chart = FigureCanvasTkAgg(self.fig, master=self.tab_convergence)
        self.canvas_chart.get_tk_widget().pack(fill="both", expand=True)

    def _show_convergence(self, result, label_prefix=""):
        self.ax.clear()
        best = result["best_history"]
        avg = result["average_history"]
        gens = list(range(1, len(best) + 1))
        self.ax.plot(gens, best, label="Best")
        self.ax.plot(gens, avg, label="Average")
        self.ax.set_xlabel("Generation")
        self.ax.set_ylabel("Fitness")
        title = f"{result.get('algorithm', 'GA')} - {result.get('selection', '')} + {result.get('crossover', '')} + {result.get('mutation', '')}"
        if label_prefix:
            title = label_prefix + "\n" + title
        self.ax.set_title(title, fontsize=9)
        self.ax.legend(loc="lower right")
        self.ax.grid(True, alpha=0.3)
        self.fig.tight_layout()
        self.canvas_chart.draw()

    # ------------------------------------------------------------------
    # Run Handlers
    # ------------------------------------------------------------------
    def _validate_and_get_config(self):
        try:
            cfg = {
                "dataset_name": self.data_box.get(),
                "dataset_file": DATASETS.get(self.data_box.get(), ""),
                "in_courses": int(self.in_courses_spin.get()),
                "in_lecturers": int(self.in_lecturers_spin.get()),
                "in_rooms": int(self.in_rooms_spin.get()),
                "in_groups": int(self.in_groups_spin.get()),
                "population_size": int(self.pop_spin.get()),
                "generations": int(self.gen_spin.get()),
                "patience": int(self.patience_spin.get()),
                "crossover_rate": float(self.xrate_spin.get()),
                "mutation_rate": float(self.mrate_spin.get()),
                "ls_steps": int(self.ls_steps_spin.get()),
                "ls_rate": float(self.ls_rate_spin.get()),
              #  "ls_neighbours": int(self.ls_neigh_spin.get()),
                "algorithm": self.algo_box.get(),
                "selection": self.sel_box.get(),
                "crossover": self.xover_box.get(),
                "mutation": self.mut_box.get(),
            }
            if cfg["population_size"] < 2:
                raise ValueError("Population size must be at least 2.")
            return cfg
        except ValueError as e:
            raise ValueError(f"Invalid input: {e}")

    def _on_run(self):
        try:
            config = self._validate_and_get_config()
        except ValueError as e:
            messagebox.showerror("Validation Error", str(e))
            return

        self._set_buttons_disabled(True)
        self.status.config(text="Loading data & preparing population...")
        self.root.update_idletasks()
        self.root.update()
        self._clear_results_table()
        stop_event.clear()
        WorkerThread("single", config).start()
        self.root.after(100, self._poll_result)

    def _on_run_all(self):
        try:
            config = self._validate_and_get_config()
        except ValueError as e:
            messagebox.showerror("Validation Error", str(e))
            return

        self._set_buttons_disabled(True)
        self._clear_results_table()
        self.status.config(text=f"Running all 36 {config['algorithm']} combinations...")

        WorkerThread("all", config).start()
        self.root.after(100, self._poll_result)

    def _on_run_compare(self):
        try:
            config = self._validate_and_get_config()
        except ValueError as e:
            messagebox.showerror("Validation Error", str(e))
            return

        if config["dataset_name"] == "custom":
            messagebox.showwarning("Warning", "Full comparison only works on predefined datasets.")
            return

        self._set_buttons_disabled(True)
        self._clear_results_table()
        self.status.config(text="Running Full Comparison (Random, Greedy, GA, MA)...")

        WorkerThread("compare", config).start()
        self.root.after(100, self._poll_result)

    def _set_buttons_disabled(self, disabled):
        state = "disabled" if disabled else "normal"
        self.run_btn.config(state=state)
        self.run_all_btn.config(state=state)
        self.compare_btn.config(state=state)
        self.stop_btn.config(state="normal" if disabled else "disabled")

    def _poll_result(self):
        try:
            msg = result_queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self._poll_result)
            return

        kind = msg[0]

        if kind == "experiment":
            _, counter, total, res = msg
            self._append_result_row(res)
            self._show_convergence(res, label_prefix=f"Experiment {counter}/{total}")
            self.status.config(text=f"Running {counter}/{total}...")
            self.root.after(100, self._poll_result)

        elif kind == "all_done":
            self._set_buttons_disabled(False)
            if stop_event.is_set():
                self.status.config(text="Stopped by user.")
                stop_event.clear()
            else:
                self.status.config(text="Done all 36.")
            self.notebook.select(self.tab_results)
        elif kind == "comparison_done":
            _, comp_results = msg
            self._clear_results_table()
            for row in comp_results:
                item = self.results_table.insert("", "end", values=row)
            self.notebook.select(self.tab_results)
            self._set_buttons_disabled(False)
            self.status.config(text="Comparison Done!")

        elif kind == "single":
            _, res = msg
            self._append_result_row(res)
            self.root.after(10, lambda: self._show_timetable(res))
            self._show_convergence(res)
            self.notebook.select(self.tab_timetable)
            self._set_buttons_disabled(False)
            if stop_event.is_set():
                self.status.config(text="⏹ Stopped by user.")
                stop_event.clear()
            else:
                self.status.config(
                    text=f"Done.\nHard: {res['hard_violations']} | Soft: {res['soft_violations']}"
                )

        elif kind == "error":
            self._set_buttons_disabled(False)
            self.status.config(text="Error!")
            messagebox.showerror("Algorithm Error", msg[1])

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _on_shift_mousewheel(self, event):
        self.canvas.xview_scroll(int(-1 * (event.delta / 120)), "units")

if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()