
import sys
import tkinter as tk
from tkinter import messagebox

try:
    import customtkinter as ctk
except ImportError:
    sys.exit("Missing: customtkinter\n  → pip install customtkinter")

try:
    import numpy as np
except ImportError:
    sys.exit("Missing: numpy\n  → pip install numpy")

try:
    import skfuzzy as fuzz
    from skfuzzy import control as ctrl
except ImportError:
    sys.exit("Missing: scikit-fuzzy\n  → pip install scikit-fuzzy")

try:
    import matplotlib
    matplotlib.use("TkAgg")                        # must be set before pyplot
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    MATPLOTLIB_OK = True
except ImportError:
    MATPLOTLIB_OK = False                    


# ═════════════════════════════════════════════════════════════════════════════
# 1.  FUZZY SYSTEM BUILDER
# ═════════════════════════════════════════════════════════════════════════════

def build_fuzzy_system():
    supply_range  = np.linspace(0, 150, 301)   # 0.5-ton resolution
    demand_range  = np.linspace(0, 100, 201)   # 0.5-unit resolution
    price_range   = np.linspace(-15, 15, 301)  # 0.1 % resolution

    # ── Antecedents & Consequent 
    food_supply   = ctrl.Antecedent(supply_range,  'food_supply')
    market_demand = ctrl.Antecedent(demand_range,  'market_demand')
    price_fluct   = ctrl.Consequent(price_range,   'price_fluct',
                                     defuzzify_method='centroid')

    # ── Membership Functions — Food Supply
    #   Low:      trapezoidal [0, 0, 30, 60]
    #   Moderate: triangular  [40, 75, 110]
    #   Abundant: trapezoidal [90, 120, 150, 150]
    food_supply['Low']      = fuzz.trapmf(supply_range, [0,   0,  30,  60])
    food_supply['Moderate'] = fuzz.trimf (supply_range, [40,  75, 110])
    food_supply['Abundant'] = fuzz.trapmf(supply_range, [90, 120, 150, 150])

    # ── Membership Functions — Market Demand 
    #   Declining: trapezoidal [0, 0, 20, 45]
    #   Steady:    triangular  [30, 50, 70]
    #   Rising:    trapezoidal [55, 80, 100, 100]
    market_demand['Declining'] = fuzz.trapmf(demand_range, [0,  0,  20, 45])
    market_demand['Steady']    = fuzz.trimf (demand_range, [30, 50, 70])
    market_demand['Rising']    = fuzz.trapmf(demand_range, [55, 80, 100, 100])

    # ── Membership Functions — Price Fluctuation 
    #   Deflation: trapezoidal [-15, -15, -8, -2]
    #   Normal:    triangular  [-5, 0, 5]
    #   Inflation: trapezoidal [2, 8, 15, 15]
    price_fluct['Deflation'] = fuzz.trapmf(price_range, [-15, -15, -8, -2])
    price_fluct['Normal']    = fuzz.trimf (price_range, [ -5,   0,  5])
    price_fluct['Inflation'] = fuzz.trapmf(price_range, [  2,   8, 15, 15])

    # ── Rule Base 
    #   3 required + 6 additional = 9 total rules
    rules = [
        # ── Required rules 
        # R1: Low supply + Rising demand → Inflation (classic shortage)
        ctrl.Rule(food_supply['Low']      & market_demand['Rising'],
                  price_fluct['Inflation']),

        # R2: Abundant supply + Declining demand → Deflation (surplus)
        ctrl.Rule(food_supply['Abundant'] & market_demand['Declining'],
                  price_fluct['Deflation']),

        # R3: Moderate supply + Steady demand → Normal (equilibrium)
        ctrl.Rule(food_supply['Moderate'] & market_demand['Steady'],
                  price_fluct['Normal']),

        # ── Additional rules ─────────────────────────────────────────────────
        # R4: Low supply + Steady demand → mild Inflation (supply stress)
        ctrl.Rule(food_supply['Low']      & market_demand['Steady'],
                  price_fluct['Inflation']),

        # R5: Low supply + Declining demand → Normal (offsetting forces)
        ctrl.Rule(food_supply['Low']      & market_demand['Declining'],
                  price_fluct['Normal']),

        # R6: Moderate supply + Rising demand → mild Inflation (demand pull)
        ctrl.Rule(food_supply['Moderate'] & market_demand['Rising'],
                  price_fluct['Inflation']),

        # R7: Moderate supply + Declining demand → mild Deflation (weak demand)
        ctrl.Rule(food_supply['Moderate'] & market_demand['Declining'],
                  price_fluct['Deflation']),

        # R8: Abundant supply + Steady demand → Normal (healthy surplus)
        ctrl.Rule(food_supply['Abundant'] & market_demand['Steady'],
                  price_fluct['Normal']),

        # R9: Abundant supply + Rising demand → Normal (supply absorbs demand)
        ctrl.Rule(food_supply['Abundant'] & market_demand['Rising'],
                  price_fluct['Normal']),
    ]

    # ── Compile system 
    system     = ctrl.ControlSystem(rules)
    simulation = ctrl.ControlSystemSimulation(system)

    return simulation, food_supply, market_demand, price_fluct



# 2.  GUI APPLICATION


class FuzzyPriceApp(ctk.CTk):


    # ── Palette
    C_BG        = "#0f1117"   
    C_PANEL     = "#1a1d27"   
    C_BORDER    = "#2e3347"   
    C_ACCENT    = "#4f8ef7"   
    C_SUCCESS   = "#34d399"   
    C_WARNING   = "#fbbf24"   
    C_DANGER    = "#f87171"   
    C_TEXT      = "#e2e8f0"   
    C_MUTED     = "#64748b"   

    def __init__(self, simulation, food_supply_var, market_demand_var, price_fluct_var):
        super().__init__()

        self.sim          = simulation
        self.fs_var       = food_supply_var
        self.md_var       = market_demand_var
        self.pf_var       = price_fluct_var

        # ── Window
        self.title("Regional Food Price Stabilization System — Mamdani FIS")
        self.geometry("1100x700")
        self.minsize(900, 600)
        self.configure(fg_color=self.C_BG)
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self._build_ui()

    # 
    def _build_ui(self):
        """Assemble all UI sections."""
        self._build_header()

        # Two-column body
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        body.columnconfigure(0, weight=2)
        body.columnconfigure(1, weight=3)
        body.rowconfigure(0, weight=1)

        left  = ctk.CTkFrame(body, fg_color=self.C_PANEL,
                              corner_radius=12, border_width=1,
                              border_color=self.C_BORDER)
        right = ctk.CTkFrame(body, fg_color=self.C_PANEL,
                              corner_radius=12, border_width=1,
                              border_color=self.C_BORDER)
        left .grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        right.grid(row=0, column=1, sticky="nsew")

        self._build_inputs(left)
        self._build_results(right)

    # ── Header 
    def _build_header(self):
        hdr = ctk.CTkFrame(self, fg_color=self.C_PANEL,
                           corner_radius=0, border_width=1,
                           border_color=self.C_BORDER, height=80)
        hdr.pack(fill="x", padx=0, pady=(0, 20))
        hdr.pack_propagate(False)

        icon_lbl = ctk.CTkLabel(hdr, text="🌾", font=("Segoe UI Emoji", 32))
        icon_lbl.pack(side="left", padx=(24, 8), pady=10)

        title_frame = ctk.CTkFrame(hdr, fg_color="transparent")
        title_frame.pack(side="left", pady=10)
        ctk.CTkLabel(title_frame, text="Regional Food Price Stabilization System",
                     font=ctk.CTkFont("Segoe UI", 20, weight="bold"),
                     text_color=self.C_TEXT).pack(anchor="w")
        ctk.CTkLabel(title_frame, text="Mamdani Fuzzy Inference System  ·  Centroid Defuzzification",
                     font=ctk.CTkFont("Segoe UI", 12),
                     text_color=self.C_MUTED).pack(anchor="w")

        badge = ctk.CTkLabel(hdr, text="  FIS v1.0  ",
                             font=ctk.CTkFont("Segoe UI", 11, weight="bold"),
                             fg_color=self.C_ACCENT, corner_radius=6,
                             text_color="white")
        badge.pack(side="right", padx=24)

    # ── Left panel — Inputs 
    def _build_inputs(self, parent):
        parent.columnconfigure(0, weight=1)

        ctk.CTkLabel(parent, text="INPUT PARAMETERS",
                     font=ctk.CTkFont("Segoe UI", 11, weight="bold"),
                     text_color=self.C_MUTED).pack(anchor="w", padx=20, pady=(20, 4))

        self._section_divider(parent)

        # ── Food Supply slider 
        self._slider_group(
            parent,
            label    = "🌽  Food Supply",
            unit     = "Tons",
            var_name = "supply_val",
            from_    = 0,
            to       = 150,
            default  = 75,
            zones    = [("Low", 0, 40, self.C_DANGER),
                        ("Moderate", 40, 110, self.C_WARNING),
                        ("Abundant", 110, 150, self.C_SUCCESS)],
        )

        # ── Market Demand slider
        self._slider_group(
            parent,
            label    = "📊  Market Demand",
            unit     = "Index",
            var_name = "demand_val",
            from_    = 0,
            to       = 100,
            default  = 50,
            zones    = [("Declining", 0, 33, self.C_SUCCESS),
                        ("Steady",    33, 66, self.C_WARNING),
                        ("Rising",    66, 100, self.C_DANGER)],
        )

        self._section_divider(parent)

        # ── Calculate button 
        btn = ctk.CTkButton(
            parent,
            text           = "⚡  Calculate Prediction",
            command        = self._run_inference,
            font           = ctk.CTkFont("Segoe UI", 14, weight="bold"),
            fg_color       = self.C_ACCENT,
            hover_color    = "#3a73d9",
            height         = 48,
            corner_radius  = 10,
        )
        btn.pack(fill="x", padx=20, pady=(4, 12))

        # ── Rule summary 
        self._section_divider(parent)
        ctk.CTkLabel(parent, text="ACTIVE RULE BASE  (9 rules)",
                     font=ctk.CTkFont("Segoe UI", 11, weight="bold"),
                     text_color=self.C_MUTED).pack(anchor="w", padx=20, pady=(12, 6))

        rules_text = (
            "R1  Low ∧ Rising  →  Inflation\n"
            "R2  Abundant ∧ Declining  →  Deflation\n"
            "R3  Moderate ∧ Steady  →  Normal\n"
            "R4  Low ∧ Steady  →  Inflation\n"
            "R5  Low ∧ Declining  →  Normal\n"
            "R6  Moderate ∧ Rising  →  Inflation\n"
            "R7  Moderate ∧ Declining  →  Deflation\n"
            "R8  Abundant ∧ Steady  →  Normal\n"
            "R9  Abundant ∧ Rising  →  Normal"
        )
        rule_box = ctk.CTkTextbox(parent, height=180, font=ctk.CTkFont("Courier", 11),
                                   fg_color="#12151f", text_color=self.C_MUTED,
                                   border_width=1, border_color=self.C_BORDER)
        rule_box.pack(fill="x", padx=20, pady=(0, 20))
        rule_box.insert("0.0", rules_text)
        rule_box.configure(state="disabled")

    # ── Right panel — Results 
    def _build_results(self, parent):
        ctk.CTkLabel(parent, text="INFERENCE RESULT",
                     font=ctk.CTkFont("Segoe UI", 11, weight="bold"),
                     text_color=self.C_MUTED).pack(anchor="w", padx=20, pady=(20, 4))
        self._section_divider(parent)

        # ── Big crisp-value display 
        result_card = ctk.CTkFrame(parent, fg_color="#12151f",
                                    corner_radius=10, border_width=1,
                                    border_color=self.C_BORDER)
        result_card.pack(fill="x", padx=20, pady=(8, 0))

        self.result_value_lbl = ctk.CTkLabel(
            result_card, text="— awaiting input —",
            font=ctk.CTkFont("Segoe UI", 36, weight="bold"),
            text_color=self.C_MUTED)
        self.result_value_lbl.pack(pady=(20, 4))

        self.result_state_lbl = ctk.CTkLabel(
            result_card, text="",
            font=ctk.CTkFont("Segoe UI", 18),
            text_color=self.C_MUTED)
        self.result_state_lbl.pack(pady=(0, 8))

        self.result_interp_lbl = ctk.CTkLabel(
            result_card, text="Adjust the sliders and press 'Calculate Prediction'.",
            font=ctk.CTkFont("Segoe UI", 12),
            text_color=self.C_MUTED, wraplength=420, justify="center")
        self.result_interp_lbl.pack(pady=(0, 20))

        # ── Progress-bar style indicator
        self._section_divider(parent)
        ctk.CTkLabel(parent, text="PRICE PRESSURE GAUGE",
                     font=ctk.CTkFont("Segoe UI", 11, weight="bold"),
                     text_color=self.C_MUTED).pack(anchor="w", padx=20, pady=(12, 4))

        gauge_frame = ctk.CTkFrame(parent, fg_color="transparent")
        gauge_frame.pack(fill="x", padx=20, pady=(0, 8))
        ctk.CTkLabel(gauge_frame, text="-15%", font=ctk.CTkFont("Segoe UI", 10),
                     text_color=self.C_SUCCESS).pack(side="left")
        ctk.CTkLabel(gauge_frame, text="0%", font=ctk.CTkFont("Segoe UI", 10),
                     text_color=self.C_WARNING).pack(side="left", expand=True)
        ctk.CTkLabel(gauge_frame, text="+15%", font=ctk.CTkFont("Segoe UI", 10),
                     text_color=self.C_DANGER).pack(side="right")

        self.gauge_bar = ctk.CTkProgressBar(parent, height=14, corner_radius=7,
                                             progress_color=self.C_WARNING)
        self.gauge_bar.pack(fill="x", padx=20, pady=(0, 4))
        self.gauge_bar.set(0.5)   # neutral start (maps -15..+15 → 0..1)

        # ── Matplotlib output membership plot 
        if MATPLOTLIB_OK:
            self._section_divider(parent)
            ctk.CTkLabel(parent, text="OUTPUT MEMBERSHIP FUNCTION",
                         font=ctk.CTkFont("Segoe UI", 11, weight="bold"),
                         text_color=self.C_MUTED).pack(anchor="w", padx=20, pady=(12, 4))

            self.fig = Figure(figsize=(5, 2.4), dpi=90,
                               facecolor="#12151f")
            self.ax  = self.fig.add_subplot(111)
            self._style_ax(self.ax)
            self.ax.set_title("Run inference to display", color=self.C_MUTED,
                               fontsize=9)

            self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
            self.canvas.get_tk_widget().pack(fill="x", padx=20, pady=(0, 20))
            self.canvas.draw()
        else:
            ctk.CTkLabel(parent,
                         text="ℹ  Install matplotlib to see the output MF plot.",
                         text_color=self.C_MUTED,
                         font=ctk.CTkFont("Segoe UI", 11)).pack(pady=8)

    # Helper widgets

    def _slider_group(self, parent, label, unit, var_name,
                      from_, to, default, zones):
        """
        Create a labelled slider with a live numeric readout.
        Stores the DoubleVar as self.<var_name>.
        """
        card = ctk.CTkFrame(parent, fg_color="#12151f",
                             corner_radius=10, border_width=1,
                             border_color=self.C_BORDER)
        card.pack(fill="x", padx=20, pady=8)

        # Header row
        hdr = ctk.CTkFrame(card, fg_color="transparent")
        hdr.pack(fill="x", padx=14, pady=(12, 0))
        ctk.CTkLabel(hdr, text=label,
                     font=ctk.CTkFont("Segoe UI", 13, weight="bold"),
                     text_color=self.C_TEXT).pack(side="left")

        # Numeric readout
        tkvar = tk.DoubleVar(value=default)
        setattr(self, var_name, tkvar)

        val_lbl = ctk.CTkLabel(hdr, text=f"{default:.0f} {unit}",
                                font=ctk.CTkFont("Segoe UI", 13, weight="bold"),
                                text_color=self.C_ACCENT)
        val_lbl.pack(side="right")

        # Slider
        slider = ctk.CTkSlider(card, variable=tkvar, from_=from_, to=to,
                                number_of_steps=int((to - from_) * 2),
                                button_color=self.C_ACCENT,
                                button_hover_color="#3a73d9",
                                progress_color=self.C_ACCENT)
        slider.pack(fill="x", padx=14, pady=(6, 4))

        def on_change(v, lbl=val_lbl, u=unit):
            lbl.configure(text=f"{float(v):.0f} {u}")

        slider.configure(command=on_change)

        # Zone legend
        legend = ctk.CTkFrame(card, fg_color="transparent")
        legend.pack(fill="x", padx=14, pady=(0, 10))
        for name, lo, hi, color in zones:
            dot = ctk.CTkLabel(legend, text="●", text_color=color,
                                font=ctk.CTkFont("Segoe UI", 10))
            dot.pack(side="left")
            ctk.CTkLabel(legend, text=f" {name} ({lo}–{hi})  ",
                          font=ctk.CTkFont("Segoe UI", 10),
                          text_color=self.C_MUTED).pack(side="left")

    def _section_divider(self, parent):
        div = ctk.CTkFrame(parent, height=1, fg_color=self.C_BORDER)
        div.pack(fill="x", padx=20, pady=2)

    def _style_ax(self, ax):
        """Apply dark-theme styling to a matplotlib Axes."""
        ax.set_facecolor("#12151f")
        ax.tick_params(colors=self.C_MUTED, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(self.C_BORDER)
        ax.xaxis.label.set_color(self.C_MUTED)
        ax.yaxis.label.set_color(self.C_MUTED)

    # ─────────────────────────────────────────────────────────────────────────
    # Core inference runner
    # ─────────────────────────────────────────────────────────────────────────

    def _run_inference(self):
        """
        1. Read slider values.
        2. Run the Mamdani FIS simulation.
        3. Update result labels, gauge, and plot.
        """
        supply = self.supply_val.get()
        demand = self.demand_val.get()

        # ── Compute ───────────────────────────────────────────────────────────
        try:
            self.sim.input['food_supply']   = supply
            self.sim.input['market_demand'] = demand
            self.sim.compute()
            crisp = self.sim.output['price_fluct']
        except Exception as exc:
            messagebox.showerror("Inference Error", str(exc))
            return

        # ── Classify result ───────────────────────────────────────────────────
        sign    = "+" if crisp >= 0 else ""
        label   = f"{sign}{crisp:.2f}%"
        if crisp < -3:
            state      = "📉  DEFLATION"
            color      = self.C_SUCCESS
            interp     = (f"With {supply:.0f} tons of supply and a demand index of "
                          f"{demand:.0f}, the market is experiencing downward price "
                          f"pressure.  A price decrease of {abs(crisp):.2f}% is "
                          "predicted.  This may benefit consumers but could reduce "
                          "producer margins.")
        elif crisp > 3:
            state      = "📈  INFLATION"
            color      = self.C_DANGER
            interp     = (f"With {supply:.0f} tons of supply and a demand index of "
                          f"{demand:.0f}, the market is experiencing upward price "
                          f"pressure.  A price increase of {crisp:.2f}% is predicted. "
                          "Consider activating buffer-stock mechanisms or import levies.")
        else:
            state      = "⚖️  NORMAL / STABLE"
            color      = self.C_WARNING
            interp     = (f"With {supply:.0f} tons of supply and a demand index of "
                          f"{demand:.0f}, the market is near equilibrium.  A marginal "
                          f"fluctuation of {sign}{crisp:.2f}% is predicted — no "
                          "intervention required.")

        # ── Update labels ─────────────────────────────────────────────────────
        self.result_value_lbl.configure(text=label, text_color=color)
        self.result_state_lbl.configure(text=state, text_color=color)
        self.result_interp_lbl.configure(text=interp, text_color=self.C_TEXT)

        # ── Gauge (map -15..+15 → 0..1) ───────────────────────────────────────
        gauge_pos = (crisp + 15) / 30
        gauge_pos = max(0.0, min(1.0, gauge_pos))
        self.gauge_bar.set(gauge_pos)
        self.gauge_bar.configure(progress_color=color)

        # ── Membership function plot ───────────────────────────────────────────
        if MATPLOTLIB_OK:
            self._update_plot(crisp)

    # ─────────────────────────────────────────────────────────────────────────
    # Matplotlib plot updater
    # ─────────────────────────────────────────────────────────────────────────

    def _update_plot(self, crisp_val):
        """
        Draw the three output membership functions and mark the defuzzified
        crisp value with a vertical dashed line.
        """
        self.ax.clear()
        self._style_ax(self.ax)

        x = self.pf_var.universe

        # Compute raw MF arrays
        mf_deflation = fuzz.trapmf(x, [-15, -15, -8, -2])
        mf_normal    = fuzz.trimf (x, [ -5,   0,  5])
        mf_inflation = fuzz.trapmf(x, [  2,   8, 15, 15])

        # Plot filled curves
        self.ax.fill_between(x, mf_deflation, alpha=0.25, color=self.C_SUCCESS)
        self.ax.fill_between(x, mf_normal,    alpha=0.25, color=self.C_WARNING)
        self.ax.fill_between(x, mf_inflation, alpha=0.25, color=self.C_DANGER)

        self.ax.plot(x, mf_deflation, color=self.C_SUCCESS, lw=1.5,
                      label="Deflation")
        self.ax.plot(x, mf_normal,    color=self.C_WARNING,  lw=1.5,
                      label="Normal")
        self.ax.plot(x, mf_inflation, color=self.C_DANGER,   lw=1.5,
                      label="Inflation")

        # Crisp-value marker
        self.ax.axvline(crisp_val, color="white", lw=1.5, ls="--",
                         label=f"Crisp = {crisp_val:+.2f}%")

        self.ax.set_xlim(-15, 15)
        self.ax.set_ylim(0, 1.1)
        self.ax.set_xlabel("Price Fluctuation (%)", color=self.C_MUTED, fontsize=8)
        self.ax.set_ylabel("μ", color=self.C_MUTED, fontsize=8)
        self.ax.legend(fontsize=7, facecolor="#1a1d27",
                        edgecolor=self.C_BORDER, labelcolor=self.C_TEXT,
                        loc="upper right")
        self.ax.set_title("Output Membership Functions", color=self.C_MUTED,
                           fontsize=9)

        self.fig.tight_layout(pad=0.6)
        self.canvas.draw()


# ═════════════════════════════════════════════════════════════════════════════
# 3.  ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("Building Mamdani Fuzzy Inference System …")
    simulation, food_supply_var, market_demand_var, price_fluct_var = \
        build_fuzzy_system()
    print("FIS ready.  Launching GUI …")

    app = FuzzyPriceApp(simulation, food_supply_var,
                         market_demand_var, price_fluct_var)
    app.mainloop()


if __name__ == "__main__":
    main()