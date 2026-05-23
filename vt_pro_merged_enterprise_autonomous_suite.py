"""
VT-Pro Merged Enterprise + Autonomous Twin Suite
Combines the practical commercial VT-Pro workflow with an optional research-grade
AI/OR simulation engine inspired by the Autonomous Twin Core v9 architecture.

Run:
    pip install -r requirements_vt_pro_merged.txt
    streamlit run vt_pro_merged_enterprise_autonomous_suite.py

Important: This is a preliminary engineering and research aid. It is not a substitute
for manufacturer-certified traffic analysis, authority approval, or life-safety design.
"""
from __future__ import annotations

import io
import math
import random
import heapq
import bisect
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import streamlit as st

try:
    from scipy.optimize import linear_sum_assignment
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="VT-Pro Merged Enterprise + Autonomous Twin",
    page_icon="🛗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stMetric {
        background-color: #ffffff;
        padding: 14px;
        border-radius: 10px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    h1, h2, h3 { color: #0f172a; }
    .small-note {font-size: 0.85rem; color: #64748b;}
</style>
""",
    unsafe_allow_html=True,
)

# =========================================================
# AUTH / DEMO LICENSE
# =========================================================
def validate_corporate_license(email: str) -> Dict[str, Any]:
    if not email or "@" not in email:
        return {"valid": False, "reason": "Please enter a valid corporate email."}
    clean = email.strip().lower()
    digest = sum(ord(c) for c in clean)
    domain = clean.split("@", 1)[1]
    company = domain.split(".")[0].upper()
    return {
        "valid": True,
        "email": clean,
        "company": f"{company} VT Engineering / Research Workspace",
        "seats": f"{1 + digest % 7}/25",
        "trn": f"TRN-DEMO-{1000 + digest % 8999}",
    }

# =========================================================
# COMMON MODELS
# =========================================================
@dataclass
class TowerInput:
    name: str
    use_type: str
    served_floors: int
    basements_parking: int
    population: int
    floor_height_m: float
    cars: int
    capacity_persons: int
    speed_mps: float
    acceleration_mps2: float
    jerk_mps3: float
    door_time_s: float
    transfer_time_s: float
    main_terminal_floor: int = 1
    sky_lobby_floor: int = 0
    bank_type: str = "Local Group"
    required_cars: int = 0
    required_capacity_persons: int = 0
    required_speed_mps: float = 0.0
    fire_lift_car_width_mm: int = 1600
    fire_lift_car_depth_mm: int = 2400
    fire_lift_door_clear_mm: int = 1100
    pit_depth_m: float = 3.5

@dataclass
class SimPassenger:
    pid: int
    arrival: float
    origin: int
    destination: int
    direction: int
    assigned_car: Optional[int] = None
    board_time: Optional[float] = None
    exit_time: Optional[float] = None
    wait_time: Optional[float] = None
    journey_time: Optional[float] = None
    probabilistic_eta: float = 0.0
    is_multi_leg: bool = False
    transfer_completed: bool = False
    mid_transfer_floor: Optional[int] = None
    allocation_revisions: int = 0
    impatience_threshold: float = 45.0
    abandoned: bool = False

@dataclass(order=True)
class SimEvent:
    time: float
    event_type: str = field(compare=False)
    passenger: Any = field(default=None, compare=False)
    car_index: int = field(default=-1, compare=False)
    floor: int = field(default=-1, compare=False)

# =========================================================
# DEFAULT INPUTS
# =========================================================
DEFAULT_TOWERS = pd.DataFrame([
    {
        "name": "Tower A - Office Bank", "use_type": "Office", "served_floors": 30, "basements_parking": 3,
        "population": 1200, "floor_height_m": 4.0, "cars": 6, "capacity_persons": 21,
        "speed_mps": 4.0, "acceleration_mps2": 1.2, "jerk_mps3": 1.5, "door_time_s": 3.5,
        "transfer_time_s": 0.9, "main_terminal_floor": 1, "sky_lobby_floor": 0, "bank_type": "Local Group",
        "required_cars": 6, "required_capacity_persons": 21, "required_speed_mps": 4.0,
        "fire_lift_car_width_mm": 1600, "fire_lift_car_depth_mm": 2400, "fire_lift_door_clear_mm": 1100,
        "pit_depth_m": 3.5,
    },
    {
        "name": "Tower B - High Rise Bank", "use_type": "Office", "served_floors": 60, "basements_parking": 4,
        "population": 2400, "floor_height_m": 4.2, "cars": 8, "capacity_persons": 24,
        "speed_mps": 7.0, "acceleration_mps2": 1.4, "jerk_mps3": 2.0, "door_time_s": 3.2,
        "transfer_time_s": 0.8, "main_terminal_floor": 1, "sky_lobby_floor": 30, "bank_type": "Zoned High-Rise",
        "required_cars": 8, "required_capacity_persons": 21, "required_speed_mps": 5.0,
        "fire_lift_car_width_mm": 1600, "fire_lift_car_depth_mm": 2400, "fire_lift_door_clear_mm": 1100,
        "pit_depth_m": 4.0,
    },
])

TRAFFIC_PROFILES: Dict[str, Dict[str, Any]] = {
    "Office - Morning Up Peak": {"scenario": "uppeak", "arrival_rate_per_sec": 0.25, "incoming": 0.90, "outgoing": 0.05, "interfloor": 0.05, "target_hc_min": 12.0, "target_awt_max": 25.0},
    "Office - Lunch Two Way": {"scenario": "lunch", "arrival_rate_per_sec": 0.32, "incoming": 0.45, "outgoing": 0.45, "interfloor": 0.10, "target_hc_min": 11.0, "target_awt_max": 30.0},
    "Residential - Mixed": {"scenario": "mixed", "arrival_rate_per_sec": 0.16, "incoming": 0.35, "outgoing": 0.40, "interfloor": 0.25, "target_hc_min": 6.0, "target_awt_max": 40.0},
    "Supertall Stress Test": {"scenario": "uppeak", "arrival_rate_per_sec": 0.45, "incoming": 0.92, "outgoing": 0.03, "interfloor": 0.05, "target_hc_min": 13.0, "target_awt_max": 24.0},
}

# =========================================================
# ENGINEERING CALCULATIONS
# =========================================================
def calculate_flight_time(distance_m: float, v_max: float, a: float, j: float = 1.5) -> float:
    if distance_m <= 0:
        return 0.0
    v_max = max(0.1, v_max)
    a = max(0.1, a)
    j = max(0.1, j)
    distance_to_v_max = (v_max ** 2 / a) + (v_max * (a / j))
    if distance_m >= distance_to_v_max:
        return (distance_m / v_max) + (v_max / a) + (a / j)
    return 2 * math.sqrt(distance_m / a) + (a / j)

def formula_traffic_engine(t: TowerInput, dispatch_type: str) -> Dict[str, Any]:
    pax_load = max(2.0, t.capacity_persons * 0.80)
    floors = max(1, t.served_floors - 1)
    active_floors = floors
    express_transit = 0.0
    if t.bank_type == "Express Shuttle Core" and t.sky_lobby_floor > 0:
        active_floors = 2
        express_transit = 2 * calculate_flight_time(t.sky_lobby_floor * t.floor_height_m, t.speed_mps, t.acceleration_mps2, t.jerk_mps3)
    elif t.bank_type == "Zoned High-Rise" and t.sky_lobby_floor > 0:
        active_floors = max(1, t.served_floors - t.sky_lobby_floor)
        express_transit = calculate_flight_time(t.sky_lobby_floor * t.floor_height_m, t.speed_mps, t.acceleration_mps2, t.jerk_mps3)

    stops = active_floors * (1 - (1 - 1 / active_floors) ** pax_load)
    highest_reversal = active_floors - sum((i / active_floors) ** pax_load for i in range(1, active_floors))
    tf = calculate_flight_time(t.floor_height_m, t.speed_mps, t.acceleration_mps2, t.jerk_mps3)
    rtt_base = (2 * highest_reversal * tf) + (stops * t.door_time_s) + (2 * pax_load * t.transfer_time_s) + express_transit

    if dispatch_type == "Conventional":
        rtt = rtt_base
        awt_factor = 0.50
        label = "Conventional"
    elif dispatch_type == "DCS":
        stops *= 0.65
        rtt = rtt_base * 0.68
        awt_factor = 0.30
        label = "Destination Control"
    else:
        stops *= 0.35
        rtt = rtt_base * 0.42
        awt_factor = 0.16
        label = "Autonomous OR / AI"

    interval = rtt / max(1, t.cars)
    hc_5min = (300 * pax_load * t.cars) / max(1.0, rtt)
    hc_pct = (100 * hc_5min) / max(1, t.population)
    return {
        "Tower": t.name,
        "Dispatch": label,
        "RTT (s)": round(rtt, 1),
        "Interval (s)": round(interval, 1),
        "AWT (s)": round(interval * awt_factor, 1),
        "Expected Stops": round(stops, 1),
        "5-min HC (pax)": round(hc_5min, 0),
        "5-min HC (%)": round(hc_pct, 2),
    }

def tender_status(t: TowerInput, row: Dict[str, Any], profile: Dict[str, Any]) -> str:
    checks = []
    if t.required_cars:
        checks.append(t.cars >= t.required_cars)
    if t.required_capacity_persons:
        checks.append(t.capacity_persons >= t.required_capacity_persons)
    if t.required_speed_mps:
        checks.append(t.speed_mps >= t.required_speed_mps)
    checks.append(float(row["AWT (s)"]) <= float(profile["target_awt_max"]))
    checks.append(float(row["5-min HC (%)"]) >= float(profile["target_hc_min"]))
    if all(checks):
        return "ACCEPTABLE"
    if sum(checks) >= max(1, len(checks) - 2):
        return "REVISE"
    return "NOT ACCEPTABLE"

def fire_lift_check(t: TowerInput) -> Dict[str, Any]:
    stretcher_clear = t.fire_lift_car_depth_mm >= 2134 and t.fire_lift_car_width_mm >= 1400
    door_ok = t.fire_lift_door_clear_mm >= 1100
    pit_ok = t.pit_depth_m >= 3.5
    status = "PASS" if stretcher_clear and door_ok and pit_ok else "REVIEW REQUIRED"
    return {
        "Tower": t.name,
        "Car Size (W x D mm)": f"{t.fire_lift_car_width_mm} x {t.fire_lift_car_depth_mm}",
        "Door Clear Opening (mm)": t.fire_lift_door_clear_mm,
        "Pit Depth (m)": t.pit_depth_m,
        "Stretcher Envelope Check": "OK" if stretcher_clear else "REVIEW",
        "Door Check": "OK" if door_ok else "REVIEW",
        "Pit Check": "OK" if pit_ok else "REVIEW",
        "Status": status,
    }

def core_sizing(t: TowerInput) -> Dict[str, Any]:
    car_w = 1300 + t.capacity_persons * 50
    car_d = 1400 + t.capacity_persons * 45
    shaft_w = ((car_w + 1000) * t.cars) + 500
    shaft_d = car_d + 800
    buffer_stroke = (t.speed_mps ** 2) / (2 * 9.81)
    overhead = int(4500 + buffer_stroke * 1000 + 800)
    return {
        "Tower": t.name,
        "Est. Car Width (mm)": int(car_w),
        "Est. Car Depth (mm)": int(car_d),
        "Bank Shaft Width (mm)": int(shaft_w),
        "Clear Shaft Depth (mm)": int(shaft_d),
        "Min Overhead (mm)": overhead,
        "Pit Depth (mm)": int(t.pit_depth_m * 1000),
    }

# =========================================================
# COMMERCIAL PASSENGER SIMULATION
# =========================================================
class SimplePassenger:
    def __init__(self, passenger_id: int, arrival_time: int, origin_floor: int, destination_floor: int):
        self.passenger_id = passenger_id
        self.arrival_time = arrival_time
        self.origin_floor = origin_floor
        self.destination_floor = destination_floor
        self.board_time: Optional[int] = None
        self.exit_time: Optional[int] = None

    @property
    def direction(self) -> str:
        return "UP" if self.destination_floor > self.origin_floor else "DOWN"

    @property
    def wait_time(self) -> Optional[int]:
        return None if self.board_time is None else self.board_time - self.arrival_time

    @property
    def journey_time(self) -> Optional[int]:
        return None if self.exit_time is None else self.exit_time - self.arrival_time

class SimpleElevator:
    def __init__(self, elevator_id: int, capacity: int, speed_mps: float, floor_height: float):
        self.elevator_id = elevator_id
        self.capacity = capacity
        self.speed_mps = speed_mps
        self.floor_height = floor_height
        self.current_floor = 1
        self.direction = "IDLE"
        self.passengers: List[SimplePassenger] = []
        self.target_floors: List[int] = []
        self.next_available_time = 0
        self.total_stops = 0

    def travel_time_one_floor(self) -> int:
        return max(1, int(round(self.floor_height / max(self.speed_mps, 0.1))))

    def add_target(self, floor: int) -> None:
        if floor not in self.target_floors:
            self.target_floors.append(floor)

def run_commercial_passenger_simulation(t: TowerInput, simulation_seconds: int, arrival_lambda: float, scenario: str, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    np.random.seed(seed)
    elevators = [SimpleElevator(i + 1, t.capacity_persons, t.speed_mps, t.floor_height_m) for i in range(t.cars)]
    floor_queues: Dict[int, List[SimplePassenger]] = {f: [] for f in range(1, t.served_floors + 1)}
    all_passengers: List[SimplePassenger] = []
    completed: List[SimplePassenger] = []
    records = []
    pid = 1

    def new_destination(origin: int) -> int:
        if scenario == "UP_PEAK":
            return int(np.random.randint(2, t.served_floors + 1))
        if scenario == "DOWN_PEAK":
            return 1
        dest = int(np.random.randint(1, t.served_floors + 1))
        while dest == origin:
            dest = int(np.random.randint(1, t.served_floors + 1))
        return dest

    def nearest_car(origin: int, direction: str, now: int) -> SimpleElevator:
        best, best_score = elevators[0], float("inf")
        for e in elevators:
            score = abs(e.current_floor - origin)
            if e.direction not in ["IDLE", direction]:
                score += 10
            score += len(e.passengers) / max(1, e.capacity) * 5
            score += max(0, e.next_available_time - now) / 10
            if score < best_score:
                best, best_score = e, score
        return best

    for now in range(simulation_seconds + 1):
        arrivals = int(np.random.poisson(arrival_lambda))
        for _ in range(arrivals):
            if scenario == "UP_PEAK":
                origin = 1
            elif scenario == "DOWN_PEAK":
                origin = int(np.random.randint(2, t.served_floors + 1))
            else:
                origin = int(np.random.randint(1, t.served_floors + 1))
            p = SimplePassenger(pid, now, origin, new_destination(origin))
            pid += 1
            all_passengers.append(p)
            floor_queues[p.origin_floor].append(p)
            e = nearest_car(p.origin_floor, p.direction, now)
            e.add_target(p.origin_floor)
            if e.direction == "IDLE":
                e.direction = p.direction

        for e in elevators:
            if now < e.next_available_time:
                continue
            # unload
            remaining = []
            for p in e.passengers:
                if p.destination_floor == e.current_floor:
                    p.exit_time = now
                    completed.append(p)
                    e.total_stops += 1
                else:
                    remaining.append(p)
            e.passengers = remaining
            # board
            queue = floor_queues[e.current_floor]
            if queue and len(e.passengers) < e.capacity:
                same = [p for p in queue if e.direction == "IDLE" or p.direction == e.direction]
                space = e.capacity - len(e.passengers)
                boarding = same[:space]
                for p in boarding:
                    p.board_time = now
                    e.passengers.append(p)
                    e.add_target(p.destination_floor)
                    if e.direction == "IDLE":
                        e.direction = p.direction
                floor_queues[e.current_floor] = [p for p in queue if p not in boarding]

            if e.current_floor in e.target_floors:
                e.target_floors.remove(e.current_floor)
            for p in e.passengers:
                e.add_target(p.destination_floor)
            if not e.target_floors:
                e.direction = "IDLE"
                continue
            if e.direction == "UP":
                e.target_floors.sort()
            elif e.direction == "DOWN":
                e.target_floors.sort(reverse=True)
            else:
                nxt = min(e.target_floors, key=lambda f: abs(f - e.current_floor))
                e.direction = "UP" if nxt > e.current_floor else "DOWN"
            nxt = e.target_floors[0]
            e.current_floor += 1 if nxt > e.current_floor else -1 if nxt < e.current_floor else 0
            e.next_available_time = now + e.travel_time_one_floor()
            if e.current_floor == nxt:
                e.next_available_time += int(t.door_time_s)

        records.append({
            "Time sec": now,
            "Generated Passengers": len(all_passengers),
            "Completed Passengers": len(completed),
            "Waiting Queue": sum(len(q) for q in floor_queues.values()),
            "Active Elevators": sum(1 for e in elevators if e.direction != "IDLE"),
            "Total Car Load": sum(len(e.passengers) for e in elevators),
            "Max Floor Queue": max(len(q) for q in floor_queues.values()),
        })

    unique_completed = list({p.passenger_id: p for p in completed}.values())
    waits = [p.wait_time for p in unique_completed if p.wait_time is not None]
    journeys = [p.journey_time for p in unique_completed if p.journey_time is not None]
    summary = pd.DataFrame([{
        "Generated Passengers": len(all_passengers),
        "Served Passengers": len(unique_completed),
        "Unserved Passengers": len(all_passengers) - len(unique_completed),
        "Average Wait sec": round(float(np.mean(waits)), 2) if waits else 0,
        "Maximum Wait sec": round(float(np.max(waits)), 2) if waits else 0,
        "Average Journey sec": round(float(np.mean(journeys)), 2) if journeys else 0,
        "Maximum Queue": max(r["Waiting Queue"] for r in records) if records else 0,
        "Total Elevator Stops": sum(e.total_stops for e in elevators),
    }])
    od = pd.DataFrame([{
        "Passenger ID": p.passenger_id,
        "Arrival Time": p.arrival_time,
        "Origin Floor": p.origin_floor,
        "Destination Floor": p.destination_floor,
        "Direction": p.direction,
        "Board Time": p.board_time,
        "Exit Time": p.exit_time,
        "Wait Time": p.wait_time,
        "Journey Time": p.journey_time,
    } for p in all_passengers])
    return pd.DataFrame(records), summary, od

# =========================================================
# AUTONOMOUS V9-STYLE ENGINE
# =========================================================
class NativeDQNLayer:
    def __init__(self, input_dim: int, output_dim: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0, 0.1, (input_dim, output_dim))
        self.biases = np.zeros((1, output_dim))

    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.dot(x, self.weights) + self.biases

    def train_step(self, x: np.ndarray, target: np.ndarray, lr: float = 0.005) -> None:
        out = self.forward(x)
        err = out - target
        self.weights -= lr * np.dot(x.T, err)
        self.biases -= lr * np.sum(err, axis=0, keepdims=True)

class NativeGRULayer:
    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W_z = rng.normal(0, 0.1, (input_dim + hidden_dim, hidden_dim))
        self.W_r = rng.normal(0, 0.1, (input_dim + hidden_dim, hidden_dim))
        self.W_h = rng.normal(0, 0.1, (input_dim + hidden_dim, hidden_dim))

    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def step(self, x: np.ndarray, h_prev: np.ndarray) -> np.ndarray:
        concat = np.hstack((x, h_prev))
        z = self.sigmoid(np.dot(concat, self.W_z))
        r = self.sigmoid(np.dot(concat, self.W_r))
        h_tilde = np.tanh(np.dot(np.hstack((x, r * h_prev)), self.W_h))
        return (1 - z) * h_prev + z * h_tilde

class AutonomousTwinEngine:
    def __init__(self, t: TowerInput, profile: Dict[str, Any], mode: str, horizon: float, seed: int, degraded_cars: Optional[List[int]] = None):
        self.t, self.profile, self.mode, self.horizon = t, profile, mode, horizon
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.cars_count = max(1, t.cars)
        self.fel: List[SimEvent] = []
        self.processed: List[SimPassenger] = []
        self.car_floors = [1.0] * self.cars_count
        self.car_states = ["IDLE"] * self.cars_count
        self.car_directions = [0] * self.cars_count
        self.car_idle_times = [0.0] * self.cars_count
        self.car_manifests: List[List[SimPassenger]] = [[] for _ in range(self.cars_count)]
        self.car_up_stops: List[List[int]] = [[] for _ in range(self.cars_count)]
        self.car_down_stops: List[List[int]] = [[] for _ in range(self.cars_count)]
        self.hall_queues: Dict[int, Dict[int, List[SimPassenger]]] = {f: {1: [], -1: []} for f in range(1, t.served_floors + 1)}
        self.batch_window: List[SimPassenger] = []
        self.locked: Set[int] = set()
        self.degraded_cars = degraded_cars or []
        for idx in self.degraded_cars:
            if 0 <= idx < self.cars_count:
                self.car_states[idx] = "FAULT_ISOLATED"
        self.dqn = NativeDQNLayer(4, self.cars_count, seed)
        self.gru = NativeGRULayer(1, 4, seed)
        self.gru_hidden = np.zeros((1, 4))
        self.replay: List[Tuple[np.ndarray, int, float, np.ndarray]] = []
        self.recent_inflows = [0] * 60
        self.neural_flux = 0.0
        self.reward = 0.0
        self.abandonment_count = 0
        self.iot_wear = [0.0] * self.cars_count
        self.total_energy = 0.0
        self.regen_energy = 0.0
        self.counterweight_balance = 0.48
        self.decel_phase_horizon = t.speed_mps / max(0.5, t.acceleration_mps2)

    def generate_arrivals(self) -> None:
        now, pid = 0.0, 1
        floors = list(range(1, self.t.served_floors + 1))
        rate = float(self.profile["arrival_rate_per_sec"])
        while now < self.horizon:
            now += float(self.np_rng.exponential(1.0 / max(rate, 0.001)))
            if now >= self.horizon:
                break
            x = self.rng.random()
            inc, out = float(self.profile["incoming"]), float(self.profile["outgoing"])
            if x < inc:
                origin = 1
                dest_min = max(2, self.t.sky_lobby_floor or 2)
                destination = self.rng.randint(dest_min, self.t.served_floors)
            elif x < inc + out:
                origin = self.rng.randint(2, self.t.served_floors)
                destination = 1
            else:
                origin = self.rng.choice(floors)
                destination = self.rng.choice(floors)
                while destination == origin:
                    destination = self.rng.choice(floors)
            direction = 1 if destination > origin else -1
            impatience = max(20.0, self.rng.normalvariate(45.0, 10.0))
            p = SimPassenger(pid, now, origin, destination, direction, impatience_threshold=impatience)
            if self.t.sky_lobby_floor > 0 and origin == 1 and destination >= self.t.sky_lobby_floor:
                p.is_multi_leg = True
                p.mid_transfer_floor = self.t.sky_lobby_floor
            heapq.heappush(self.fel, SimEvent(now, "ARRIVAL", passenger=p))
            pid += 1

    def eta(self, car_idx: int, target_floor: int) -> float:
        if self.car_states[car_idx] == "FAULT_ISOLATED":
            return float("inf")
        current = self.car_floors[car_idx]
        dist = abs(target_floor - current) * self.t.floor_height_m
        base = calculate_flight_time(dist, self.t.speed_mps, self.t.acceleration_mps2, self.t.jerk_mps3)
        onboard = len(self.car_manifests[car_idx])
        stops = len(self.car_up_stops[car_idx]) + len(self.car_down_stops[car_idx])
        crowd = 1 + onboard / max(1.0, self.t.capacity_persons * 0.8)
        return base + stops * (self.t.door_time_s + onboard * 0.25 * crowd)

    def update_forecast(self, current_time: float) -> None:
        idx = int(current_time) % 60
        x = np.array([[float(self.recent_inflows[idx])]])
        self.gru_hidden = self.gru.step(x, self.gru_hidden)
        self.neural_flux = float(np.sum(self.gru_hidden) * 4.5 + x[0, 0])

    def train_dqn(self) -> None:
        if len(self.replay) < 4:
            return
        for s, a, r, s_next in self.rng.sample(self.replay, 4):
            q = self.dqn.forward(s)
            q_next = self.dqn.forward(s_next)
            target = q.copy()
            target[0, a] = r + 0.95 * np.max(q_next)
            self.dqn.train_step(s, target)

    def assign(self, current_time: float) -> None:
        self.update_forecast(current_time)
        autonomous = "Autonomous" in self.mode
        candidates = [p for p in self.batch_window if (p.pid not in self.locked if autonomous else p.assigned_car is None) and not p.abandoned]
        available = [c for c in range(self.cars_count) if self.car_states[c] != "FAULT_ISOLATED"]
        if not candidates or not available:
            return

        state = np.array([[float(np.mean(self.car_floors)), float(len(self.batch_window)), self.neural_flux, current_time / 3600.0]])
        q_corr = self.dqn.forward(state)[0] if autonomous else np.zeros(self.cars_count)
        cost = np.zeros((len(candidates), len(available)))
        for i, p in enumerate(candidates):
            for j, c in enumerate(available):
                value = self.eta(c, p.origin)
                if autonomous:
                    value += float(q_corr[c] * 2.5)
                    if any(m.destination == p.destination for m in self.car_manifests[c]):
                        value -= 28.0
                    for sib in available:
                        if sib != c and abs(self.car_floors[sib] - self.car_floors[c]) < 1.8:
                            value += 35.0
                    if len(self.car_manifests[c]) >= self.t.capacity_persons:
                        value += 600.0
                    self.iot_wear[c] += 0.00004 * abs(p.origin - self.car_floors[c])
                    if self.iot_wear[c] > 0.65:
                        value += 50.0
                cost[i, j] = max(0.0, value)

        if autonomous and SCIPY_AVAILABLE:
            rows, cols = linear_sum_assignment(cost)
            pairs = zip(rows, cols)
        else:
            pairs = ((i, int(np.argmin(cost[i]))) for i in range(len(candidates)))

        for r, c_rel in pairs:
            p = candidates[int(r)]
            best = available[int(c_rel)]
            old = p.assigned_car - 1 if p.assigned_car is not None else None
            step_reward = -0.1 * cost[int(r), int(c_rel)]
            if old is not None and old != best:
                p.allocation_revisions += 1
                if p.origin in self.car_up_stops[old]: self.car_up_stops[old].remove(p.origin)
                if p.origin in self.car_down_stops[old]: self.car_down_stops[old].remove(p.origin)
                step_reward -= 15.0
            p.assigned_car = best + 1
            p.probabilistic_eta = current_time + cost[int(r), int(c_rel)]
            self.reward += step_reward
            if autonomous:
                next_state = state.copy()
                next_state[0, 1] = float(len(self.batch_window))
                self.replay.append((state, best, step_reward, next_state))
                if len(self.replay) > 200:
                    self.replay.pop(0)
            if p.direction == 1:
                if p.origin not in self.car_up_stops[best]: bisect.insort(self.car_up_stops[best], p.origin)
            else:
                if p.origin not in self.car_down_stops[best]: bisect.insort(self.car_down_stops[best], p.origin)
            if self.car_states[best] == "IDLE":
                self.car_states[best] = "MOVING"
                self.car_directions[best] = 1 if p.origin > self.car_floors[best] else -1
                ft = calculate_flight_time(abs(p.origin - self.car_floors[best]) * self.t.floor_height_m, self.t.speed_mps, self.t.acceleration_mps2, self.t.jerk_mps3)
                heapq.heappush(self.fel, SimEvent(current_time + ft, "CAR_ARRIVAL", car_index=best, floor=p.origin))
        self.train_dqn()

    def abandon(self, current_time: float) -> None:
        if "Autonomous" not in self.mode:
            return
        for p in list(self.batch_window):
            if p.assigned_car is not None and p.board_time is None and not p.abandoned and current_time - p.arrival > p.impatience_threshold:
                p.abandoned = True
                self.abandonment_count += 1
                self.reward -= 80.0
                c = p.assigned_car - 1
                if p.origin in self.car_up_stops[c]: self.car_up_stops[c].remove(p.origin)
                if p.origin in self.car_down_stops[c]: self.car_down_stops[c].remove(p.origin)
                if p in self.hall_queues[p.origin][p.direction]: self.hall_queues[p.origin][p.direction].remove(p)

    def park(self, current_time: float) -> None:
        if "Autonomous" not in self.mode:
            return
        for c in range(self.cars_count):
            if self.car_states[c] == "IDLE" and not self.car_manifests[c]:
                threshold = 6.0 if self.neural_flux > 25 else 18.0
                if current_time - self.car_idle_times[c] > threshold:
                    target = 1 if self.t.bank_type != "Zoned High-Rise" else max(1, self.t.sky_lobby_floor)
                    if int(self.car_floors[c]) != target:
                        self.car_states[c] = "MOVING"
                        self.car_directions[c] = 1 if target > self.car_floors[c] else -1
                        if target > self.car_floors[c]: bisect.insort(self.car_up_stops[c], target)
                        else: bisect.insort(self.car_down_stops[c], target)
                        ft = calculate_flight_time(abs(target - self.car_floors[c]) * self.t.floor_height_m, self.t.speed_mps, self.t.acceleration_mps2, self.t.jerk_mps3)
                        heapq.heappush(self.fel, SimEvent(current_time + ft, "CAR_ARRIVAL", car_index=c, floor=target))
                        self.car_idle_times[c] = current_time

    def energy(self, car_idx: int, old: float, new: int) -> None:
        dist_floors = abs(new - old)
        if dist_floors <= 0:
            return
        tf = calculate_flight_time(dist_floors * self.t.floor_height_m, self.t.speed_mps, self.t.acceleration_mps2, self.t.jerk_mps3)
        load_ratio = len(self.car_manifests[car_idx]) / max(1, self.t.capacity_persons)
        out = load_ratio - self.counterweight_balance
        direction = 1 if new > old else -1
        regen = (direction == -1 and out > 0) or (direction == 1 and out < 0)
        power_kw = 1.5 * (self.t.capacity_persons * 75) * (self.t.speed_mps / 1000.0)
        kwh = (power_kw * tf / 3600.0) * abs(out)
        if regen: self.regen_energy += kwh * 0.45
        else: self.total_energy += kwh

    def run(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        self.generate_arrivals()
        interval = 2 if "Autonomous" in self.mode else 5
        for tick in range(0, int(self.horizon), interval):
            heapq.heappush(self.fel, SimEvent(float(tick), "BATCH_OPTIMIZE_LOOP"))
        while self.fel:
            ev = heapq.heappop(self.fel)
            now = ev.time
            if ev.event_type == "BATCH_OPTIMIZE_LOOP":
                self.abandon(now)
                self.assign(now)
                self.park(now)
            elif ev.event_type == "ARRIVAL":
                p = ev.passenger
                self.hall_queues[p.origin][p.direction].append(p)
                self.batch_window.append(p)
                self.recent_inflows[int(now) % 60] += 1
                self.assign(now)
            elif ev.event_type == "CAR_ARRIVAL":
                c, floor = ev.car_index, ev.floor
                if self.car_states[c] == "FAULT_ISOLATED":
                    continue
                old = self.car_floors[c]
                self.car_floors[c] = float(floor)
                self.car_states[c] = "DOORS_OPEN"
                if floor in self.car_up_stops[c]: self.car_up_stops[c].remove(floor)
                if floor in self.car_down_stops[c]: self.car_down_stops[c].remove(floor)
                self.energy(c, old, floor)
                manifest = self.car_manifests[c]
                unloaded = [p for p in manifest if p.destination == floor]
                unload_dwell = 0.0
                if unloaded:
                    unload_dwell = self.t.door_time_s / 2 + len(unloaded) * self.t.transfer_time_s
                    for p in unloaded:
                        p.exit_time = now + unload_dwell
                        p.wait_time = (p.board_time or now) - p.arrival
                        p.journey_time = p.exit_time - p.arrival
                        if p.is_multi_leg and not p.transfer_completed and p.destination == self.t.sky_lobby_floor:
                            p.transfer_completed = True
                            p.origin = self.t.sky_lobby_floor
                            p.destination = max(self.t.sky_lobby_floor + 1, self.t.served_floors - 5)
                            p.arrival = now + unload_dwell + 15
                            p.direction = 1 if p.destination > p.origin else -1
                            p.assigned_car = None
                            p.board_time = None
                            p.exit_time = None
                            heapq.heappush(self.fel, SimEvent(p.arrival, "ARRIVAL", passenger=p))
                        else:
                            self.processed.append(p)
                    manifest = [p for p in manifest if p.destination != floor]
                    self.car_manifests[c] = manifest
                cdir = self.car_directions[c] if self.car_directions[c] != 0 else 1
                queue = self.hall_queues[floor][cdir]
                boardable = [p for p in queue if p.arrival <= now and not p.abandoned]
                load_dwell = 0.0
                if boardable:
                    space = self.t.capacity_persons - len(manifest)
                    boarding = boardable[:space]
                    if boarding:
                        hesitation = 1 + len(manifest) * 0.15
                        load_dwell = self.t.door_time_s / 2 + len(boarding) * self.t.transfer_time_s * hesitation
                        for p in boarding:
                            p.board_time = now + unload_dwell + load_dwell
                            manifest.append(p)
                            if p in self.batch_window: self.batch_window.remove(p)
                            self.locked.discard(p.pid)
                            if cdir == 1:
                                if p.destination not in self.car_up_stops[c]: bisect.insort(self.car_up_stops[c], p.destination)
                            else:
                                if p.destination not in self.car_down_stops[c]: bisect.insort(self.car_down_stops[c], p.destination)
                            if p in queue: queue.remove(p)
                        self.car_manifests[c] = manifest
                heapq.heappush(self.fel, SimEvent(now + max(self.t.door_time_s, unload_dwell + load_dwell), "DOOR_CLOSE", car_index=c))
            elif ev.event_type == "DOOR_CLOSE":
                c = ev.car_index
                if self.car_states[c] == "FAULT_ISOLATED":
                    continue
                curr = int(self.car_floors[c])
                direction = self.car_directions[c]
                nxt = None
                if direction >= 0:
                    valid = [s for s in self.car_up_stops[c] if s > curr]
                    if valid:
                        nxt = min(valid)
                        self.car_directions[c] = 1
                    elif self.car_down_stops[c]:
                        nxt = max(self.car_down_stops[c]); self.car_directions[c] = -1
                    elif self.car_up_stops[c]:
                        nxt = self.car_up_stops[c][0]
                else:
                    valid = [s for s in self.car_down_stops[c] if s < curr]
                    if valid:
                        nxt = max(valid); self.car_directions[c] = -1
                    elif self.car_up_stops[c]:
                        nxt = min(self.car_up_stops[c]); self.car_directions[c] = 1
                    elif self.car_down_stops[c]:
                        nxt = self.car_down_stops[c][0]
                if nxt is not None and nxt != curr:
                    self.car_states[c] = "MOVING"
                    ft = calculate_flight_time(abs(nxt - curr) * self.t.floor_height_m, self.t.speed_mps, self.t.acceleration_mps2, self.t.jerk_mps3)
                    if ft <= self.decel_phase_horizon:
                        for p in self.batch_window:
                            if p.assigned_car == c + 1 and p.origin == nxt:
                                self.locked.add(p.pid)
                    heapq.heappush(self.fel, SimEvent(now + ft, "CAR_ARRIVAL", car_index=c, floor=nxt))
                else:
                    self.car_states[c] = "IDLE"
                    self.car_directions[c] = 0
                    self.car_idle_times[c] = now
        pax = pd.DataFrame([p.__dict__ for p in self.processed if p.wait_time is not None])
        if pax.empty:
            return pax, pd.DataFrame([{"Error": "No handled passengers in simulation horizon."}])
        summary = pd.DataFrame([{
            "Total Matrix Demands (Pax)": len(pax) + self.abandonment_count,
            "Global Operations Mean AWT (s)": round(float(pax["wait_time"].mean()), 1),
            "90th Percentile AWT (s)": round(float(pax["wait_time"].quantile(0.9)), 1),
            "State-Space Allocation Revisions": int(pax["allocation_revisions"].sum()),
            "Stochastic Queue Abandonments": int(self.abandonment_count),
            "Active DQN Reward Metric": round(float(self.reward), 1),
            "Neural GRU Flux": round(float(self.neural_flux), 2),
            "IoT Mean Wear Factor": round(float(np.mean(self.iot_wear)), 4),
            "Net Motoring Power Draw (kWh)": round(float(self.total_energy), 3),
            "Regenerative Recovery (kWh)": round(float(self.regen_energy), 3),
        }])
        return pax, summary

# =========================================================
# EXPORTS
# =========================================================
def dataframe_to_excel_bytes(sheets: Dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
    buffer.seek(0)
    return buffer.getvalue()

def build_pdf(meta: Dict[str, Any], results: pd.DataFrame, inputs: pd.DataFrame, fire: pd.DataFrame, core: pd.DataFrame) -> bytes:
    if not REPORTLAB_AVAILABLE:
        raise RuntimeError("reportlab is not installed")
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(A4), rightMargin=25, leftMargin=25, topMargin=25, bottomMargin=25)
    styles = getSampleStyleSheet()
    title = ParagraphStyle("Title2", parent=styles["Title"], fontSize=15, textColor=colors.HexColor("#0f172a"))
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=10, textColor=colors.HexColor("#1e3a8a"))
    cell = ParagraphStyle("Cell", parent=styles["Normal"], fontSize=7, leading=9)
    head = ParagraphStyle("Head", parent=styles["Normal"], fontSize=7, leading=9, textColor=colors.white)
    elements = [
        Paragraph("VT-Pro Merged Enterprise + Autonomous Twin Report", title),
        Paragraph(f"Project: {meta.get('project', '-')} | Company: {meta.get('company', '-')} | TRN: {meta.get('trn', '-')}", cell),
        Spacer(1, 8),
    ]
    def table(df: pd.DataFrame, title_text: str) -> None:
        if df.empty:
            return
        elements.append(Paragraph(title_text, h2))
        cols = list(df.columns)
        data = [[Paragraph(str(c), head) for c in cols]] + [[Paragraph(str(v), cell) for v in row] for row in df.astype(str).values.tolist()]
        tbl = Table(data, colWidths=[780 / max(1, len(cols))] * len(cols))
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 3),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        elements.append(tbl)
        elements.append(Spacer(1, 8))
    table(results, "Performance Matrix")
    table(fire, "Fire Lift Pre-Check")
    table(core, "Core / Shaft Sizing Aid")
    table(inputs, "Input Register")
    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()

# =========================================================
# UI
# =========================================================
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
    st.session_state.user_profile = None

if not st.session_state.authenticated:
    st.title("🛗 VT-Pro Merged Suite Login")
    st.info("Demo: use any valid email address, e.g. engineer@atgc.com")
    email = st.text_input("Corporate User Email", value="engineer@atgc.com")
    if st.button("Authenticate", type="primary"):
        profile = validate_corporate_license(email)
        if profile["valid"]:
            st.session_state.authenticated = True
            st.session_state.user_profile = profile
            st.rerun()
        else:
            st.error(profile["reason"])
    st.stop()

profile = st.session_state.user_profile or {}
with st.sidebar:
    st.markdown(f"### 🏢 {profile.get('company', 'Demo Company')}")
    st.caption(f"License Seats: {profile.get('seats', '-')}")
    if st.button("Log Out"):
        st.session_state.authenticated = False
        st.rerun()
    st.divider()
    project_ref = st.text_input("Project Reference", "Radiant / Supertall VT Study")
    profile_name = st.selectbox("Traffic Profile", list(TRAFFIC_PROFILES.keys()))
    active_profile = TRAFFIC_PROFILES[profile_name]

st.title("🛗 VT-Pro Merged Enterprise + Autonomous Twin Suite")
st.caption("Commercial traffic analysis workflow + optional AI/OR autonomous twin simulation engine")

inputs_df = st.data_editor(DEFAULT_TOWERS, num_rows="dynamic", use_container_width=True, key="tower_editor")
inputs_df = inputs_df.dropna(subset=["name"]).copy()
for col in ["served_floors", "basements_parking", "population", "cars", "capacity_persons", "main_terminal_floor", "sky_lobby_floor", "required_cars", "required_capacity_persons", "fire_lift_car_width_mm", "fire_lift_car_depth_mm", "fire_lift_door_clear_mm"]:
    if col in inputs_df.columns:
        inputs_df[col] = pd.to_numeric(inputs_df[col], errors="coerce").fillna(0).astype(int)
for col in ["floor_height_m", "speed_mps", "acceleration_mps2", "jerk_mps3", "door_time_s", "transfer_time_s", "required_speed_mps", "pit_depth_m"]:
    if col in inputs_df.columns:
        inputs_df[col] = pd.to_numeric(inputs_df[col], errors="coerce").fillna(0.0).astype(float)

towers = [TowerInput(**row) for row in inputs_df.to_dict(orient="records")]
if not towers:
    st.error("Please add at least one tower/bank row.")
    st.stop()

# Build core result matrices
result_rows = []
for t in towers:
    for mode in ["Conventional", "DCS", "Autonomous"]:
        row = formula_traffic_engine(t, mode)
        row["Compliance Status"] = tender_status(t, row, active_profile)
        result_rows.append(row)
results_df = pd.DataFrame(result_rows)
fire_df = pd.DataFrame([fire_lift_check(t) for t in towers])
core_df = pd.DataFrame([core_sizing(t) for t in towers])

# Tabs
tabs = st.tabs([
    "📊 Commercial Dashboard",
    "🧍 Passenger Simulation",
    "🤖 Autonomous Twin v9",
    "🔥 Fire Lift & Core",
    "📄 Reports / Export",
    "📖 Notes",
])

with tabs[0]:
    st.subheader("Performance Matrix: Conventional vs DCS vs Autonomous")
    st.dataframe(results_df, use_container_width=True, hide_index=True)
    c1, c2, c3 = st.columns(3)
    best_awt = results_df.loc[results_df["AWT (s)"].idxmin()]
    best_hc = results_df.loc[results_df["5-min HC (%)"].idxmax()]
    c1.metric("Best AWT", f"{best_awt['AWT (s)']} s", best_awt["Dispatch"])
    c2.metric("Best HC", f"{best_hc['5-min HC (%)']}%", best_hc["Dispatch"])
    c3.metric("Banks Analysed", len(towers))
    st.bar_chart(results_df, x="Dispatch", y=["AWT (s)", "RTT (s)", "Expected Stops"])
    st.bar_chart(results_df, x="Dispatch", y=["5-min HC (%)"])

with tabs[1]:
    st.subheader("Commercial Passenger-by-Passenger Simulation")
    target_name = st.selectbox("Select Tower/Bank", inputs_df["name"].tolist(), key="sim_tower")
    target = next(t for t in towers if t.name == target_name)
    s1, s2, s3 = st.columns(3)
    with s1:
        sim_seconds = st.number_input("Simulation Duration sec", 60, 7200, 900, step=60)
        arrival_lambda = st.slider("Poisson Arrival Rate λ/sec", 0.01, 3.0, 0.35, step=0.01)
    with s2:
        scenario = st.selectbox("Scenario", ["UP_PEAK", "DOWN_PEAK", "TWO_WAY", "LUNCH_PEAK"])
        random_seed = st.number_input("Random Seed", 1, 999999, 42)
    with s3:
        st.info("This mode is practical and fast for commercial preliminary studies.")
    if st.button("Run Commercial Simulation", type="primary"):
        df_sim, df_summary, df_od = run_commercial_passenger_simulation(target, int(sim_seconds), float(arrival_lambda), scenario, int(random_seed))
        st.session_state.comm_sim = (df_sim, df_summary, df_od)
    if "comm_sim" in st.session_state:
        df_sim, df_summary, df_od = st.session_state.comm_sim
        st.dataframe(df_summary, use_container_width=True, hide_index=True)
        st.line_chart(df_sim, x="Time sec", y=["Waiting Queue", "Completed Passengers", "Generated Passengers"])
        with st.expander("Passenger OD Log"):
            st.dataframe(df_od.head(1000), use_container_width=True, hide_index=True)

with tabs[2]:
    st.subheader("Autonomous Twin v9 Research Simulation")
    if not SCIPY_AVAILABLE:
        st.warning("SciPy is not available. The app will fall back to greedy assignment instead of Hungarian optimization.")
    target_name2 = st.selectbox("Select Tower/Bank", inputs_df["name"].tolist(), key="auto_tower")
    target2 = next(t for t in towers if t.name == target_name2)
    a1, a2, a3 = st.columns(3)
    with a1:
        auto_mode = st.selectbox("Engine Mode", ["Conventional Baseline", "Autonomous Twin OR/AI"])
        horizon = st.number_input("Research Horizon sec", 300, 3600, 1200, step=300)
    with a2:
        seeds = st.slider("Monte Carlo Seeds", 1, 10, 3)
        seed_base = st.number_input("Seed Base", 1, 999999, 8000)
    with a3:
        outage = st.text_input("Fault-Isolated Car Indexes, 0-based", "")
        degraded = []
        try:
            degraded = [int(x.strip()) for x in outage.split(",") if x.strip()]
        except ValueError:
            st.warning("Invalid fault indexes. Use comma-separated numbers, e.g. 1,3")
    if st.button("Run Autonomous Twin Simulation", type="primary"):
        summaries = []
        sample_pax = pd.DataFrame()
        progress = st.progress(0.0)
        for i in range(int(seeds)):
            engine = AutonomousTwinEngine(target2, active_profile, auto_mode, float(horizon), int(seed_base) + i * 131, degraded)
            pax, summary = engine.run()
            if not summary.empty and "Error" not in summary.columns:
                summaries.append(summary.iloc[0].to_dict())
                if sample_pax.empty:
                    sample_pax = pax
            progress.progress((i + 1) / int(seeds))
        if summaries:
            st.session_state.auto_sim = (pd.DataFrame(summaries), sample_pax)
        else:
            st.error("No completed passengers in the selected horizon. Increase horizon or reduce stress level.")
    if "auto_sim" in st.session_state:
        br, pax = st.session_state.auto_sim
        st.dataframe(br, use_container_width=True, hide_index=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Mean AWT", f"{br['Global Operations Mean AWT (s)'].mean():.1f} s")
        if "Stochastic Queue Abandonments" in br.columns:
            m2.metric("Abandonments", int(br["Stochastic Queue Abandonments"].sum()))
        if "Active DQN Reward Metric" in br.columns:
            m3.metric("AI Reward", f"{br['Active DQN Reward Metric'].mean():.1f}")
        if "Regenerative Recovery (kWh)" in br.columns:
            m4.metric("Regen", f"{br['Regenerative Recovery (kWh)'].mean():.3f} kWh")
        if not pax.empty:
            st.bar_chart(pax.groupby("destination")["pid"].count().reset_index(name="Passengers"), x="destination", y="Passengers")
            with st.expander("Autonomous Passenger Log"):
                cols = [c for c in ["pid", "arrival", "origin", "destination", "assigned_car", "allocation_revisions", "abandoned", "board_time", "exit_time", "wait_time", "journey_time", "probabilistic_eta", "is_multi_leg"] if c in pax.columns]
                st.dataframe(pax[cols].head(1000), use_container_width=True, hide_index=True)

with tabs[3]:
    st.subheader("Fire Lift Pre-Check")
    st.dataframe(fire_df, use_container_width=True, hide_index=True)
    st.subheader("Core / Shaft Sizing Aid")
    st.dataframe(core_df, use_container_width=True, hide_index=True)

with tabs[4]:
    st.subheader("Export Package")
    meta = {"project": project_ref, **profile}
    excel_bytes = dataframe_to_excel_bytes({
        "Performance": results_df,
        "Inputs": inputs_df,
        "Fire Lift": fire_df,
        "Core Sizing": core_df,
    })
    st.download_button("📥 Download Excel Workbook", excel_bytes, "vt_pro_merged_results.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
    st.download_button("📥 Download Performance CSV", results_df.to_csv(index=False).encode("utf-8-sig"), "vt_pro_merged_performance.csv", "text/csv", use_container_width=True)
    if REPORTLAB_AVAILABLE:
        pdf_bytes = build_pdf(meta, results_df, inputs_df, fire_df, core_df)
        st.download_button("📥 Download PDF Report", pdf_bytes, "vt_pro_merged_report.pdf", "application/pdf", use_container_width=True)
    else:
        st.warning("ReportLab is not installed. PDF export disabled.")

with tabs[5]:
    st.markdown(
        """
### What was merged

**From the commercial VT-Pro suite**
- Practical Streamlit dashboard
- Formula-based traffic comparison
- Passenger-by-passenger simulation
- PDF / CSV / Excel exports
- Fire lift pre-check and core sizing workflow

**From the Autonomous Twin v9 research architecture**
- Hungarian assignment when SciPy is available
- DQN-style reward/correction layer
- GRU-style demand forecast memory
- Stochastic passenger impatience and abandonment
- Fault-isolated cars
- IoT-like wear penalty
- Regenerative energy tracking
- Multi-bank / sky-lobby transfer logic

### Use guidance
Use the commercial tabs for project/tender discussion. Use the Autonomous Twin tab for R&D comparison and stress testing. Final traffic analysis must still be verified by the elevator specialist/manufacturer and approved by the consultant/authority.
"""
    )
