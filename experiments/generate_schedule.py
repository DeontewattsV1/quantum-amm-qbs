# Requires compatible qblox-scheduler installation; not executed.
from qblox_scheduler import Schedule
from qblox_scheduler.operations.gate_library import Reset, X, Measure
schedule = Schedule("baseline", repetitions=1)
schedule.add(Reset("q0"))
schedule.add(X("q0"))
schedule.add(Measure("q0"))
schedule.to_json_file("baseline_schedule.json")
