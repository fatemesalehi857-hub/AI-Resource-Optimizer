
import streamlit as st
import pandas as pd
import pulp
import matplotlib.pyplot as plt
import time

st.set_page_config(
    page_title="AI Resource Optimizer",
    page_icon="🤖",
    layout="wide"
)

st.title("AI Resource Allocation Optimizer")
st.write(
    "An interactive dashboard for optimizing AI tasks "
    "under limited GPU, RAM and Energy resources."
)

# --------------------------------------------------
# 1. TASK DATA
# --------------------------------------------------

jobs = {
    "A": {
        "name": "Data Preprocessing",
        "value": 10,
        "gpu": 1,
        "ram": 1,
        "energy": 1
    },
    "B": {
        "name": "Model Fine-tuning",
        "value": 60,
        "gpu": 4,
        "ram": 4,
        "energy": 4
    },
    "C": {
        "name": "Feature Engineering",
        "value": 60,
        "gpu": 4,
        "ram": 4,
        "energy": 4
    },
    "D": {
        "name": "AI Deployment",
        "value": 10,
        "gpu": 1,
        "ram": 1,
        "energy": 1
    },
    "E": {
        "name": "ResNet Training",
        "value": 50,
        "gpu": 3,
        "ram": 3,
        "energy": 3
    },
    "F": {
        "name": "ViT Training",
        "value": 48,
        "gpu": 3,
        "ram": 3,
        "energy": 3
    }
}

# B requires A, D requires B
dependencies = [
    ("B", "A"),
    ("D", "B")
]

# ResNet and ViT cannot be selected together
exclusive_pairs = [
    ("E", "F")
]

# --------------------------------------------------
# 2. RESOURCE LIMITS
# --------------------------------------------------

st.sidebar.header("Resource Limits")

gpu_limit = st.sidebar.slider(
    "GPU Capacity",
    min_value=1,
    max_value=30,
    value=10
)

ram_limit = st.sidebar.slider(
    "RAM Capacity",
    min_value=1,
    max_value=30,
    value=10
)

energy_limit = st.sidebar.slider(
    "Energy Budget",
    min_value=1,
    max_value=30,
    value=10
)

limits = {
    "gpu": gpu_limit,
    "ram": ram_limit,
    "energy": energy_limit
}

st.sidebar.header("Task Restrictions")
st.sidebar.write("B requires A")
st.sidebar.write("D requires B")
st.sidebar.write("E and F cannot run together")

# --------------------------------------------------
# 3. FEASIBILITY CHECK
# --------------------------------------------------

def feasible(selected):

    for resource, limit in limits.items():
        total = sum(jobs[i][resource] for i in selected)

        if total > limit:
            return False

    for child, parent in dependencies:
        if child in selected and parent not in selected:
            return False

    for a, b in exclusive_pairs:
        if a in selected and b in selected:
            return False

    return True


# --------------------------------------------------
# 4. DEPENDENCY CLOSURE
# --------------------------------------------------

def get_required_tasks(task):

    required = {task}

    changed = True

    while changed:
        changed = False

        for child, parent in dependencies:

            if child in required and parent not in required:
                required.add(parent)
                changed = True

    return required


# --------------------------------------------------
# 5. GREEDY ALGORITHM
# --------------------------------------------------

def greedy_algorithm():

    selected = set()

    scores = {}

    for task in jobs:

        cost = (
            jobs[task]["gpu"] / gpu_limit
            + jobs[task]["ram"] / ram_limit
            + jobs[task]["energy"] / energy_limit
        )

        scores[task] = jobs[task]["value"] / cost

    sorted_tasks = sorted(
        scores,
        key=lambda task: scores[task],
        reverse=True
    )

    for task in sorted_tasks:

        candidate = get_required_tasks(task)

        trial = selected | candidate

        if feasible(trial):
            selected = trial

    return selected


# --------------------------------------------------
# 6. EXACT ILP ALGORITHM
# --------------------------------------------------

def exact_ilp_algorithm():

    model = pulp.LpProblem(
        "AI_Resource_Optimization",
        pulp.LpMaximize
    )

    x = {
        task: pulp.LpVariable(
            f"x_{task}",
            cat="Binary"
        )
        for task in jobs
    }

    # Objective function
    model += pulp.lpSum(
        jobs[task]["value"] * x[task]
        for task in jobs
    )

    # Resource constraints
    model += pulp.lpSum(
        jobs[task]["gpu"] * x[task]
        for task in jobs
    ) <= gpu_limit

    model += pulp.lpSum(
        jobs[task]["ram"] * x[task]
        for task in jobs
    ) <= ram_limit

    model += pulp.lpSum(
        jobs[task]["energy"] * x[task]
        for task in jobs
    ) <= energy_limit

    # Dependency constraints
    for child, parent in dependencies:
        model += x[child] <= x[parent]

    # Mutual exclusivity constraints
    for a, b in exclusive_pairs:
        model += x[a] + x[b] <= 1

    model.solve(pulp.PULP_CBC_CMD(msg=False))

    if pulp.LpStatus[model.status] != "Optimal":
        return set(), pulp.LpStatus[model.status]

    selected = {
        task
        for task in jobs
        if pulp.value(x[task]) > 0.5
    }

    return selected, pulp.LpStatus[model.status]


# --------------------------------------------------
# 7. RESULT CALCULATION
# --------------------------------------------------

def calculate_result(selected):

    return {
        "value": sum(jobs[i]["value"] for i in selected),
        "gpu": sum(jobs[i]["gpu"] for i in selected),
        "ram": sum(jobs[i]["ram"] for i in selected),
        "energy": sum(jobs[i]["energy"] for i in selected)
    }


# --------------------------------------------------
# 8. RUN ALGORITHMS
# --------------------------------------------------

st.header("Available AI Tasks")

task_table = pd.DataFrame.from_dict(
    jobs,
    orient="index"
)

task_table.index.name = "Task"

st.dataframe(task_table, use_container_width=True)

start = time.perf_counter()
greedy_result = greedy_algorithm()
greedy_time = time.perf_counter() - start

start = time.perf_counter()
ilp_result, solver_status = exact_ilp_algorithm()
ilp_time = time.perf_counter() - start

if solver_status != "Optimal":

    st.error(f"ILP solver status: {solver_status}")

    st.stop()

greedy_data = calculate_result(greedy_result)
ilp_data = calculate_result(ilp_result)

# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

st.header("Optimization Results")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Greedy Algorithm")

    st.write(
        "Selected tasks:",
        ", ".join(sorted(greedy_result)) or "None"
    )

    st.metric("Total Value", greedy_data["value"])

    st.write(
        f"GPU: {greedy_data['gpu']} / {gpu_limit}"
    )

    st.write(
        f"RAM: {greedy_data['ram']} / {ram_limit}"
    )

    st.write(
        f"Energy: {greedy_data['energy']} / {energy_limit}"
    )

    st.write(f"Execution Time: {greedy_time:.6f} seconds")


with col2:

    st.subheader("Exact ILP Algorithm")

    st.write(
        "Selected tasks:",
        ", ".join(sorted(ilp_result)) or "None"
    )

    st.metric("Total Value", ilp_data["value"])

    st.write(
        f"GPU: {ilp_data['gpu']} / {gpu_limit}"
    )

    st.write(
        f"RAM: {ilp_data['ram']} / {ram_limit}"
    )

    st.write(
        f"Energy: {ilp_data['energy']} / {energy_limit}"
    )

    st.write(f"Execution Time: {ilp_time:.6f} seconds")


# --------------------------------------------------
# 10. ALGORITHM COMPARISON
# --------------------------------------------------

st.header("Algorithm Comparison")

comparison = pd.DataFrame({
    "Algorithm": ["Greedy", "Exact ILP"],
    "Total Value": [
        greedy_data["value"],
        ilp_data["value"]
    ]
})

st.bar_chart(
    comparison.set_index("Algorithm")
)

difference = ilp_data["value"] - greedy_data["value"]

st.write(f"Value difference: {difference}")

if difference > 0:

    st.success(
        "The exact ILP algorithm found a better solution "
        "than the Greedy algorithm."
    )

elif difference == 0:

    st.info(
        "Both algorithms found solutions with equal total value."
    )

else:

    st.info(
        "The Greedy solution has a higher value in this run."
    )


# --------------------------------------------------
# 11. RESOURCE BOTTLENECK ANALYSIS
# --------------------------------------------------

st.header("Resource Bottleneck Analysis")

usage = {
    "GPU": ilp_data["gpu"] / gpu_limit * 100,
    "RAM": ilp_data["ram"] / ram_limit * 100,
    "Energy": ilp_data["energy"] / energy_limit * 100
}

st.bar_chart(
    pd.DataFrame.from_dict(
        usage,
        orient="index",
        columns=["Usage Percentage"]
    )
)

bottleneck = max(usage, key=usage.get)

st.warning(
    f"Main bottleneck resource: {bottleneck}"
)


# --------------------------------------------------
# 12. EXECUTION ROADMAP
# --------------------------------------------------

st.header("Optimal Execution Roadmap")

roadmap = []
remaining = set(ilp_result)

while remaining:

    ready = [
        task
        for task in remaining
        if all(
            parent not in remaining
            for child, parent in dependencies
            if child == task
        )
    ]

    if not ready:
        st.error("Dependency cycle detected.")
        break

    task = sorted(ready)[0]

    roadmap.append(task)
    remaining.remove(task)

if roadmap:

    for index, task in enumerate(roadmap, start=1):

        st.write(
            f"{index}. {task} - {jobs[task]['name']}"
        )

else:

    st.write("No tasks selected.")


# --------------------------------------------------
# 13. ANALYSIS REPORT
# --------------------------------------------------

st.header("Algorithmic Analysis Report")

st.write("""
The Greedy algorithm selects tasks according to their
Value / Cost ratio.

The exact ILP algorithm considers all binary task
combinations while respecting resource constraints,
dependencies and mutual exclusivity.
""")

if (
    gpu_limit == 10
    and ram_limit == 10
    and energy_limit == 10
):

    st.subheader("Demonstration Scenario")

    st.write("""
    With the default resource capacities, the Greedy
    algorithm first selects ResNet Training.

    This choice prevents it from selecting the combination
    of tasks A, B, C and D.

    The exact ILP solver can select A, B, C and D together.
    It therefore obtains a higher total value.
    """)

    st.write("Expected Greedy value: 130")
    st.write("Expected Exact ILP value: 140")

    st.write(
        "The exact algorithm improves the total value by 10."
    )

else:

    st.write("""
    The resource capacities have been changed.
    The selected tasks and algorithm results are recalculated
    according to the new limits.
    """)


st.divider()

st.caption(
    "AI Resource Optimizer - Algorithm Design Project"
)
