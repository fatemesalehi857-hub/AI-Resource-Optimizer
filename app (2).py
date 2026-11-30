import streamlit as st
import pandas as pd
import pulp

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Cloud Resource Optimizer",
    page_icon="☁️",
    layout="wide"
)

st.title("☁️ AI Cloud Resource Optimizer")
st.caption("Cloud Resource Allocation and AI Project Roadmap")

# ---------------- PROJECT DATA ----------------
jobs = {
    "A": {
        "name": "Data Preprocessing",
        "value": 30, "gpu": 2, "ram": 2, "energy": 1,
        "deps": []
    },
    "B": {
        "name": "Model Fine-tuning",
        "value": 75, "gpu": 4, "ram": 5, "energy": 3,
        "deps": ["A"]
    },
    "C": {
        "name": "Feature Pipeline",
        "value": 45, "gpu": 3, "ram": 3, "energy": 2,
        "deps": []
    },
    "D": {
        "name": "Model Deployment",
        "value": 60, "gpu": 2, "ram": 2, "energy": 2,
        "deps": ["C"]
    },
    "E": {
        "name": "ResNet Training",
        "value": 130, "gpu": 6, "ram": 6, "energy": 6,
        "deps": []
    },
    "F": {
        "name": "ViT Training",
        "value": 110, "gpu": 5, "ram": 5, "energy": 5,
        "deps": []
    }
}

# ---------------- SIDEBAR ----------------
st.sidebar.header("Resource Capacity")

gpu_limit = st.sidebar.slider("GPU Capacity", 1, 30, 14)
ram_limit = st.sidebar.slider("RAM Capacity", 1, 30, 14)
energy_limit = st.sidebar.slider("Energy Capacity", 1, 30, 12)

limits = {
    "gpu": gpu_limit,
    "ram": ram_limit,
    "energy": energy_limit
}

# ---------------- HELPER FUNCTIONS ----------------
def calculate_usage(selected):
    return {
        resource: sum(jobs[j][resource] for j in selected)
        for resource in limits
    }


def is_feasible(selected):
    usage = calculate_usage(selected)

    for resource in limits:
        if usage[resource] > limits[resource]:
            return False

    if "E" in selected and "F" in selected:
        return False

    return True


def total_value(selected):
    return sum(jobs[j]["value"] for j in selected)


# ---------------- GREEDY ALGORITHM ----------------
def greedy_algorithm():
    selected = set()

    # Sort projects by value divided by total resource cost
    ordered_jobs = sorted(
        jobs,
        key=lambda j: jobs[j]["value"] / (
            jobs[j]["gpu"] +
            jobs[j]["ram"] +
            jobs[j]["energy"]
        ),
        reverse=True
    )

    for job in ordered_jobs:
        if job in selected:
            continue

        needed = set()

        def add_dependencies(j):
            for dependency in jobs[j]["deps"]:
                if dependency not in selected:
                    add_dependencies(dependency)
            if j not in selected:
                needed.add(j)

        add_dependencies(job)

        trial = selected | needed

        if is_feasible(trial):
            selected = trial

    return selected


# ---------------- ILP ALGORITHM ----------------
def ilp_algorithm():
    model = pulp.LpProblem(
        "Cloud_Resource_Optimization",
        pulp.LpMaximize
    )

    x = {
        j: pulp.LpVariable(f"x_{j}", cat="Binary")
        for j in jobs
    }

    # Objective function
    model += pulp.lpSum(
        jobs[j]["value"] * x[j] for j in jobs
    )

    # Resource constraints
    for resource in limits:
        model += pulp.lpSum(
            jobs[j][resource] * x[j] for j in jobs
        ) <= limits[resource]

    # Dependencies
    for j in jobs:
        for dependency in jobs[j]["deps"]:
            model += x[j] <= x[dependency]

    # Mutual exclusion
    model += x["E"] + x["F"] <= 1

    solver = pulp.PULP_CBC_CMD(msg=False)
    model.solve(solver)

    if pulp.LpStatus[model.status] != "Optimal":
        raise RuntimeError(
            "ILP solver did not find an optimal solution."
        )

    selected = {
        j for j in jobs
        if pulp.value(x[j]) > 0.5
    }

    return selected


# ---------------- RUN ALGORITHMS ----------------
try:
    greedy_selected = greedy_algorithm()
    ilp_selected = ilp_algorithm()
except Exception as error:
    st.error(f"Optimization error: {error}")
    st.stop()

greedy_value = total_value(greedy_selected)
ilp_value = total_value(ilp_selected)

# ---------------- RESULTS ----------------
st.header("1. Optimization Results")

col1, col2, col3 = st.columns(3)

col1.metric("Greedy Value", greedy_value)
col2.metric("ILP Optimal Value", ilp_value)
col3.metric("ILP Improvement", ilp_value - greedy_value)

st.subheader("Algorithm Comparison")

comparison = pd.DataFrame({
    "Algorithm": ["Greedy", "ILP"],
    "Total Value": [greedy_value, ilp_value]
})

st.bar_chart(
    comparison.set_index("Algorithm")
)

# ---------------- SELECTED PROJECTS ----------------
st.header("2. Selected Projects")

tab1, tab2 = st.tabs(["Greedy Selection", "ILP Selection"])

with tab1:
    for j in sorted(greedy_selected):
        st.write(
            f"✅ {j} - {jobs[j]['name']} "
            f"(Value: {jobs[j]['value']})"
        )

with tab2:
    for j in sorted(ilp_selected):
        st.write(
            f"✅ {j} - {jobs[j]['name']} "
            f"(Value: {jobs[j]['value']})"
        )

# ---------------- RESOURCE USAGE ----------------
st.header("3. Resource Utilization")

usage = calculate_usage(ilp_selected)

resource_data = pd.DataFrame({
    "Resource": ["GPU", "RAM", "Energy"],
    "Used": [
        usage["gpu"],
        usage["ram"],
        usage["energy"]
    ],
    "Capacity": [
        gpu_limit,
        ram_limit,
        energy_limit
    ]
})

st.dataframe(resource_data, use_container_width=True)

for resource in limits:
    percentage = usage[resource] / limits[resource]
    st.write(f"**{resource.upper()} Usage: {percentage:.1%}**")
    st.progress(min(percentage, 1.0))

# ---------------- BOTTLENECK ----------------
st.header("4. Bottleneck Detection")

utilization = {
    resource: usage[resource] / limits[resource]
    for resource in limits
}

bottleneck = max(utilization, key=utilization.get)

st.info(
    f"Main bottleneck: {bottleneck.upper()} "
    f"({utilization[bottleneck]:.1%} utilization)"
)

# ---------------- ROADMAP ----------------
st.header("5. AI Project Roadmap")

roadmap_order = ["A", "B", "C", "D", "E", "F"]

st.write("Recommended execution order for selected ILP projects:")

step = 1

for j in roadmap_order:
    if j in ilp_selected:
        dependencies = jobs[j]["deps"]

        dependency_text = (
            ", ".join(dependencies)
            if dependencies else "None"
        )

        st.write(
            f"**Step {step}: {jobs[j]['name']}** "
            f"| Dependencies: {dependency_text}"
        )
        step += 1

# ---------------- PROJECT TABLE ----------------
st.header("6. All Project Information")

project_table = []

for j, data in jobs.items():
    project_table.append({
        "ID": j,
        "Project": data["name"],
        "Value": data["value"],
        "GPU": data["gpu"],
        "RAM": data["ram"],
        "Energy": data["energy"],
        "Dependencies": ", ".join(data["deps"]) or "None"
    })

st.dataframe(
    pd.DataFrame(project_table),
    use_container_width=True
)

# ---------------- COUNTEREXAMPLE ----------------
st.header("7. Greedy Counterexample")

st.write(
    "This scenario demonstrates that a greedy algorithm "
    "does not always find the optimal solution."
)

counterexample = {
    "X": {"value": 130, "gpu": 6, "ram": 6, "energy": 6},
    "Y": {"value": 100, "gpu": 5, "ram": 5, "energy": 5},
    "Z": {"value": 100, "gpu": 5, "ram": 5, "energy": 5}
}

capacity = 10

# Greedy solution
counter_greedy = ["X"]

# Exact optimal solution
counter_ilp = ["Y", "Z"]

counter_df = pd.DataFrame({
    "Project": ["X", "Y", "Z"],
    "Value": [130, 100, 100],
    "GPU": [6, 5, 5],
    "RAM": [6, 5, 5],
    "Energy": [6, 5, 5]
})

st.dataframe(counter_df, use_container_width=True)

c1, c2 = st.columns(2)

c1.metric("Greedy Result", 130)
c2.metric("ILP Optimal Result", 200)

st.success(
    "Greedy selects X with value 130. "
    "ILP selects Y and Z with total value 200."
)

st.caption(
    "All three resources have a capacity of 10. "
    "Selecting Y and Z together uses exactly 10 units "
    "of GPU, RAM, and Energy."
)

# ---------------- FOOTER ----------------
st.divider()
st.caption(
    "AI Cloud Resource Optimizer | "
    "Algorithms Design Project"
)
