import io
import os
import itertools
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

DEFAULT_CSV = os.path.join(os.path.dirname(__file__), "data", "heart_disease_uci.csv")


def prepare_probabilistic_dataset(csv_path=DEFAULT_CSV):
    """
    Task 1: Import dataset, identify clinical variables, impute missing values,
    and discretize continuous physiological biomarkers into clinical states
    suitable for discrete Bayesian Belief Networks and Markov Random Fields.
    """
    df_raw = pd.read_csv(csv_path)
    raw_rows, raw_cols = df_raw.shape
    missing_before = int(df_raw.isnull().sum().sum())

    df = df_raw.copy()

    # Check if this is the Heart Disease UCI dataset or a custom uploaded CSV
    is_heart_uci = set(["age", "sex", "cp", "trestbps", "chol", "fbs", "thalch", "exang", "num"]).issubset(df.columns)

    if is_heart_uci:
        # Impute missing numeric values with median and categorical with mode
        for col in ["trestbps", "chol", "thalch", "oldpeak"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                df[col] = df[col].replace(0, np.nan) if col in ["trestbps", "chol"] else df[col]
                df[col] = df[col].fillna(df[col].median())

        for col in ["fbs", "restecg", "exang", "slope", "thal"]:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mode()[0])

        # Discretize into clinically meaningful states for exact graphical modeling
        disc = pd.DataFrame()
        disc["AgeGroup"] = pd.cut(
            df["age"], bins=[0, 45, 60, 120], labels=["Young (<=45)", "Middle (46-60)", "Senior (>60)"]
        ).astype(str)
        disc["Sex"] = df["sex"].astype(str)
        disc["BloodPressure"] = pd.cut(
            df["trestbps"], bins=[0, 120, 139, 300], labels=["Normal (<=120)", "Elevated (121-139)", "High (>=140)"]
        ).astype(str)
        disc["Cholesterol"] = pd.cut(
            df["chol"], bins=[0, 200, 239, 700], labels=["Desirable (<200)", "Borderline (200-239)", "High (>=240)"]
        ).astype(str)
        disc["FastingBloodSugar"] = df["fbs"].apply(lambda v: "High (>120)" if str(v).lower() in ["true", "1", "yes"] else "Normal (<=120)")
        disc["ChestPain"] = df["cp"].replace({
            "typical angina": "Typical Angina",
            "atypical angina": "Atypical Angina",
            "non-anginal": "Non-Anginal",
            "asymptomatic": "Asymptomatic",
        }).astype(str)
        disc["ExerciseAngina"] = df["exang"].apply(lambda v: "Yes" if str(v).lower() in ["true", "1", "yes"] else "No")
        disc["MaxHeartRate"] = pd.cut(
            df["thalch"], bins=[0, 130, 160, 250], labels=["Low (<=130)", "Moderate (131-160)", "High (>160)"]
        ).astype(str)
        disc["HeartDisease"] = df["num"].apply(lambda x: "Present" if int(x) > 0 else "Absent")

        # Directed Acyclic Graph (DAG) edges for Bayesian Belief Network
        bn_nodes = [
            {"id": "AgeGroup", "label": "Age Group", "layer": 0, "x": 150, "y": 42},
            {"id": "Sex", "label": "Biological Sex", "layer": 0, "x": 370, "y": 42},
            {"id": "FastingBloodSugar", "label": "Fasting Blood Sugar", "layer": 0, "x": 590, "y": 42},
            {"id": "BloodPressure", "label": "Blood Pressure", "layer": 1, "x": 110, "y": 145},
            {"id": "Cholesterol", "label": "Cholesterol", "layer": 1, "x": 370, "y": 145},
            {"id": "MaxHeartRate", "label": "Max Heart Rate", "layer": 1, "x": 630, "y": 145},
            {"id": "HeartDisease", "label": "Heart Disease", "layer": 2, "x": 370, "y": 250},
            {"id": "ChestPain", "label": "Chest Pain Type", "layer": 3, "x": 210, "y": 350},
            {"id": "ExerciseAngina", "label": "Exercise Angina", "layer": 3, "x": 530, "y": 350},
        ]

        bn_edges = [
            ("AgeGroup", "BloodPressure"),
            ("AgeGroup", "Cholesterol"),
            ("AgeGroup", "MaxHeartRate"),
            ("Sex", "Cholesterol"),
            ("Sex", "HeartDisease"),
            ("FastingBloodSugar", "BloodPressure"),
            ("FastingBloodSugar", "HeartDisease"),
            ("BloodPressure", "HeartDisease"),
            ("Cholesterol", "HeartDisease"),
            ("MaxHeartRate", "HeartDisease"),
            ("HeartDisease", "ChestPain"),
            ("HeartDisease", "ExerciseAngina"),
        ]

        # Undirected Markov Network edges (Moral Graph + Domain Symptom Coupling)
        mn_edges = [
            ("AgeGroup", "BloodPressure"),
            ("AgeGroup", "Cholesterol"),
            ("AgeGroup", "MaxHeartRate"),
            ("AgeGroup", "FastingBloodSugar"),
            ("Sex", "Cholesterol"),
            ("Sex", "HeartDisease"),
            ("Sex", "BloodPressure"),
            ("FastingBloodSugar", "BloodPressure"),
            ("FastingBloodSugar", "HeartDisease"),
            ("BloodPressure", "Cholesterol"),
            ("BloodPressure", "MaxHeartRate"),
            ("BloodPressure", "HeartDisease"),
            ("Cholesterol", "MaxHeartRate"),
            ("Cholesterol", "HeartDisease"),
            ("MaxHeartRate", "HeartDisease"),
            ("HeartDisease", "ChestPain"),
            ("HeartDisease", "ExerciseAngina"),
            ("ChestPain", "ExerciseAngina"),
        ]
        target_node = "HeartDisease"
    else:
        # Generic fallback for any custom Kaggle CSV uploaded by user
        df = df.dropna(axis=1, how="all").copy()
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])

        # Select up to 7 informative non-ID columns
        cols = [c for c in df.columns if c.lower() not in ["id", "name"]][:7]
        disc = pd.DataFrame()
        for c in cols:
            if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 5:
                disc[c] = pd.qcut(df[c], q=3, labels=["Low", "Medium", "High"], duplicates="drop").astype(str)
            else:
                disc[c] = df[c].astype(str)

        target_node = cols[-1]
        parents = cols[:-1]
        bn_nodes = []
        for idx, c in enumerate(parents):
            bn_nodes.append({"id": c, "label": c, "layer": 0, "x": 100 + idx * 110, "y": 75})
        bn_nodes.append({"id": target_node, "label": target_node, "layer": 2, "x": 370, "y": 260})
        bn_edges = [(p, target_node) for p in parents]
        mn_edges = list(bn_edges)
        for i in range(len(parents)):
            for j in range(i + 1, len(parents)):
                mn_edges.append((parents[i], parents[j]))

    return df_raw, disc, {
        "raw_rows": int(raw_rows),
        "raw_cols": int(raw_cols),
        "missing_before": missing_before,
        "discretized_cols": list(disc.columns),
        "bn_nodes": bn_nodes,
        "bn_edges": bn_edges,
        "mn_edges": mn_edges,
        "target_node": target_node,
    }


def fit_bayesian_network(disc_df, bn_edges):
    """
    Task 2: Estimate Conditional Probability Distributions (CPDs) via
    Laplace-smoothed Maximum Likelihood Estimation: P(Node | Parents(Node)).
    """
    parents_map = {col: [] for col in disc_df.columns}
    children_map = {col: [] for col in disc_df.columns}
    for u, v in bn_edges:
        parents_map[v].append(u)
        children_map[u].append(v)

    cpds = {}
    node_states = {col: sorted(disc_df[col].unique().tolist()) for col in disc_df.columns}

    for node in disc_df.columns:
        parents = parents_map[node]
        states = node_states[node]
        k_states = len(states)

        if not parents:
            counts = disc_df[node].value_counts()
            total = len(disc_df) + k_states  # Laplace alpha=1
            probs = {s: round(float((counts.get(s, 0) + 1) / total), 4) for s in states}
            cpds[node] = {
                "node": node,
                "parents": [],
                "states": states,
                "table": [{"parent_config": "Prior (Root Node)", "probs": probs}],
            }
        else:
            parent_states_list = [node_states[p] for p in parents]
            table_rows = []
            for combo in itertools.product(*parent_states_list):
                mask = np.ones(len(disc_df), dtype=bool)
                for p, val in zip(parents, combo):
                    mask &= (disc_df[p] == val)
                sub = disc_df[mask]
                counts = sub[node].value_counts()
                denom = len(sub) + k_states
                probs = {s: round(float((counts.get(s, 0) + 1) / denom), 4) for s in states}
                config_str = ", ".join(f"{p}={val}" for p, val in zip(parents, combo))
                table_rows.append({
                    "parent_config": config_str,
                    "parent_dict": dict(zip(parents, combo)),
                    "sample_count": int(len(sub)),
                    "probs": probs,
                })
            cpds[node] = {
                "node": node,
                "parents": parents,
                "states": states,
                "table": table_rows,
            }

    return cpds, parents_map, children_map, node_states


def compute_exact_joint_table(disc_df, cpds, bn_edges):
    """
    Computes the exact factorized joint distribution over all variables in topological order:
    P(X1, ..., Xn) = Prod_i P(Xi | Pa(Xi))
    for exact variable-elimination / marginalization inference.
    """
    # Topological ordering
    in_deg = {col: 0 for col in disc_df.columns}
    adj = {col: [] for col in disc_df.columns}
    for u, v in bn_edges:
        adj[u].append(v)
        in_deg[v] += 1

    topo = [n for n, d in in_deg.items() if d == 0]
    for n in topo:
        for nxt in adj[n]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                topo.append(nxt)

    # Build joint state grid
    state_lists = [cpds[n]["states"] for n in topo]
    grid_tuples = list(itertools.product(*state_lists))
    joint_df = pd.DataFrame(grid_tuples, columns=topo)
    joint_prob = np.ones(len(joint_df), dtype=float)

    for node in topo:
        cpd = cpds[node]
        parents = cpd["parents"]
        if not parents:
            mapping = cpd["table"][0]["probs"]
            joint_prob *= joint_df[node].map(mapping).values
        else:
            lookup = {}
            for row in cpd["table"]:
                p_vals = tuple(row["parent_dict"][p] for p in parents)
                for st, pr in row["probs"].items():
                    lookup[p_vals + (st,)] = pr
            keys = list(zip(*[joint_df[col] for col in (parents + [node])]))
            joint_prob *= np.array([lookup[k] for k in keys], dtype=float)

    joint_prob /= joint_prob.sum()
    joint_df["__prob__"] = joint_prob
    return joint_df


def run_bayesian_inference(joint_df, query_var, evidence_dict):
    """
    Task 3: Exact Probabilistic Inference P(Query | Evidence) via marginalization
    of the factorized Bayesian Network joint distribution.
    """
    sub = joint_df.copy()
    applied_evidence = {}
    for k, v in (evidence_dict or {}).items():
        if k in sub.columns and k != query_var and v and v != "ANY":
            sub = sub[sub[k] == v]
            applied_evidence[k] = v

    if len(sub) == 0 or sub["__prob__"].sum() == 0:
        sub = joint_df.copy()
        applied_evidence = {}

    grouped = sub.groupby(query_var)["__prob__"].sum()
    grouped = grouped / grouped.sum()

    posterior = [
        {"state": str(st), "probability": round(float(pr) * 100, 2)}
        for st, pr in grouped.items()
    ]
    posterior.sort(key=lambda x: x["probability"], reverse=True)
    return {
        "query_variable": query_var,
        "evidence": applied_evidence,
        "posterior": posterior,
    }


def compute_markov_potentials(disc_df, mn_edges):
    """
    Task 4: Construct an Undirected Graphical Model (Markov Random Field)
    by estimating pairwise clique potential functions phi(Xi, Xj) and
    Normalized Pointwise Mutual Information (NPMI) coupling strengths.
    """
    pairwise_potentials = []
    clique_summary = []

    for u, v in mn_edges:
        ct = pd.crosstab(disc_df[u], disc_df[v])
        # Laplace smoothing
        ct_smooth = ct + 1.0
        joint_p = ct_smooth / ct_smooth.values.sum()
        p_u = joint_p.sum(axis=1)
        p_v = joint_p.sum(axis=0)

        # Expected independent distribution P(u)*P(v)
        indep_p = np.outer(p_u.values, p_v.values)
        # Clique potential phi(u,v) = P(u,v) / (P(u)*P(v)) -> >1 means positive affinity, <1 repulsion
        phi = joint_p.values / indep_p

        # Mutual information score for edge weight
        mi = float(np.sum(joint_p.values * np.log2(phi + 1e-12)))
        max_affinity = float(np.max(phi))
        max_idx = np.unravel_index(np.argmax(phi), phi.shape)
        strongest_pair = f"{ct.index[max_idx[0]]} ↔ {ct.columns[max_idx[1]]}"

        clique_summary.append({
            "edge": f"{u} — {v}",
            "node_a": u,
            "node_b": v,
            "mutual_info": round(mi, 4),
            "peak_potential": round(max_affinity, 3),
            "strongest_state_pair": strongest_pair,
        })

        matrix_rows = []
        for r_i, row_lbl in enumerate(ct.index):
            for c_i, col_lbl in enumerate(ct.columns):
                matrix_rows.append({
                    "state_a": str(row_lbl),
                    "state_b": str(col_lbl),
                    "joint_prob": round(float(joint_p.values[r_i, c_i]) * 100, 2),
                    "potential_phi": round(float(phi[r_i, c_i]), 3),
                })

        pairwise_potentials.append({
            "edge": f"{u} — {v}",
            "node_a": u,
            "node_b": v,
            "mutual_info": round(mi, 4),
            "potentials": matrix_rows,
        })

    clique_summary.sort(key=lambda x: x["mutual_info"], reverse=True)
    return clique_summary, pairwise_potentials


def build_full_pgm_analysis(csv_path=DEFAULT_CSV):
    df_raw, disc_df, meta = prepare_probabilistic_dataset(csv_path)
    cpds, parents_map, children_map, node_states = fit_bayesian_network(disc_df, meta["bn_edges"])
    joint_df = compute_exact_joint_table(disc_df, cpds, meta["bn_edges"])
    clique_summary, pairwise_potentials = compute_markov_potentials(disc_df, meta["mn_edges"])

    target = meta["target_node"]

    # Marginal distributions for every variable
    marginals = {}
    for col in disc_df.columns:
        vc = disc_df[col].value_counts(normalize=True) * 100
        marginals[col] = {
            "labels": vc.index.tolist(),
            "values": [round(float(v), 2) for v in vc.values],
        }

    # Pre-computed benchmark diagnostic queries (Task 3 & Task 6)
    benchmark_queries = []
    if target == "HeartDisease" and "ChestPain" in disc_df.columns:
        scenarios = [
            {"label": "Baseline Prior (No Evidence)", "evidence": {}},
            {"label": "Asymptomatic Chest Pain + Exercise Angina", "evidence": {"ChestPain": "Asymptomatic", "ExerciseAngina": "Yes"}},
            {"label": "Non-Anginal Pain + No Exercise Angina", "evidence": {"ChestPain": "Non-Anginal", "ExerciseAngina": "No"}},
            {"label": "Senior (>60) + High BP + High Cholesterol", "evidence": {"AgeGroup": "Senior (>60)", "BloodPressure": "High (>=140)", "Cholesterol": "High (>=240)"}},
            {"label": "Young (<=45) + Normal BP + High Max HR", "evidence": {"AgeGroup": "Young (<=45)", "BloodPressure": "Normal (<=120)", "MaxHeartRate": "High (>160)"}},
            {"label": "Female + Atypical Angina", "evidence": {"Sex": "Female", "ChestPain": "Atypical Angina"}},
        ]
        for sc in scenarios:
            res = run_bayesian_inference(joint_df, target, sc["evidence"])
            present_prob = next((p["probability"] for p in res["posterior"] if p["state"] == "Present"), 0.0)
            absent_prob = next((p["probability"] for p in res["posterior"] if p["state"] == "Absent"), 0.0)
            benchmark_queries.append({
                "scenario": sc["label"],
                "evidence_str": ", ".join(f"{k}={v}" for k, v in sc["evidence"].items()) or "None (Prior)",
                "present_prob": present_prob,
                "absent_prob": absent_prob,
            })
    else:
        base_res = run_bayesian_inference(joint_df, target, {})
        benchmark_queries.append({
            "scenario": "Baseline Prior Distribution",
            "evidence_str": "None",
            "present_prob": base_res["posterior"][0]["probability"],
            "absent_prob": base_res["posterior"][-1]["probability"],
        })

    # Markov Blanket of target node
    mb_parents = parents_map.get(target, [])
    mb_children = children_map.get(target, [])
    mb_spouses = []
    for ch in mb_children:
        for p in parents_map.get(ch, []):
            if p != target and p not in mb_spouses:
                mb_spouses.append(p)

    # Variable audit table
    variable_schema = []
    for col in disc_df.columns:
        role = "Target Query Node" if col == target else ("Root Prior Node" if len(parents_map[col]) == 0 else "Intermediate / Symptom Node")
        variable_schema.append({
            "variable": col,
            "states": ", ".join(node_states[col]),
            "num_states": len(node_states[col]),
            "parents": ", ".join(parents_map[col]) or "None (Root)",
            "children": ", ".join(children_map[col]) or "None (Leaf)",
            "role": role,
        })

    return {
        "dataset_name": os.path.basename(csv_path),
        "meta": meta,
        "node_states": node_states,
        "cpds": cpds,
        "marginals": marginals,
        "clique_summary": clique_summary,
        "pairwise_potentials": pairwise_potentials,
        "benchmark_queries": benchmark_queries,
        "markov_blanket": {
            "target": target,
            "parents": mb_parents,
            "children": mb_children,
            "co_parents": mb_spouses,
        },
        "variable_schema": variable_schema,
        "raw_preview": df_raw.head(15).fillna("N/A").to_dict(orient="records"),
        "disc_preview": disc_df.head(15).to_dict(orient="records"),
        "_joint_df": joint_df,
    }


def generate_pgm_excel_report(state_data):
    """Generates a 4-sheet styled Excel workbook (.xlsx) for Bayesian & Markov Network outputs."""
    wb = openpyxl.Workbook()
    header_fill = PatternFill(start_color="111111", end_color="111111", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=14, bold=True, color="111111")
    regular_font = Font(name="Calibri", size=11, color="222222")
    thin_border = Border(
        left=Side(style="thin", color="D4D4D8"),
        right=Side(style="thin", color="D4D4D8"),
        top=Side(style="thin", color="D4D4D8"),
        bottom=Side(style="thin", color="D4D4D8"),
    )

    # Sheet 1: Network Architecture & Inference Scenarios
    ws1 = wb.active
    ws1.title = "Bayesian Inference"
    ws1["A1"] = "BAYESIAN BELIEF NETWORK & MARKOV RANDOM FIELD REPORT"
    ws1["A1"].font = title_font
    ws1["A2"] = f"Dataset: {state_data['dataset_name']} | Records: {state_data['meta']['raw_rows']} | Target: {state_data['meta']['target_node']}"

    headers1 = ["Clinical Scenario", "Observed Evidence", "Primary Class Prob (%)", "Secondary Class Prob (%)"]
    for c_i, h in enumerate(headers1, start=1):
        cell = ws1.cell(row=4, column=c_i, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = thin_border

    for r_i, bq in enumerate(state_data["benchmark_queries"], start=5):
        vals = [bq["scenario"], bq["evidence_str"], bq["present_prob"], bq["absent_prob"]]
        for c_i, val in enumerate(vals, start=1):
            cell = ws1.cell(row=r_i, column=c_i, value=val)
            cell.font = regular_font
            cell.border = thin_border

    # Sheet 2: Target Node Conditional Probability Table (CPT)
    ws2 = wb.create_sheet("Target CPT")
    target = state_data["meta"]["target_node"]
    target_cpd = state_data["cpds"][target]
    ws2["A1"] = f"CONDITIONAL PROBABILITY TABLE: P({target} | Parents)"
    ws2["A1"].font = title_font

    cpt_headers = ["Parent Configuration", "Observed Count"] + [f"P({target}={s})" for s in target_cpd["states"]]
    for c_i, h in enumerate(cpt_headers, start=1):
        cell = ws2.cell(row=3, column=c_i, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = thin_border

    for r_i, row in enumerate(target_cpd["table"], start=4):
        vals = [row["parent_config"], row.get("sample_count", "-")] + [round(row["probs"][s] * 100, 2) for s in target_cpd["states"]]
        for c_i, val in enumerate(vals, start=1):
            cell = ws2.cell(row=r_i, column=c_i, value=val)
            cell.font = regular_font
            cell.border = thin_border

    # Sheet 3: Undirected Markov Network Clique Potentials
    ws3 = wb.create_sheet("Markov Clique Potentials")
    ws3["A1"] = "UNDIRECTED MARKOV NETWORK // PAIRWISE CLIQUE COUPLING"
    ws3["A1"].font = title_font

    m_headers = ["Undirected Edge", "Mutual Information (Bits)", "Peak Potential phi(Xi, Xj)", "Strongest Coupled State Pair"]
    for c_i, h in enumerate(m_headers, start=1):
        cell = ws3.cell(row=3, column=c_i, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = thin_border

    for r_i, cl in enumerate(state_data["clique_summary"], start=4):
        vals = [cl["edge"], cl["mutual_info"], cl["peak_potential"], cl["strongest_state_pair"]]
        for c_i, val in enumerate(vals, start=1):
            cell = ws3.cell(row=r_i, column=c_i, value=val)
            cell.font = regular_font
            cell.border = thin_border

    # Sheet 4: Variable Schema
    ws4 = wb.create_sheet("Variable Schema")
    s_headers = ["Variable", "Discrete States", "Parents (BN)", "Children (BN)", "Role"]
    for c_i, h in enumerate(s_headers, start=1):
        cell = ws4.cell(row=1, column=c_i, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = thin_border
    for r_i, vs in enumerate(state_data["variable_schema"], start=2):
        vals = [vs["variable"], vs["states"], vs["parents"], vs["children"], vs["role"]]
        for c_i, val in enumerate(vals, start=1):
            cell = ws4.cell(row=r_i, column=c_i, value=val)
            cell.font = regular_font
            cell.border = thin_border

    for ws in [ws1, ws2, ws3, ws4]:
        for col in ws.columns:
            max_len = max((len(str(cell.value or "")) for cell in col), default=12)
            ws.column_dimensions[get_column_letter(col[0].column)].width = min(max_len + 4, 42)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf
